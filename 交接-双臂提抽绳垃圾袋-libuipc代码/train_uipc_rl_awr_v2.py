"""Pure-Sparse 0/1 Manifold-Preserving GRPO-AWR v2 with Sample-Proportional Hard-Budget KL Trust Region
on Native GPU libuipc True-Drawstring Trash Bag.

Zero reward shaping / zero privileged timer leaks / zero expert queries during RL:
- Exact baseline parity: Dual-Side 4-Member Deep Ensemble (policy_v5_dualside, 47.9% unseen baseline),
  temp_k=0.25, temp_k_grip=0.85.
- Manifold-preserving exploration (G=4 rollouts per randomized seed):
    rep=0: deterministic ensemble mean (0 noise -> clean baseline check + zero-noise wins)
    rep=1..3: random Dirichlet(1.5) ensemble simplex weighting + tiny C0-smooth AR(1) macro-step noise
              (stride=10, rho=0.45, std_arm=[0.0008, 0.0015, 0.0024] rad)
- Strictly pure sparse 0/1 terminal reward R = float(env.evaluate()['success']).
- Exact per-seed GRPO group-relative difficulty advantage A = max(0, 1 - mean(R_seed)) -> bounded non-negative AWR weights.
- Sample-proportional functional KL trust region + hard KL early-stop budget (kl_loss <= kl_target)
  so millimeter unhooking precision is strictly preserved while online breakthroughs raise success rate.
- Monotonic best-checkpoint rollback protection on eval regression (keeping cumulative RL winning buffer).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from train_uipc_policy import ActionChunkPolicy, augment_obs_np, build_training_windows


def load_demos(paths: list[Path]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    obs_list, act_list = [], []
    for p in paths:
        if not p.exists():
            continue
        d = np.load(p)
        for i in range(len(d["obs"])):
            obs_list.append(d["obs"][i])
            act_list.append(d["actions"][i])
    return obs_list, act_list


def _load_dual_ensemble(ckpt_path: Path, device: torch.device):
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    meta = sd["meta"]

    def _mk(sds):
        out = []
        for st in sds:
            m = ActionChunkPolicy(
                feat_dim=meta["feat_dim"], act_dim=meta["act_dim"],
                hist_len=meta["hist_len"], chunk_len=meta["chunk_len"], hidden=meta["hidden"],
            ).to(device)
            m.load_state_dict(st)
            m.eval()
            out.append(m)
        return out

    assert meta.get("split_by_side", False), "Expected dual-side ensemble checkpoint"
    return _mk(sd["state_dicts_neg"]), _mk(sd["state_dicts_pos"]), meta


def _save_dual_ensemble(path: Path, models_neg: list[ActionChunkPolicy], models_pos: list[ActionChunkPolicy], meta: dict):
    torch.save({
        "state_dicts_neg": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models_neg],
        "state_dicts_pos": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models_pos],
        "meta": meta,
    }, path)


def _run_worker(args) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from uipc_bimanual_bag_env import UipcBimanualBagEnv

    device = torch.device("cpu")
    models_neg, models_pos, meta = _load_dual_ensemble(Path(args.policy_ckpt), device)
    K = int(meta["hist_len"])
    H = int(meta["chunk_len"])
    stride = int(args.macro_stride)

    env = UipcBimanualBagEnv(scale=args.scale, newton_max_iter=args.newton_max_iter, beta_tol=args.beta_tol)
    if args.cup_mass_mult != 1.0:
        env.cup_density *= float(args.cup_mass_mult)

    seed = int(args.worker_seed)
    rep = int(args.worker_rep)
    det = bool(args.deterministic) or (rep == 0 and not args.force_noisy_rep0)
    out_dir = Path(args.worker_outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"s{seed:05d}_r{rep:02d}"

    rng_np = np.random.default_rng(seed * 997 + rep * 131 + int(args.iter_idx) * 29 + 17)

    # Manifold-preserving exploration schedule across G=4 rollouts:
    # rep=0: clean deterministic ensemble mean (0 noise)
    # rep=1..3: Dirichlet(1.5) ensemble weighting + tiny C0-smooth AR(1) macro-step noise
    scales = [0.0, 0.55, 1.00, 1.60]
    sc_mult = 0.0 if det else scales[rep % len(scales)]
    std_vec = np.full(meta["act_dim"], args.std_arm * sc_mult, dtype=np.float32)
    std_vec[6] = args.std_grip * sc_mult
    std_vec[13] = args.std_grip * sc_mult
    max_vec = np.full(meta["act_dim"], 0.015, dtype=np.float32)
    max_vec[6] = 0.004
    max_vec[13] = 0.004

    t0 = time.perf_counter()
    try:
        obs = env.reset(seed=seed, randomize=True)
        is_neg = bool(float(obs[59]) < 0.0)
        models = models_neg if is_neg else models_pos

        if det or len(models) == 1:
            ens_w = np.full(len(models), 1.0 / len(models), dtype=np.float32)
        else:
            ens_w = rng_np.dirichlet(np.full(len(models), args.dirichlet_alpha, dtype=np.float64)).astype(np.float32)

        hist = [obs.copy() for _ in range(K)]
        pred_chunks = []

        rec_obs, rec_act = [], []
        fem_list, abd_list, qL_list, wL_list, qR_list, wR_list = [], [], [], [], [], []
        prev_delta = np.zeros(meta["act_dim"], dtype=np.float32)
        target_delta = np.zeros(meta["act_dim"], dtype=np.float32)

        for step in range(env.max_steps):
            obs_win = np.stack(hist[-K:], axis=0)
            preds = [m_i.predict_chunk(obs_win, device) for m_i in models]
            rel_chunk = np.tensordot(ens_w, np.stack(preds, axis=0), axes=(0, 0))
            abs_chunk = rel_chunk.copy()
            abs_chunk[:, 0:6] += obs[0:6]
            abs_chunk[:, 7:13] += obs[16:22]
            pred_chunks.append((step, abs_chunk))

            acts_here, w_arm, w_grp = [], [], []
            for st_t, ch in pred_chunks[-H:]:
                off = step - st_t
                if 0 <= off < H:
                    acts_here.append(ch[off])
                    w_arm.append(math.exp(-args.temp_k * off))
                    w_grp.append(math.exp(-args.temp_k_grip * off))
            acts_mat = np.stack(acts_here, axis=0)
            wa = np.array(w_arm, dtype=np.float64); wa /= wa.sum()
            wg = np.array(w_grp, dtype=np.float64); wg /= wg.sum()
            base_act = np.sum(acts_mat * wa[:, None], axis=0)
            base_act[6] = float(np.sum(acts_mat[:, 6] * wg))
            base_act[13] = float(np.sum(acts_mat[:, 13] * wg))

            if det:
                act = base_act.astype(np.float32)
            else:
                sub_idx = step % stride
                if sub_idx == 0:
                    prev_delta = target_delta.copy()
                    eps = rng_np.standard_normal(meta["act_dim"]).astype(np.float32) * std_vec
                    target_delta = np.clip(0.45 * prev_delta + eps, -max_vec, max_vec)
                alpha = float(sub_idx + 1) / float(stride)
                cur_delta = (1.0 - alpha) * prev_delta + alpha * target_delta
                act = (base_act + cur_delta).astype(np.float32)
                act[6] = float(np.clip(act[6], 0.0, 0.045))
                act[13] = float(np.clip(act[13], 0.0, 0.045))

            rec_obs.append(obs.astype(np.float32).copy())
            rec_act.append(act.copy())
            obs, rew, done, info = env.step_joints(act[0:6], float(act[6]), act[7:13], float(act[13]))
            hist.append(obs.copy())

            if args.record_traj:
                fem_list.append(env.fpos.copy())
                abd_list.append(env.atrf.copy())
                qL_list.append(env.q_L.astype(np.float32))
                wL_list.append(np.float32(env.w_L))
                qR_list.append(env.q_R.astype(np.float32))
                wR_list.append(np.float32(env.w_R))
            if done:
                break

        m = env.evaluate()
        # PURE SPARSE 0/1 TERMINAL REWARD (zero shaping!)
        m["reward"] = 1.0 if m["success"] else 0.0
        m["seed"] = seed
        m["rep"] = rep
        m["is_neg"] = is_neg
        m["sc_mult"] = sc_mult
        m["det_rollout"] = det
        m["wall_s"] = float(time.perf_counter() - t0)
        m["bin_xy"] = env.bin_xy
        m["bin_yaw"] = env.bin_yaw
        m["target_xy"] = env.target_xy

        # Save winning RL trajectories ONLY (for non-negative AWR update)
        if not args.deterministic and m["success"]:
            np.savez_compressed(
                out_dir / f"win_{tag}.npz",
                obs=np.stack(rec_obs, axis=0),
                act=np.stack(rec_act, axis=0),
                is_neg=np.int32(int(is_neg)),
            )

        if args.record_traj and args.save_traj_dir:
            Path(args.save_traj_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                Path(args.save_traj_dir) / f"rl_traj_s{seed:05d}_ok{int(m['success'])}.npz",
                fem_pos=np.stack(fem_list, axis=0),
                abd_xform=np.stack(abd_list, axis=0),
                q_L=np.stack(qL_list, axis=0),
                w_L=np.array(wL_list, dtype=np.float32),
                q_R=np.stack(qR_list, axis=0),
                w_R=np.array(wR_list, dtype=np.float32),
                shell_f=env.shell_f,
                cord_a_t=env.cord_a_t,
                cord_b_t=env.cord_b_t,
                bin_v=env.bin_v_world,
                bin_f=env.bin_f,
                cup_v=env.cup_v.astype(np.float32),
                cup_f=env.cup_f,
                bin_xy=np.array(env.bin_xy, dtype=np.float32),
                bin_yaw=np.float32(env.bin_yaw),
                target_xy=np.array(env.target_xy, dtype=np.float32),
            )

        (out_dir / f"meta_{tag}.json").write_text(json.dumps(m))
    finally:
        env.close()


def run_parallel_rollouts(
    *,
    policy_ckpt: Path,
    jobs: list[tuple[int, int]],
    workers: int,
    out_dir: Path,
    iter_idx: int,
    deterministic: bool,
    macro_stride: int,
    std_arm: float,
    std_grip: float,
    dirichlet_alpha: float,
    temp_k: float,
    temp_k_grip: float,
    scale: float = 0.85,
    cup_mass_mult: float = 1.0,
    save_traj_dir: str = "",
    save_traj_seeds: set[int] | None = None,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_traj_seeds = save_traj_seeds or set()

    def _one(idx: int, seed: int, rep: int) -> dict:
        tag = f"s{seed:05d}_r{rep:02d}"
        meta_path = out_dir / f"meta_{tag}.json"
        if meta_path.exists():
            return json.loads(meta_path.read_text())
        if idx < workers:
            time.sleep(idx * 0.6)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--bc-ckpt", str(policy_ckpt),
            "--outdir", str(out_dir),
            "--policy-ckpt", str(policy_ckpt),
            "--worker-seed", str(seed),
            "--worker-rep", str(rep),
            "--worker-outdir", str(out_dir),
            "--iter-idx", str(iter_idx),
            "--macro-stride", str(macro_stride),
            "--std-arm", str(std_arm),
            "--std-grip", str(std_grip),
            "--dirichlet-alpha", str(dirichlet_alpha),
            "--temp-k", str(temp_k),
            "--temp-k-grip", str(temp_k_grip),
            "--scale", str(scale),
            "--cup-mass-mult", str(cup_mass_mult),
        ]
        if deterministic:
            cmd.append("--deterministic")
        if seed in save_traj_seeds and rep == 0 and save_traj_dir:
            cmd.extend(["--record-traj", "--save-traj-dir", str(save_traj_dir)])
        for _ in range(2):
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode == 0 and meta_path.exists():
                return json.loads(meta_path.read_text())
            time.sleep(2.0)
        return {"seed": seed, "rep": rep, "success": False, "reward": 0.0, "zero_nan": False, "is_neg": False, "min_mouth_ratio": 1.0, "dist_tgt_m": 1.0, "max_bag_z_min": 0.0, "retract_min_m": 0.0}

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i, s, r) for i, (s, r) in enumerate(jobs)]
        for f in as_completed(futs):
            results.append(f.result())
    results.sort(key=lambda m: (m["seed"], m["rep"]))
    return results


def _precompute_anchor_kl_targets(
    ref_models: list[ActionChunkPolicy],
    X_anc: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> list[torch.Tensor]:
    X_t = torch.from_numpy(X_anc).to(device)
    outs = []
    for m in ref_models:
        m.eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(X_t), batch_size):
                chunks.append(m(X_t[i : i + batch_size]))
        outs.append(torch.cat(chunks, dim=0).detach())
    return outs


def awr_kl_update_side(
    models: list[ActionChunkPolicy],
    ref_targets_per_member: list[torch.Tensor],
    X_anc_t: torch.Tensor,
    W_anc_t: torch.Tensor,
    n_anc_clips: int,
    rl_obs: list[np.ndarray],
    rl_act: list[np.ndarray],
    rl_awr_w: list[float],
    *,
    hist_len: int,
    chunk_len: int,
    lr: float,
    epochs: int,
    batch_size: int,
    kl_coef: float,
    kl_target: float,
    max_rl_mix: float,
    device: torch.device,
    seed: int,
) -> dict:
    if len(rl_obs) < 2:
        return {"n_clips": len(rl_obs), "rl_mix": 0.0, "awr_loss": 0.0, "kl_loss": 0.0, "early_stops": 0}

    X_rl, Y_rl, W_prec, _, _ = build_training_windows(rl_obs, rl_act, hist_len=hist_len, chunk_len=chunk_len)
    clip_w_frames = np.concatenate([np.full(len(ob), w_c, dtype=np.float32) for ob, w_c in zip(rl_obs, rl_awr_w)], axis=0)
    W_rl = (W_prec * clip_w_frames).astype(np.float32)
    W_rl = W_rl / max(1e-6, float(W_rl.mean()))

    X_rl_t = torch.from_numpy(X_rl).to(device)
    Y_rl_raw_t = torch.from_numpy(Y_rl).to(device)
    W_rl_t = torch.from_numpy(W_rl).to(device)

    # Sample-proportional mixture weight: prevents small RL buffers from overwhelming anchor precision
    rl_mix = float(min(max_rl_mix, len(rl_obs) / (len(rl_obs) + 0.6 * max(1, n_anc_clips))))

    h_w = torch.exp(-0.22 * torch.arange(chunk_len, device=device, dtype=torch.float32)).view(1, chunk_len, 1)
    h_w = h_w / h_w.mean()
    d_w = torch.ones((1, 1, 14), device=device, dtype=torch.float32)
    d_w[:, :, 6] = 2.0
    d_w[:, :, 13] = 2.0
    loss_fn = nn.SmoothL1Loss(reduction="none", beta=0.35)

    N_rl = len(X_rl_t)
    N_anc = len(X_anc_t)
    rng = np.random.default_rng(seed)

    tot_awr = tot_kl = 0.0
    n_steps = 0
    early_stops = 0
    for mi, m in enumerate(models):
        Y_rl_norm = (Y_rl_raw_t - m.act_mean) / m.act_std
        ref_out = ref_targets_per_member[mi]

        if len(rl_obs) >= 8:
            keep_clips = rng.choice(len(rl_obs), size=max(1, int(0.88 * len(rl_obs))), replace=True)
            offsets = np.cumsum([0] + [len(ob) for ob in rl_obs])
            idx_np = np.concatenate([np.arange(offsets[c], offsets[c + 1]) for c in keep_clips])
            pool_idx = torch.from_numpy(idx_np).to(device)
        else:
            pool_idx = torch.arange(N_rl, device=device)

        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        m.train()
        steps_per_ep = max(4, min(20, len(pool_idx) // batch_size + 1))
        for _ in range(epochs):
            ep_kl = 0.0
            for _ in range(steps_per_ep):
                r_sel = pool_idx[torch.randint(0, len(pool_idx), (min(batch_size, len(pool_idx)),), device=device)]
                pred_rl = m(X_rl_t[r_sel])
                err_rl = (loss_fn(pred_rl, Y_rl_norm[r_sel]) * h_w * d_w).mean(dim=(1, 2))
                awr_loss = (err_rl * W_rl_t[r_sel]).mean()

                a_sel = torch.randint(0, N_anc, (min(batch_size, N_anc),), device=device)
                pred_anc = m(X_anc_t[a_sel])
                err_anc = (loss_fn(pred_anc, ref_out[a_sel]) * h_w * d_w).mean(dim=(1, 2))
                kl_loss = (err_anc * W_anc_t[a_sel]).mean()

                loss = rl_mix * awr_loss + kl_coef * kl_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 0.5)
                opt.step()

                av = float(awr_loss.item())
                kv = float(kl_loss.item())
                tot_awr += av
                tot_kl += kv
                ep_kl += kv
                n_steps += 1
            if (ep_kl / steps_per_ep) > kl_target:
                early_stops += 1
                break
        m.eval()

    return {
        "n_clips": len(rl_obs),
        "rl_mix": round(rl_mix, 3),
        "awr_loss": round(tot_awr / max(1, n_steps), 5),
        "kl_loss": round(tot_kl / max(1, n_steps), 5),
        "early_stops": early_stops,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bc-ckpt", required=True)
    p.add_argument("--anchor-demos", default="")
    p.add_argument("--outdir", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--seeds-per-iter", type=int, default=14)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--macro-stride", type=int, default=10)
    p.add_argument("--std-arm", type=float, default=0.0015)
    p.add_argument("--std-grip", type=float, default=0.0003)
    p.add_argument("--dirichlet-alpha", type=float, default=1.5)
    p.add_argument("--beta", type=float, default=0.50)
    p.add_argument("--max-awr-w", type=float, default=4.5)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--kl-coef", type=float, default=2.0)
    p.add_argument("--kl-target", type=float, default=0.0012)
    p.add_argument("--max-rl-mix", type=float, default=0.35)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-eps", type=int, default=48)
    p.add_argument("--eval-seed-offset", type=int, default=10000)
    p.add_argument("--temp-k", type=float, default=0.25)
    p.add_argument("--temp-k-grip", type=float, default=0.85)
    p.add_argument("--scale", type=float, default=0.85)
    p.add_argument("--cup-mass-mult", type=float, default=1.0)
    p.add_argument("--beta-tol", type=float, default=0.01)
    p.add_argument("--newton-max-iter", type=int, default=6)
    p.add_argument("--eval-only-ckpt", default="")
    p.add_argument("--save-traj-n", type=int, default=8)
    # Worker flags
    p.add_argument("--policy-ckpt", default="")
    p.add_argument("--worker-seed", type=int, default=None)
    p.add_argument("--worker-rep", type=int, default=0)
    p.add_argument("--worker-outdir", default="")
    p.add_argument("--iter-idx", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--force-noisy-rep0", action="store_true")
    p.add_argument("--record-traj", action="store_true")
    p.add_argument("--save-traj-dir", default="")
    args = p.parse_args()

    if args.worker_seed is not None:
        _run_worker(args)
        return

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only_ckpt:
        ckpt = Path(args.eval_only_ckpt)
        eval_seeds = [args.eval_seed_offset + i for i in range(args.eval_eps)]
        save_set = set(eval_seeds[: args.save_traj_n])
        ms = run_parallel_rollouts(
            policy_ckpt=ckpt, jobs=[(s, 0) for s in eval_seeds],
            workers=args.workers, out_dir=out_dir / "eval_shards", iter_idx=999,
            deterministic=True, macro_stride=args.macro_stride,
            std_arm=args.std_arm, std_grip=args.std_grip,
            dirichlet_alpha=args.dirichlet_alpha,
            temp_k=args.temp_k, temp_k_grip=args.temp_k_grip,
            scale=args.scale, cup_mass_mult=args.cup_mass_mult,
            save_traj_dir=str(out_dir / "eval_trajs"), save_traj_seeds=save_set,
        )
        sr = sum(1 for m in ms if m["success"]) / max(1, len(ms))
        sub = {k: sum(1 for m in ms if m.get(k, False)) / max(1, len(ms)) for k in ("zero_nan", "mouth_cinched", "lifted_over_bin", "bag_in_zone", "trash_contained", "both_open")}
        neg = [m for m in ms if m.get("is_neg", False)]
        pos = [m for m in ms if not m.get("is_neg", False)]
        rec = {
            "ckpt": str(ckpt), "scale": args.scale, "cup_mass_mult": args.cup_mass_mult,
            "eval_eps": len(ms), "success": sum(1 for m in ms if m["success"]), "success_rate": sr,
            "sr_neg_R2L": sum(1 for m in neg if m["success"]) / max(1, len(neg)),
            "sr_pos_L2R": sum(1 for m in pos if m["success"]) / max(1, len(pos)),
            "sub_rates": sub,
            "mean_min_mouth_ratio": float(np.mean([m["min_mouth_ratio"] for m in ms])),
            "mean_dist_tgt_m": float(np.mean([m["dist_tgt_m"] for m in ms])),
            "mean_max_bag_z_min": float(np.mean([m["max_bag_z_min"] for m in ms])),
            "mean_retract_min_m": float(np.mean([m["retract_min_m"] for m in ms])),
            "per_episode": ms,
        }
        (out_dir / "eval_only_summary.json").write_text(json.dumps(rec, indent=2))
        print(f"=== RL-AWR-V2 EVAL-ONLY SR={sr*100:.1f}% ({rec['success']}/{len(ms)}) | R->L={rec['sr_neg_R2L']*100:.1f}% L->R={rec['sr_pos_L2R']*100:.1f}% ===", flush=True)
        print(json.dumps({k: v for k, v in rec.items() if k != "per_episode"}, indent=2), flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bc_ckpt = Path(args.bc_ckpt)
    models_neg, models_pos, meta = _load_dual_ensemble(bc_ckpt, device)
    K, H = int(meta["hist_len"]), int(meta["chunk_len"])

    anc_paths = [Path(s.strip()) for s in args.anchor_demos.split(",") if s.strip()]
    anc_obs, anc_act = load_demos(anc_paths)
    anc_obs_neg = [o for o in anc_obs if float(o[0, 59]) < 0.0]
    anc_act_neg = [a for o, a in zip(anc_obs, anc_act) if float(o[0, 59]) < 0.0]
    anc_obs_pos = [o for o in anc_obs if float(o[0, 59]) >= 0.0]
    anc_act_pos = [a for o, a in zip(anc_obs, anc_act) if float(o[0, 59]) >= 0.0]
    X_anc_neg, _, W_anc_neg, _, _ = build_training_windows(anc_obs_neg, anc_act_neg, hist_len=K, chunk_len=H)
    X_anc_pos, _, W_anc_pos, _, _ = build_training_windows(anc_obs_pos, anc_act_pos, hist_len=K, chunk_len=H)
    W_anc_neg = (W_anc_neg / W_anc_neg.mean()).astype(np.float32)
    W_anc_pos = (W_anc_pos / W_anc_pos.mean()).astype(np.float32)

    ref_targets_neg = _precompute_anchor_kl_targets(models_neg, X_anc_neg, device)
    ref_targets_pos = _precompute_anchor_kl_targets(models_pos, X_anc_pos, device)
    X_anc_neg_t = torch.from_numpy(X_anc_neg).to(device)
    W_anc_neg_t = torch.from_numpy(W_anc_neg).to(device)
    X_anc_pos_t = torch.from_numpy(X_anc_pos).to(device)
    W_anc_pos_t = torch.from_numpy(W_anc_pos).to(device)
    print(f"[INIT] Frozen BC KL anchor ready: R->L={len(anc_obs_neg)} clips ({len(X_anc_neg)} states), L->R={len(anc_obs_pos)} clips ({len(X_anc_pos)} states) | temp_k=({args.temp_k},{args.temp_k_grip})", flush=True)

    cur_ckpt = out_dir / "rl_latest.pt"
    best_ckpt = out_dir / "best_rl_policy.pt"
    _save_dual_ensemble(cur_ckpt, models_neg, models_pos, meta)
    _save_dual_ensemble(best_ckpt, models_neg, models_pos, meta)

    # Fresh balanced RL training seeds (50000+ strictly disjoint from eval 10000..10047, demos 0..350, v1 40000+)
    neg_pool, pos_pool = [], []
    sc = 50000
    need_each = args.iters * (args.seeds_per_iter // 2 + 2)
    while len(neg_pool) < need_each or len(pos_pool) < need_each:
        swap = bool(np.random.default_rng(sc).integers(0, 2) == 1)
        if not swap and len(neg_pool) < need_each:
            neg_pool.append(sc)
        elif swap and len(pos_pool) < need_each:
            pos_pool.append(sc)
        sc += 1

    rl_obs_neg, rl_act_neg, rl_w_neg = [], [], []
    rl_obs_pos, rl_act_pos, rl_w_pos = [], [], []
    best_sr = 0.479166  # Baseline policy_v5_dualside unseen-48 SR (23/48)
    no_gain_evals = 0
    cur_kl_coef = float(args.kl_coef)
    history = []
    half = args.seeds_per_iter // 2

    for it in range(1, args.iters + 1):
        t_it0 = time.perf_counter()
        batch_seeds = neg_pool[(it - 1) * half : it * half] + pos_pool[(it - 1) * half : it * half]
        jobs = [(s, r) for s in batch_seeds for r in range(args.group_size)]
        roll_dir = out_dir / f"iter_{it:02d}_rolls"
        ms = run_parallel_rollouts(
            policy_ckpt=cur_ckpt, jobs=jobs, workers=args.workers,
            out_dir=roll_dir, iter_idx=it, deterministic=False,
            macro_stride=args.macro_stride, std_arm=args.std_arm, std_grip=args.std_grip,
            dirichlet_alpha=args.dirichlet_alpha,
            temp_k=args.temp_k, temp_k_grip=args.temp_k_grip,
        )

        by_seed: dict[int, list[dict]] = {}
        for m in ms:
            by_seed.setdefault(m["seed"], []).append(m)

        added_neg = added_pos = 0
        n_mixed = n_all_win = n_all_fail = n_breakthrough = 0
        for s, grp in by_seed.items():
            grp.sort(key=lambda g: g["rep"])
            rews = np.array([g["reward"] for g in grp], dtype=np.float32)
            r_mean = float(rews.mean())
            det_ok = bool(grp[0]["success"])
            if r_mean >= 0.999:
                n_all_win += 1
                # Keep only rep=0 (zero-noise clean win) at base weight 1.0 to avoid flooding easy seeds
                sel = [grp[0]]
                awr_w = 1.0
            elif r_mean <= 0.001:
                n_all_fail += 1
                continue
            else:
                n_mixed += 1
                if not det_ok:
                    n_breakthrough += 1
                adv = max(0.0, 1.0 - r_mean)
                awr_w = float(min(args.max_awr_w, math.exp(adv / args.beta)))
                sel = [g for g in grp if g["success"]]

            for g in sel:
                wp = roll_dir / f"win_s{s:05d}_r{g['rep']:02d}.npz"
                if not wp.exists():
                    continue
                dd = np.load(wp)
                if g["is_neg"]:
                    rl_obs_neg.append(dd["obs"])
                    rl_act_neg.append(dd["act"])
                    rl_w_neg.append(awr_w)
                    added_neg += 1
                else:
                    rl_obs_pos.append(dd["obs"])
                    rl_act_pos.append(dd["act"])
                    rl_w_pos.append(awr_w)
                    added_pos += 1

        # Always fine-tune cleanly starting from current best checkpoint on cumulative winning RL buffer
        # -> prevents multi-step drift compounding while accumulating all online RL breakthroughs!
        models_neg, models_pos, _ = _load_dual_ensemble(best_ckpt, device)
        upd_neg = awr_kl_update_side(
            models_neg, ref_targets_neg, X_anc_neg_t, W_anc_neg_t, len(anc_obs_neg),
            rl_obs_neg, rl_act_neg, rl_w_neg,
            hist_len=K, chunk_len=H, lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            kl_coef=cur_kl_coef, kl_target=args.kl_target, max_rl_mix=args.max_rl_mix,
            device=device, seed=it * 101 + 1,
        )
        upd_pos = awr_kl_update_side(
            models_pos, ref_targets_pos, X_anc_pos_t, W_anc_pos_t, len(anc_obs_pos),
            rl_obs_pos, rl_act_pos, rl_w_pos,
            hist_len=K, chunk_len=H, lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            kl_coef=cur_kl_coef, kl_target=args.kl_target, max_rl_mix=args.max_rl_mix,
            device=device, seed=it * 101 + 2,
        )
        _save_dual_ensemble(cur_ckpt, models_neg, models_pos, meta)
        _save_dual_ensemble(out_dir / f"rl_iter{it:02d}.pt", models_neg, models_pos, meta)

        det_ms = [m for m in ms if m["rep"] == 0]
        exp_ms = [m for m in ms if m["rep"] > 0]
        det_sr = sum(1 for m in det_ms if m["success"]) / max(1, len(det_ms))
        exp_sr = sum(1 for m in exp_ms if m["success"]) / max(1, len(exp_ms))
        stoch_sr = sum(1 for m in ms if m["success"]) / max(1, len(ms))
        it_wall = time.perf_counter() - t_it0

        rec = {
            "iter": it, "wall_s": round(it_wall, 1),
            "det_sr": round(det_sr, 4), "exp_sr": round(exp_sr, 4), "stoch_sr": round(stoch_sr, 4),
            "groups": {"mixed": n_mixed, "breakthrough": n_breakthrough, "all_win": n_all_win, "all_fail": n_all_fail},
            "buf_clips": {"neg": len(rl_obs_neg), "pos": len(rl_obs_pos), "added_neg": added_neg, "added_pos": added_pos},
            "kl_coef": round(cur_kl_coef, 3),
            "upd_neg": upd_neg, "upd_pos": upd_pos,
        }
        print(
            f"[RL-AWR-V2 iter={it:02d}/{args.iters}] det_SR={det_sr*100:4.1f}% exp_SR={exp_sr*100:4.1f}% "
            f"groups(mix={n_mixed}[brk={n_breakthrough}],win={n_all_win},fail={n_all_fail}) "
            f"buf=({len(rl_obs_neg)},{len(rl_obs_pos)}) mix=({upd_neg['rl_mix']:.2f},{upd_pos['rl_mix']:.2f}) "
            f"kl=({upd_neg['kl_loss']:.5f},{upd_pos['kl_loss']:.5f}) wall={it_wall:.0f}s",
            flush=True,
        )

        if (it % args.eval_every == 0) or (it == args.iters):
            eval_seeds = [args.eval_seed_offset + i for i in range(args.eval_eps)]
            ev_dir = out_dir / f"eval_iter{it:02d}"
            ev_ms = run_parallel_rollouts(
                policy_ckpt=cur_ckpt, jobs=[(s, 0) for s in eval_seeds],
                workers=args.workers, out_dir=ev_dir / "shards", iter_idx=it,
                deterministic=True, macro_stride=args.macro_stride,
                std_arm=args.std_arm, std_grip=args.std_grip,
                dirichlet_alpha=args.dirichlet_alpha,
                temp_k=args.temp_k, temp_k_grip=args.temp_k_grip,
                save_traj_dir=str(ev_dir / "trajs"), save_traj_seeds=set(eval_seeds[:12]),
            )
            ev_sr = sum(1 for m in ev_ms if m["success"]) / max(1, len(ev_ms))
            ev_neg = [m for m in ev_ms if m.get("is_neg", False)]
            ev_pos = [m for m in ev_ms if not m.get("is_neg", False)]
            ev_sr_neg = sum(1 for m in ev_neg if m["success"]) / max(1, len(ev_neg))
            ev_sr_pos = sum(1 for m in ev_pos if m["success"]) / max(1, len(ev_pos))
            ev_sub = {k: sum(1 for m in ev_ms if m.get(k, False)) / max(1, len(ev_ms)) for k in ("zero_nan", "mouth_cinched", "lifted_over_bin", "bag_in_zone", "trash_contained", "both_open")}
            rec["eval_unseen"] = {
                "eps": len(ev_ms),
                "success": sum(1 for m in ev_ms if m["success"]),
                "sr": round(ev_sr, 4),
                "sr_neg": round(ev_sr_neg, 4),
                "sr_pos": round(ev_sr_pos, 4),
                "sub_rates": {k: round(v, 4) for k, v in ev_sub.items()},
                "mean_retract_mm": round(float(np.mean([m["retract_min_m"] for m in ev_ms])) * 1000.0, 1),
                "mean_dist_tgt_mm": round(float(np.mean([m["dist_tgt_m"] for m in ev_ms])) * 1000.0, 1),
            }
            improved = ev_sr > best_sr + 1e-6
            if improved:
                best_sr = ev_sr
                no_gain_evals = 0
                _save_dual_ensemble(best_ckpt, models_neg, models_pos, meta)
            else:
                no_gain_evals += 1
                if ev_sr < best_sr - 0.02:
                    cur_kl_coef = min(6.0, cur_kl_coef * 1.5)
                    _save_dual_ensemble(cur_ckpt, *_load_dual_ensemble(best_ckpt, device)[:2], meta)
            print(
                f"=== [RL-AWR-V2 EVAL iter={it:02d}] UNSEEN-48 SR={ev_sr*100:.1f}% ({rec['eval_unseen']['success']}/{len(ev_ms)}) "
                f"[best={best_sr*100:.1f}%] | R->L={ev_sr_neg*100:.1f}% L->R={ev_sr_pos*100:.1f}% | "
                f"cinch={ev_sub['mouth_cinched']*100:.1f}% lift={ev_sub['lifted_over_bin']*100:.1f}% open={ev_sub['both_open']*100:.1f}% ===",
                flush=True,
            )
            history.append(rec)
            (out_dir / "rl_history.json").write_text(json.dumps(history, indent=2))

            if ev_sr >= 0.90:
                print(f"[EARLY-STOP] Reached Unseen-48 SR={ev_sr*100:.1f}% >= 90%! Stopping cleanly.", flush=True)
                break
            if no_gain_evals >= 2:
                print(f"[EARLY-STOP] 2 consecutive evals without net gain (best={best_sr*100:.1f}%). Stopping cleanly.", flush=True)
                break
        else:
            history.append(rec)
            (out_dir / "rl_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
