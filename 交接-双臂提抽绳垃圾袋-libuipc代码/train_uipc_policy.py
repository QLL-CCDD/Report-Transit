"""Closed-Loop Relative-Geometry Action-Chunking Policy (BC + Filtered Online DAgger) for Dual-PiPER X libuipc Drawstring Bag.

Zero privileged phase/timer leaks:
- Takes a K=8 frame history of pure 70-D physical state observations, augments internally with 24-D
  relative geometry vectors (fingertip->ear, bag->target, bag->bin, hand->target/bin), and predicts
  an H=16 step action chunk of Dual-PiPER X joint deltas + gripper widths with EMA & temporal ensembling.
- Filtered Online DAgger: aggregates full 270-step recovery trajectories whenever the policy grasped &
  lifted the bag, and only early grasp-window frames (0..25) when grasp missed, preventing unaligned labels.
- Crash-proof isolated subprocess workers reclaim 100% of libuipc VRAM after every rollout.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn


def augment_obs_np(obs: np.ndarray) -> np.ndarray:
    """Deterministic relative-geometry feature map (70-D -> 94-D), strictly from current physical state."""
    pL = obs[..., 7:10]
    pR = obs[..., 23:26]
    Lh = obs[..., 32:35]
    La = obs[..., 35:38]
    Rh = obs[..., 41:44]
    Ra = obs[..., 44:47]
    bag_xy = obs[..., 50:52]
    bin_xy = obs[..., 58:60]
    tgt_xy = obs[..., 62:64]
    rel = np.concatenate([
        Lh - pL,
        La - pL,
        Rh - pR,
        Ra - pR,
        bag_xy - tgt_xy,
        bag_xy - bin_xy,
        pL[..., :2] - tgt_xy,
        pR[..., :2] - tgt_xy,
        pL[..., :2] - bin_xy,
        pR[..., :2] - bin_xy,
    ], axis=-1)
    return np.concatenate([obs, rel], axis=-1).astype(np.float32)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ActionChunkPolicy(nn.Module):
    """History-conditioned Relative-Geometry Residual Action-Chunking Policy for 14-D Dual-PiPER X control."""

    def __init__(self, feat_dim: int = 94, act_dim: int = 14, hist_len: int = 8, chunk_len: int = 16, hidden: int = 768):
        super().__init__()
        self.feat_dim = feat_dim
        self.act_dim = act_dim
        self.hist_len = hist_len
        self.chunk_len = chunk_len

        self.in_proj = nn.Linear(feat_dim * hist_len, hidden)
        self.blocks = nn.Sequential(
            ResBlock(hidden, dropout=0.05),
            ResBlock(hidden, dropout=0.05),
            ResBlock(hidden, dropout=0.05),
            ResBlock(hidden, dropout=0.05),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, chunk_len * act_dim),
        )
        self.register_buffer("obs_mean", torch.zeros(feat_dim))
        self.register_buffer("obs_std", torch.ones(feat_dim))
        self.register_buffer("act_mean", torch.zeros(chunk_len, act_dim))
        self.register_buffer("act_std", torch.ones(chunk_len, act_dim))

    def set_norm(self, obs_mean: np.ndarray, obs_std: np.ndarray, act_mean: np.ndarray, act_std: np.ndarray):
        self.obs_mean.copy_(torch.as_tensor(obs_mean, dtype=torch.float32))
        self.obs_std.copy_(torch.as_tensor(np.maximum(obs_std, 1e-4), dtype=torch.float32))
        self.act_mean.copy_(torch.as_tensor(act_mean, dtype=torch.float32))
        self.act_std.copy_(torch.as_tensor(np.maximum(act_std, 1e-4), dtype=torch.float32))

    def forward(self, obs_hist: torch.Tensor) -> torch.Tensor:
        x = (obs_hist - self.obs_mean) / self.obs_std
        x = x.reshape(x.shape[0], -1)
        h = self.blocks(self.in_proj(x))
        return self.head(h).reshape(x.shape[0], self.chunk_len, self.act_dim)

    @torch.no_grad()
    def predict_chunk(self, raw_obs_hist_np: np.ndarray, device: torch.device) -> np.ndarray:
        feat_hist = augment_obs_np(raw_obs_hist_np)
        x = torch.as_tensor(feat_hist, dtype=torch.float32, device=device).unsqueeze(0)
        norm_chunk = self.forward(x)[0]
        raw_chunk = norm_chunk * self.act_std + self.act_mean
        return raw_chunk.cpu().numpy()


def build_training_windows(
    obs_list: list[np.ndarray],
    act_list: list[np.ndarray],
    hist_len: int = 8,
    chunk_len: int = 16,
):
    """Build (feat_hist[N, K, 94], target_chunk[N, H, 14], sample_w[N]) with physics-based precision weighting."""
    X_list, Y_list, W_list = [], [], []
    all_feats = []
    for ob_raw, ac in zip(obs_list, act_list):
        ob_f = augment_obs_np(ob_raw)
        all_feats.append(ob_f)
        T = len(ob_raw)
        for t in range(T):
            h_idx = [max(0, t - hist_len + 1 + k) for k in range(hist_len)]
            X_list.append(ob_f[h_idx])
            c_idx = [min(T - 1, t + j) for j in range(chunk_len)]
            chunk = ac[c_idx].copy()
            chunk[:, 0:6] -= ob_raw[t, 0:6]
            chunk[:, 7:13] -= ob_raw[t, 16:22]
            Y_list.append(chunk)
            # Physics-aware precision weighting (100% Markovian, zero timer leak):
            # Upweight millimeter-critical needle-threading & pinch/release transitions!
            dL = float(np.linalg.norm(ob_raw[t, 32:35] - ob_raw[t, 7:10]))
            dR = float(np.linalg.norm(ob_raw[t, 41:44] - ob_raw[t, 23:26]))
            w_grip = 0.5 * (float(ob_raw[t, 6]) + float(ob_raw[t, 22]))
            bag_z = float(ob_raw[t, 53])
            if min(dL, dR) < 0.095 and w_grip > 0.006:
                ws = 5.0   # Ear-ring threading & unpinch window
            elif bag_z < 0.025 and w_grip <= 0.006:
                ws = 2.0   # Cinch / initial lift & gentle placement window
            else:
                ws = 1.0
            W_list.append(ws)
    feats_flat = np.concatenate(all_feats, axis=0)
    return (
        np.stack(X_list, axis=0).astype(np.float32),
        np.stack(Y_list, axis=0).astype(np.float32),
        np.array(W_list, dtype=np.float32),
        feats_flat.mean(axis=0).astype(np.float32),
        feats_flat.std(axis=0).astype(np.float32),
    )


def train_model(
    obs_list: list[np.ndarray],
    act_list: list[np.ndarray],
    *,
    hist_len: int = 8,
    chunk_len: int = 10,
    hidden: int = 768,
    epochs: int = 240,
    batch_size: int = 512,
    lr: float = 8e-4,
    noise_std: float = 0.0015,
    ema_decay: float = 0.992,
    ckpt_init: str | None = None,
    seed: int = 0,
    device_str: str = "cuda",
) -> ActionChunkPolicy:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    X, Y, W_s, obs_mean, obs_std = build_training_windows(obs_list, act_list, hist_len=hist_len, chunk_len=chunk_len)
    # Per-chunk-step normalization (H, 14) so j=0 (immediate next action!) gets FULL precision gradient instead of 1/64x!
    act_mean = Y.mean(axis=0)
    act_std = Y.std(axis=0)

    feat_dim = X.shape[-1]
    act_dim = Y.shape[-1]
    model = ActionChunkPolicy(
        feat_dim=feat_dim, act_dim=act_dim,
        hist_len=hist_len, chunk_len=chunk_len, hidden=hidden,
    ).to(device)
    if ckpt_init and Path(ckpt_init).exists():
        sd = torch.load(ckpt_init, map_location=device, weights_only=True)
        model.load_state_dict(sd["state_dict"])
    model.set_norm(obs_mean, obs_std, act_mean, act_std)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    X_t = torch.from_numpy(X).to(device)
    Y_t = (torch.from_numpy(Y).to(device) - model.act_mean.unsqueeze(0)) / model.act_std.unsqueeze(0)
    W_t = torch.from_numpy(W_s / W_s.mean()).to(device).view(-1, 1, 1)
    w_dim = torch.ones(act_dim, device=device)
    w_dim[6] = 2.5   # Gripper L width accuracy
    w_dim[13] = 2.5  # Gripper R width accuracy
    w_time = torch.exp(-0.15 * torch.arange(chunk_len, device=device, dtype=torch.float32)).view(1, chunk_len, 1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    N = len(X_t)
    print(f"  [train] samples={N} feat_dim={feat_dim} hist={hist_len} chunk={chunk_len} hidden={hidden} epochs={epochs} per_step_norm=True", flush=True)
    model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, device=device)
        tot_loss = 0.0
        n_b = 0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_t[idx]
            if noise_std > 0:
                xb = xb + torch.randn_like(xb) * (noise_std * model.obs_std)
            yb = Y_t[idx]
            wb = W_t[idx]
            pred = model(xb)
            diff = pred - yb
            loss = (wb * w_time * w_dim * (0.4 * diff * diff + 0.6 * nn.functional.smooth_l1_loss(pred, yb, beta=0.06, reduction="none"))).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep in (1, 20, 60, 120, 180, epochs):
            print(f"  [train] ep={ep:3d}/{epochs} loss={tot_loss/max(1,n_b):.5f} lr={sched.get_last_lr()[0]:.2e}", flush=True)
    ema_model.set_norm(obs_mean, obs_std, act_mean, act_std)
    ema_model.eval()
    return ema_model


def _run_eval_single(args) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from uipc_bimanual_bag_env import DualPiperUipcExpert, UipcBimanualBagEnv

    device = torch.device("cpu")  # Tiny MLP inference on CPU takes 0.3ms, leaves 100% GPU for libuipc!
    sd = torch.load(args.eval_ckpt, map_location=device, weights_only=True)
    meta = sd["meta"]
    def _load_list(sds):
        out = []
        for st in sds:
            m_i = ActionChunkPolicy(
                feat_dim=meta["feat_dim"], act_dim=meta["act_dim"],
                hist_len=meta["hist_len"], chunk_len=meta["chunk_len"], hidden=meta["hidden"],
            ).to(device)
            m_i.load_state_dict(st)
            m_i.eval()
            out.append(m_i)
        return out
    split_by_side = bool(meta.get("split_by_side", False))
    if split_by_side:
        models_neg = _load_list(sd["state_dicts_neg"])
        models_pos = _load_list(sd["state_dicts_pos"])
        models = None
    else:
        state_dicts = sd["state_dicts"] if "state_dicts" in sd else [sd["state_dict"]]
        models = _load_list(state_dicts)
        models_neg = models_pos = None
    K = meta["hist_len"]
    H = meta["chunk_len"]

    env = UipcBimanualBagEnv(
        scale=args.scale,
        newton_max_iter=args.newton_max_iter,
        beta_tol=args.beta_tol,
    )
    if args.cup_mass_mult != 1.0:
        env.cup_density *= float(args.cup_mass_mult)

    seed = int(args.eval_single_seed)
    shard_dir = Path(args.eval_shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        obs = env.reset(seed=seed, randomize=True)
        expert = DualPiperUipcExpert(env) if args.dagger_collect else None
        hist = [obs.copy() for _ in range(K)]
        pred_chunks = []
        dag_obs, dag_act = [], []
        fem_list, abd_list, qL_list, wL_list, qR_list, wR_list = [], [], [], [], [], []

        for step in range(env.max_steps):
            obs_win = np.stack(hist[-K:], axis=0)
            active_models = (models_neg if float(obs[59]) < 0.0 else models_pos) if split_by_side else models
            rel_chunk = np.mean([m_i.predict_chunk(obs_win, device) for m_i in active_models], axis=0)
            abs_chunk = rel_chunk.copy()
            abs_chunk[:, 0:6] += obs[0:6]
            abs_chunk[:, 7:13] += obs[16:22]
            pred_chunks.append((step, abs_chunk))

            acts_here, weights_arm, weights_grip = [], [], []
            for st_t, ch in pred_chunks[-H:]:
                off = step - st_t
                if 0 <= off < H:
                    acts_here.append(ch[off])
                    weights_arm.append(np.exp(-args.temp_k * off))
                    weights_grip.append(np.exp(-args.temp_k_grip * off))
            acts_mat = np.stack(acts_here, axis=0)
            w_arm = np.array(weights_arm, dtype=np.float64); w_arm /= w_arm.sum()
            w_grp = np.array(weights_grip, dtype=np.float64); w_grp /= w_grp.sum()
            act = np.sum(acts_mat * w_arm[:, None], axis=0)
            act[6] = float(np.sum(acts_mat[:, 6] * w_grp))
            act[13] = float(np.sum(acts_mat[:, 13] * w_grp))

            if args.explore_std > 0.0:
                rng_e = np.random.default_rng(seed * 1000 + step)
                act[0:6] += rng_e.normal(0.0, args.explore_std, size=6)
                act[7:13] += rng_e.normal(0.0, args.explore_std, size=6)

            if args.self_imitate:
                dag_obs.append(obs.copy())
                dag_act.append(act.astype(np.float32))
            elif args.dagger_collect:
                qLe, wLe, qRe, wRe, _ = expert.act(step)
                dag_obs.append(obs.copy())
                dag_act.append(np.concatenate([qLe, [wLe], qRe, [wRe]]).astype(np.float32))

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
        m["seed"] = seed
        m["wall_s"] = float(time.perf_counter() - t0)
        m["bin_xy"] = env.bin_xy
        m["bin_yaw"] = env.bin_yaw
        m["target_xy"] = env.target_xy

        if args.record_traj and args.save_traj_dir:
            Path(args.save_traj_dir).mkdir(parents=True, exist_ok=True)
            p = Path(args.save_traj_dir) / f"policy_traj_s{seed:04d}_ok{int(m['success'])}.npz"
            np.savez_compressed(
                p,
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

        if args.self_imitate and dag_obs and m["success"]:
            # Rejection-Sampled Self-Imitation RL (ReST): keep ONLY 100% verified successful on-policy rollouts!
            np.savez_compressed(
                shard_dir / f"dag_s{seed:04d}.npz",
                obs=np.stack(dag_obs, axis=0),
                actions=np.stack(dag_act, axis=0),
                kept_frames=np.int32(len(dag_obs)),
            )
        elif args.dagger_collect and dag_obs:
            keep_n = len(dag_obs) if m["lifted_over_bin"] else min(26, len(dag_obs))
            np.savez_compressed(
                shard_dir / f"dag_s{seed:04d}.npz",
                obs=np.stack(dag_obs[:keep_n], axis=0),
                actions=np.stack(dag_act[:keep_n], axis=0),
                kept_frames=np.int32(keep_n),
            )
        (shard_dir / f"eval_s{seed:04d}.json").write_text(json.dumps(m))
        print(
            f"[eval] seed={seed:04d} ok={int(m['success'])} "
            f"mouth={m['min_mouth_ratio']*100:4.1f}% zmax={m['max_bag_z_min']:.3f} "
            f"dtgt={m['dist_tgt_m']:.3f} cupd={m['cup_bag_max_d']:.3f} "
            f"ret={m['retract_min_m']*1000:4.0f}mm wall={m['wall_s']:.1f}s",
            flush=True,
        )
    finally:
        env.close()


def eval_policy_parallel(
    ckpt_path: Path,
    seeds: list[int],
    workers: int,
    shard_dir: Path,
    *,
    dagger_collect: bool = False,
    self_imitate: bool = False,
    explore_std: float = 0.0,
    save_traj_dir: str = "",
    save_traj_n: int = 0,
    temp_k: float = 0.25,
    temp_k_grip: float = 0.85,
    beta_tol: float = 0.01,
    newton_max_iter: int = 6,
    scale: float = 0.85,
    cup_mass_mult: float = 1.0,
):
    shard_dir.mkdir(parents=True, exist_ok=True)
    save_set = set(seeds[:save_traj_n])

    def _one(idx: int, seed: int) -> dict:
        meta_path = shard_dir / f"eval_s{seed:04d}.json"
        if meta_path.exists():
            return json.loads(meta_path.read_text())
        if idx < workers:
            time.sleep(idx * 0.8)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--datasets", "UNUSED",
            "--outdir", str(shard_dir),
            "--eval-single-seed", str(seed),
            "--eval-ckpt", str(ckpt_path),
            "--eval-shard-dir", str(shard_dir),
            "--temp-k", str(temp_k),
            "--temp-k-grip", str(temp_k_grip),
            "--explore-std", str(explore_std),
            "--beta-tol", str(beta_tol),
            "--newton-max-iter", str(newton_max_iter),
            "--scale", str(scale),
            "--cup-mass-mult", str(cup_mass_mult),
        ]
        if self_imitate:
            cmd.append("--self-imitate")
        elif dagger_collect:
            cmd.append("--dagger-collect")
        if seed in save_set and save_traj_dir:
            cmd.extend(["--record-traj", "--save-traj-dir", str(save_traj_dir)])
        for attempt in range(1, 3):
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout.splitlines():
                if line.startswith("[eval]"):
                    print(line, flush=True)
            if proc.returncode == 0 and meta_path.exists():
                return json.loads(meta_path.read_text())
            print(f"[eval-retry] seed={seed:04d} attempt={attempt} rc={proc.returncode}", flush=True)
            time.sleep(2.0)
        return {"seed": int(seed), "success": False, "zero_nan": False, "mouth_cinched": False, "lifted_over_bin": False, "bag_in_zone": False, "trash_contained": False, "both_open": False, "min_mouth_ratio": 1.0, "dist_tgt_m": 1.0, "max_bag_z_min": 0.0, "retract_min_m": 0.0}

    ms = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, idx, s) for idx, s in enumerate(seeds)]
        for fut in as_completed(futs):
            ms.append(fut.result())
    ms.sort(key=lambda m: m["seed"])

    dag_obs, dag_act = [], []
    if dagger_collect or self_imitate:
        for m in ms:
            dp = shard_dir / f"dag_s{m['seed']:04d}.npz"
            if dp.exists():
                dd = np.load(dp)
                dag_obs.append(dd["obs"])
                dag_act.append(dd["actions"])
    return ms, dag_obs, dag_act


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", required=True, help="Comma-separated demos.npz files")
    p.add_argument("--outdir", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--dagger-rounds", type=int, default=2)
    p.add_argument("--dagger-eps", type=int, default=24)
    p.add_argument("--eval-eps", type=int, default=48)
    p.add_argument("--eval-seed-offset", type=int, default=10000)
    p.add_argument("--save-traj-n", type=int, default=8)
    p.add_argument("--hidden", type=int, default=768)
    p.add_argument("--hist-len", type=int, default=8)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--beta-tol", type=float, default=0.01)
    p.add_argument("--newton-max-iter", type=int, default=6)
    p.add_argument("--temp-k", type=float, default=0.25)
    p.add_argument("--temp-k-grip", type=float, default=0.85)
    p.add_argument("--explore-std", type=float, default=0.0)
    p.add_argument("--self-imitate", action="store_true", help="Use ReST rejection-sampled self-imitation RL instead of open-loop DAgger")
    p.add_argument("--num-ensemble", type=int, default=1, help="Train an N-member deep ensemble into one checkpoint")
    p.add_argument("--split-by-side", action="store_true", help="Train dedicated side-routed ensembles for bin_y<0 (R->L) and bin_y>=0 (L->R)")
    p.add_argument("--noise-std", type=float, default=0.0015)
    p.add_argument("--scale", type=float, default=0.85)
    p.add_argument("--cup-mass-mult", type=float, default=1.0)
    p.add_argument("--eval-only-ckpt", default="")
    p.add_argument("--eval-single-seed", type=int, default=None)
    p.add_argument("--eval-ckpt", default="")
    p.add_argument("--eval-shard-dir", default="")
    p.add_argument("--dagger-collect", action="store_true")
    p.add_argument("--record-traj", action="store_true")
    p.add_argument("--save-traj-dir", default="")
    args = p.parse_args()

    if args.eval_single_seed is not None:
        _run_eval_single(args)
        return

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only_ckpt:
        ckpt_path = Path(args.eval_only_ckpt)
        eval_seeds = [args.eval_seed_offset + i for i in range(args.eval_eps)]
        traj_dir = str(out_dir / "eval_trajs") if args.save_traj_n > 0 else ""
        ms, _, _ = eval_policy_parallel(
            ckpt_path, eval_seeds, workers=args.workers, shard_dir=out_dir / "eval_shards",
            dagger_collect=False, save_traj_dir=traj_dir, save_traj_n=args.save_traj_n,
            temp_k=args.temp_k, temp_k_grip=args.temp_k_grip, beta_tol=args.beta_tol, newton_max_iter=args.newton_max_iter,
            scale=args.scale, cup_mass_mult=args.cup_mass_mult,
        )
        sr = sum(1 for m in ms if m["success"]) / max(1, len(ms))
        sub = {k: sum(1 for m in ms if m.get(k, False)) / max(1, len(ms)) for k in ("zero_nan", "mouth_cinched", "lifted_over_bin", "bag_in_zone", "trash_contained", "both_open")}
        rec = {
            "ckpt": str(ckpt_path),
            "scale": args.scale,
            "cup_mass_mult": args.cup_mass_mult,
            "eval_eps": len(ms),
            "success": sum(1 for m in ms if m["success"]),
            "success_rate": sr,
            "sub_rates": sub,
            "mean_min_mouth_ratio": float(np.mean([m["min_mouth_ratio"] for m in ms])),
            "mean_dist_tgt_m": float(np.mean([m["dist_tgt_m"] for m in ms])),
            "mean_max_bag_z_min": float(np.mean([m["max_bag_z_min"] for m in ms])),
            "mean_retract_min_m": float(np.mean([m["retract_min_m"] for m in ms])),
            "per_episode": ms,
        }
        (out_dir / "eval_only_summary.json").write_text(json.dumps(rec, indent=2))
        print(f"=== EVAL-ONLY SR={sr*100:.1f}% ({rec['success']}/{len(ms)}) ===", flush=True)
        print(json.dumps({k: v for k, v in rec.items() if k != "per_episode"}, indent=2), flush=True)
        return

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    for ds in args.datasets.split(","):
        ds = ds.strip()
        if not ds or not Path(ds).exists():
            continue
        d = np.load(ds)
        for i in range(len(d["obs"])):
            obs_list.append(d["obs"][i])
            act_list.append(d["actions"][i])
    total_frames = sum(len(x) for x in obs_list)
    print(f"Loaded {len(obs_list)} demos ({total_frames} frames) -> obs_dim={obs_list[0].shape[-1]}, act_dim={act_list[0].shape[-1]}", flush=True)

    history_log = []
    ckpt_path = out_dir / "policy_r0.pt"
    best_sr = -1.0
    best_ckpt = ckpt_path

    for rnd in range(args.dagger_rounds + 1):
        tot_f = sum(len(x) for x in obs_list)
        print(f"\n================ ROUND {rnd} (buffer={len(obs_list)} clips, {tot_f} frames, ens={args.num_ensemble}, split_by_side={args.split_by_side}) ================", flush=True)
        feat_dim_saved = 94
        act_dim_saved = 14
        ckpt_path = out_dir / f"policy_r{rnd}.pt"
        if args.split_by_side:
            neg_idx = [i for i, ob in enumerate(obs_list) if float(ob[0, 59]) < 0.0]
            pos_idx = [i for i, ob in enumerate(obs_list) if float(ob[0, 59]) >= 0.0]
            print(f"  [split-by-side] neg(R->L)={len(neg_idx)} clips | pos(L->R)={len(pos_idx)} clips", flush=True)
            sds_neg, sds_pos = [], []
            for side_name, idxs, target_list, seed_off in [
                ("neg(R->L)", neg_idx, sds_neg, 0),
                ("pos(L->R)", pos_idx, sds_pos, 50),
            ]:
                sub_obs = [obs_list[i] for i in idxs]
                sub_act = [act_list[i] for i in idxs]
                for mi in range(args.num_ensemble):
                    print(f"--- Training {side_name} member {mi+1}/{args.num_ensemble} (seed={rnd*100+seed_off+mi}) ---", flush=True)
                    model = train_model(
                        sub_obs, sub_act,
                        hist_len=args.hist_len, chunk_len=args.chunk_len, hidden=args.hidden,
                        epochs=args.epochs if rnd == 0 else max(80, args.epochs // 2),
                        lr=8e-4 if rnd == 0 else 3e-4,
                        noise_std=args.noise_std,
                        seed=rnd * 100 + seed_off + mi,
                    )
                    feat_dim_saved = int(model.feat_dim)
                    act_dim_saved = int(model.act_dim)
                    target_list.append({k: v.cpu() for k, v in model.state_dict().items()})
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            save_obj = {
                "state_dicts_neg": sds_neg,
                "state_dicts_pos": sds_pos,
                "meta": {
                    "obs_dim": int(obs_list[0].shape[-1]),
                    "feat_dim": feat_dim_saved,
                    "act_dim": act_dim_saved,
                    "hist_len": args.hist_len,
                    "chunk_len": args.chunk_len,
                    "hidden": args.hidden,
                    "num_ensemble": args.num_ensemble,
                    "split_by_side": True,
                },
            }
            torch.save(save_obj, ckpt_path)
        else:
            member_sds = []
            for mi in range(args.num_ensemble):
                print(f"--- Training ensemble member {mi+1}/{args.num_ensemble} (seed={rnd*100+mi}) ---", flush=True)
                model = train_model(
                    obs_list, act_list,
                    hist_len=args.hist_len, chunk_len=args.chunk_len, hidden=args.hidden,
                    epochs=args.epochs if rnd == 0 else max(80, args.epochs // 2),
                    lr=8e-4 if rnd == 0 else 3e-4,
                    noise_std=args.noise_std,
                    ckpt_init=str(best_ckpt) if (rnd > 0 and args.num_ensemble == 1) else None,
                    seed=rnd * 100 + mi,
                )
                feat_dim_saved = int(model.feat_dim)
                act_dim_saved = int(model.act_dim)
                member_sds.append({k: v.cpu() for k, v in model.state_dict().items()})
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            save_obj = {
                "state_dicts": member_sds,
                "state_dict": member_sds[0],
                "meta": {
                    "obs_dim": int(obs_list[0].shape[-1]),
                    "feat_dim": feat_dim_saved,
                    "act_dim": act_dim_saved,
                    "hist_len": args.hist_len,
                    "chunk_len": args.chunk_len,
                    "hidden": args.hidden,
                    "num_ensemble": args.num_ensemble,
                    "split_by_side": False,
                },
            }
            torch.save(save_obj, ckpt_path)

        is_last = (rnd == args.dagger_rounds)
        eval_seeds = [args.eval_seed_offset + i for i in range(args.eval_eps if is_last else min(24, args.eval_eps))]
        traj_dir = str(out_dir / f"eval_trajs_r{rnd}")
        ms, _, _ = eval_policy_parallel(
            ckpt_path, eval_seeds, workers=args.workers, shard_dir=out_dir / f"eval_shards_r{rnd}",
            dagger_collect=False, save_traj_dir=traj_dir, save_traj_n=args.save_traj_n if is_last else 3,
            temp_k=args.temp_k, temp_k_grip=args.temp_k_grip, beta_tol=args.beta_tol, newton_max_iter=args.newton_max_iter,
        )
        (out_dir / f"eval_r{rnd}.json").write_text(json.dumps(ms, indent=2))
        sr = sum(1 for m in ms if m["success"]) / max(1, len(ms))
        sub = {k: sum(1 for m in ms if m.get(k, False)) / max(1, len(ms)) for k in ("zero_nan", "mouth_cinched", "lifted_over_bin", "bag_in_zone", "trash_contained", "both_open")}
        rec = {
            "round": rnd,
            "buffer_clips": int(len(obs_list)),
            "buffer_frames": int(tot_f),
            "eval_eps": len(ms),
            "success": sum(1 for m in ms if m["success"]),
            "success_rate": sr,
            "sub_rates": sub,
            "mean_min_mouth_ratio": float(np.mean([m["min_mouth_ratio"] for m in ms])),
            "mean_dist_tgt_m": float(np.mean([m["dist_tgt_m"] for m in ms])),
            "mean_max_bag_z_min": float(np.mean([m["max_bag_z_min"] for m in ms])),
            "mean_retract_min_m": float(np.mean([m["retract_min_m"] for m in ms])),
        }
        history_log.append(rec)
        if sr >= best_sr:
            best_sr = sr
            best_ckpt = ckpt_path
            torch.save(torch.load(ckpt_path, map_location="cpu", weights_only=True), out_dir / "best_policy.pt")
        print(f"=== ROUND {rnd} UNSEEN EVAL: SR={sr*100:.1f}% ({rec['success']}/{len(ms)}) [best={best_sr*100:.1f}%] ===", flush=True)
        print(json.dumps(rec, indent=2), flush=True)
        (out_dir / "train_eval_history.json").write_text(json.dumps(history_log, indent=2))

        if not is_last:
            dag_seeds = [5000 + rnd * 1000 + i for i in range(args.dagger_eps)]
            mode_name = "ReST-SelfImitate" if args.self_imitate else "DAgger"
            print(f"[{mode_name} r{rnd}] Collecting {len(dag_seeds)} online policy rollouts...", flush=True)
            _, new_obs, new_act = eval_policy_parallel(
                best_ckpt, dag_seeds, workers=args.workers, shard_dir=out_dir / f"dag_shards_r{rnd}",
                dagger_collect=(not args.self_imitate), self_imitate=args.self_imitate,
                explore_std=0.005 if args.self_imitate else 0.0,
                temp_k=args.temp_k, temp_k_grip=args.temp_k_grip, beta_tol=args.beta_tol, newton_max_iter=args.newton_max_iter,
            )
            if new_obs:
                obs_list.extend(new_obs)
                act_list.extend(new_act)
                added_f = sum(len(x) for x in new_obs)
                print(f"[{mode_name} r{rnd}] Aggregated +{len(new_obs)} successful clips (+{added_f} frames) -> buffer={len(obs_list)} clips", flush=True)


if __name__ == "__main__":
    main()
