"""Pure-Sparse 0/1 Frozen-BC Residual Ensemble Actor-Critic (RL-ResAC v4) on Native GPU libuipc True-Drawstring Trash Bag.

Key fixes & upgrades over RL-ResAC v3:
1. FIXED CRITICAL GRIPPER CLIP BUG: env.step_joints uses full jaw width [0.0, 0.10] m (Stage 7B opens to 0.080 m!).
   v1/v2/v3 erroneously clipped act[6]/act[13] to 0.045 m, breaking retract release (7/11 lost seeds!) and injecting
   a -32 mm (-128x normalized) fake gripper residual that actively trained the residual actor to close jaws on release.
2. EXACT BC BASELINE PARITY: default --temp-k 0.35 --temp-k-grip 0.90 matching policy_v5_dualside (47.9% = 23/48).
   Iter-0 deterministic policy is verified bit-for-bit identical to policy_v5_dualside.
3. 3-MEMBER COMPACT REGULARIZED RESIDUAL ENSEMBLE (Zero-Init, Separate Arm/Gripper Heads, Dropout-Free):
   - Hidden=128 + weight_decay=1e-2 + output L2 regularization + 3-member bootstrap averaging -> smooth low-variance
     generalization on unseen seeds instead of high-variance single-MLP extrapolation.
   - Decoupled arm (12-D) & gripper (2-D) output heads with balanced scale (1 mrad arm / 1 mm grip).
4. HIGH-SNR ON-MANIFOLD EXPLORATION (calibrated from v3 breakthrough stats):
   - rep=0: deterministic current policy (0 noise -> exact det_SR + clean win preservation)
   - rep=1: Dirichlet(2.2) + 0.5 mrad smooth residual (highest-SNR breakthrough regime)
   - rep=2: Dirichlet(1.5) + 1.0 mrad smooth residual
   - rep=3: Dirichlet(1.0) + 1.6 mrad smooth residual
5. STRICT PURE-SPARSE 0/1 TERMINAL REWARD (zero shaping, zero privileged timer leaks, zero expert queries):
   - 3-member Pure-Sparse Ensemble Value Critic V_psi(s) = P(R=1 | s) trained via BCE + 1-step TD on ALL rollouts
     (win + fail) -> per-frame TD credit assignment A_td(t) = clip(V(s_{t+15}) - V(s_t), 0, 0.5).
   - Hard anchor RMS trust region + monotonic best-checkpoint rollback + auto early-stop (>=90% or 2 evals no gain).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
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

from train_uipc_policy import ActionChunkPolicy, augment_obs_np

ARM_COLS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP_COLS = [6, 13]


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


def build_obs_hist_windows(obs_list: list[np.ndarray], hist_len: int = 8) -> np.ndarray:
    """Build (N, K, 94) pure physical relative-geometry observation history windows."""
    X_list = []
    for ob_raw in obs_list:
        ob_f = augment_obs_np(ob_raw)
        T = len(ob_raw)
        for t in range(T):
            h_idx = [max(0, t - hist_len + 1 + k) for k in range(hist_len)]
            X_list.append(ob_f[h_idx])
    return np.stack(X_list, axis=0).astype(np.float32)


class ResidualActor(nn.Module):
    """Compact Dropout-Free Zero-Init Residual Policy with decoupled arm & gripper heads."""

    def __init__(
        self,
        feat_dim: int = 94,
        act_dim: int = 14,
        hist_len: int = 8,
        hidden: int = 128,
        max_delta_arm: float = 0.012,
        max_delta_grip: float = 0.005,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.act_dim = act_dim
        self.hist_len = hist_len
        self.hidden = hidden
        self.max_delta_arm = float(max_delta_arm)
        self.max_delta_grip = float(max_delta_grip)

        self.arm_net = nn.Sequential(
            nn.Linear(feat_dim * hist_len, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.arm_head = nn.Linear(hidden, 12)
        nn.init.zeros_(self.arm_head.weight)
        nn.init.zeros_(self.arm_head.bias)

        self.grip_net = nn.Sequential(
            nn.Linear(feat_dim * hist_len, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
        )
        self.grip_head = nn.Linear(hidden // 2, 2)
        nn.init.zeros_(self.grip_head.weight)
        nn.init.zeros_(self.grip_head.bias)

        self.register_buffer("obs_mean", torch.zeros(feat_dim))
        self.register_buffer("obs_std", torch.ones(feat_dim))

    def set_obs_norm(self, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        self.obs_mean.copy_(obs_mean)
        self.obs_std.copy_(torch.clamp(obs_std, min=1e-4))

    def forward(self, feat_hist: torch.Tensor) -> torch.Tensor:
        x = (feat_hist - self.obs_mean) / self.obs_std
        x = x.reshape(x.shape[0], -1)
        arm = self.max_delta_arm * torch.tanh(self.arm_head(self.arm_net(x)))
        grp = self.max_delta_grip * torch.tanh(self.grip_head(self.grip_net(x)))
        # Assemble 14-D: [qL(6), wL(1), qR(6), wR(1)]
        return torch.cat([arm[:, 0:6], grp[:, 0:1], arm[:, 6:12], grp[:, 1:2]], dim=-1)


@torch.no_grad()
def predict_residual_ensemble(
    actors: list[ResidualActor], raw_obs_hist_np: np.ndarray, device: torch.device
) -> np.ndarray:
    feat_hist = augment_obs_np(raw_obs_hist_np)
    x = torch.as_tensor(feat_hist, dtype=torch.float32, device=device).unsqueeze(0)
    preds = [a(x)[0] for a in actors]
    return torch.stack(preds, dim=0).mean(dim=0).cpu().numpy().astype(np.float32)


class SparseValueCritic(nn.Module):
    """Pure-sparse 0/1 state value critic V(s) = P(success | s), strictly from terminal R in {0, 1}."""

    def __init__(self, feat_dim: int = 94, hist_len: int = 8, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim * hist_len, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.register_buffer("obs_mean", torch.zeros(feat_dim))
        self.register_buffer("obs_std", torch.ones(feat_dim))

    def set_obs_norm(self, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        self.obs_mean.copy_(obs_mean)
        self.obs_std.copy_(torch.clamp(obs_std, min=1e-4))

    def forward_logits(self, feat_hist: torch.Tensor) -> torch.Tensor:
        x = (feat_hist - self.obs_mean) / self.obs_std
        x = x.reshape(x.shape[0], -1)
        return self.net(x).squeeze(-1)

    def forward(self, feat_hist: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(feat_hist))


def _load_bc_ensemble(bc_ckpt: Path, device: torch.device):
    sd = torch.load(bc_ckpt, map_location=device, weights_only=True)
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
            for p in m.parameters():
                p.requires_grad_(False)
            out.append(m)
        return out

    assert meta.get("split_by_side", False), "Expected dual-side BC checkpoint"
    return _mk(sd["state_dicts_neg"]), _mk(sd["state_dicts_pos"]), meta


def _save_res_ckpt(
    path: Path,
    bc_ckpt: Path,
    res_neg_list: list[ResidualActor],
    res_pos_list: list[ResidualActor],
    meta: dict,
):
    a0 = res_neg_list[0]
    torch.save({
        "bc_ckpt": str(bc_ckpt),
        "res_neg_list": [{k: v.cpu() for k, v in a.state_dict().items()} for a in res_neg_list],
        "res_pos_list": [{k: v.cpu() for k, v in a.state_dict().items()} for a in res_pos_list],
        "res_cfg": {
            "feat_dim": a0.feat_dim,
            "act_dim": a0.act_dim,
            "hist_len": a0.hist_len,
            "hidden": a0.hidden,
            "max_delta_arm": a0.max_delta_arm,
            "max_delta_grip": a0.max_delta_grip,
        },
        "meta": meta,
    }, path)


def _load_res_ckpt(res_ckpt: Path, device: torch.device):
    sd = torch.load(res_ckpt, map_location=device, weights_only=True)
    cfg = sd["res_cfg"]

    def _mk(sds):
        out = []
        for st in sds:
            a = ResidualActor(**cfg).to(device)
            a.load_state_dict(st)
            a.eval()
            out.append(a)
        return out

    return _mk(sd["res_neg_list"]), _mk(sd["res_pos_list"]), Path(sd["bc_ckpt"]), sd["meta"]


def _run_worker(args) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    from uipc_bimanual_bag_env import UipcBimanualBagEnv

    device = torch.device("cpu")
    res_neg_list, res_pos_list, bc_ckpt, meta = _load_res_ckpt(Path(args.policy_ckpt), device)
    bc_neg, bc_pos, _ = _load_bc_ensemble(bc_ckpt, device)
    K = int(meta["hist_len"])
    H = int(meta["chunk_len"])
    stride = int(args.macro_stride)

    env = UipcBimanualBagEnv(scale=args.scale, newton_max_iter=args.newton_max_iter, beta_tol=args.beta_tol)
    if args.cup_mass_mult != 1.0:
        env.cup_density *= float(args.cup_mass_mult)

    seed = int(args.worker_seed)
    rep = int(args.worker_rep)
    det = bool(args.deterministic) or (rep == 0)
    out_dir = Path(args.worker_outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"s{seed:05d}_r{rep:02d}"

    rng_np = np.random.default_rng(seed * 997 + rep * 131 + int(args.iter_idx) * 37 + 19)

    # High-SNR smooth low-frequency exploration calibrated from v3 breakthrough stats:
    # rep=0: 0 noise deterministic (bit-for-bit BC parity at iter 0!)
    # rep=1: Dirichlet(2.2) + 0.5 mrad smooth residual (sweet spot: highest breakthrough yield)
    # rep=2: Dirichlet(1.5) + 1.0 mrad smooth residual
    # rep=3: Dirichlet(1.0) + 1.6 mrad smooth residual
    arm_stds = [0.0, 0.0005, 0.0010, 0.0016]
    grip_stds = [0.0, 0.0004, 0.0008, 0.0012]
    dir_alphas = [100.0, 2.2, 1.5, 1.0]
    sc_arm = 0.0 if det else arm_stds[rep % len(arm_stds)] * float(args.noise_scale)
    sc_grp = 0.0 if det else grip_stds[rep % len(grip_stds)] * float(args.noise_scale)
    d_alpha = dir_alphas[rep % len(dir_alphas)]

    std_vec = np.full(meta["act_dim"], sc_arm, dtype=np.float32)
    std_vec[6] = sc_grp
    std_vec[13] = sc_grp
    max_eps = np.full(meta["act_dim"], 0.007, dtype=np.float32)
    max_eps[6] = 0.0035
    max_eps[13] = 0.0035

    t0 = time.perf_counter()
    try:
        obs = env.reset(seed=seed, randomize=True)
        is_neg = bool(float(obs[59]) < 0.0)
        models = bc_neg if is_neg else bc_pos
        res_actors = res_neg_list if is_neg else res_pos_list

        if det or len(models) == 1:
            ens_w = np.full(len(models), 1.0 / len(models), dtype=np.float32)
        else:
            ens_w = rng_np.dirichlet(np.full(len(models), d_alpha, dtype=np.float64)).astype(np.float32)
        mean_w = np.full(len(models), 1.0 / len(models), dtype=np.float32)

        hist = [obs.copy() for _ in range(K)]
        pred_chunks_mean = []
        pred_chunks_exp = []

        rec_obs, rec_delta_bc, rec_res_pred = [], [], []
        fem_list, abd_list, qL_list, wL_list, qR_list, wR_list = [], [], [], [], [], []
        prev_eps = np.zeros(meta["act_dim"], dtype=np.float32)
        target_eps = np.zeros(meta["act_dim"], dtype=np.float32)
        if not det:
            target_eps = np.clip(rng_np.standard_normal(meta["act_dim"]).astype(np.float32) * std_vec, -max_eps, max_eps)
            prev_eps = target_eps.copy()

        for step in range(env.max_steps):
            obs_win = np.stack(hist[-K:], axis=0)
            preds = np.stack([m_i.predict_chunk(obs_win, device) for m_i in models], axis=0)

            rel_mean = np.tensordot(mean_w, preds, axes=(0, 0))
            abs_mean = rel_mean.copy()
            abs_mean[:, 0:6] += obs[0:6]
            abs_mean[:, 7:13] += obs[16:22]
            pred_chunks_mean.append((step, abs_mean))

            def _temporal_blend(chunks_buf):
                acts_here, w_arm, w_grp = [], [], []
                for st_t, ch in chunks_buf[-H:]:
                    off = step - st_t
                    if 0 <= off < H:
                        acts_here.append(ch[off])
                        w_arm.append(math.exp(-args.temp_k * off))
                        w_grp.append(math.exp(-args.temp_k_grip * off))
                acts_mat = np.stack(acts_here, axis=0)
                wa = np.array(w_arm, dtype=np.float64); wa /= wa.sum()
                wg = np.array(w_grp, dtype=np.float64); wg /= wg.sum()
                out_a = np.sum(acts_mat * wa[:, None], axis=0)
                out_a[6] = float(np.sum(acts_mat[:, 6] * wg))
                out_a[13] = float(np.sum(acts_mat[:, 13] * wg))
                return out_a.astype(np.float32)

            base_act_bc = _temporal_blend(pred_chunks_mean)
            res_delta = predict_residual_ensemble(res_actors, obs_win, device)

            if det:
                act = (base_act_bc + res_delta).astype(np.float32)
            else:
                rel_exp = np.tensordot(ens_w, preds, axes=(0, 0))
                abs_exp = rel_exp.copy()
                abs_exp[:, 0:6] += obs[0:6]
                abs_exp[:, 7:13] += obs[16:22]
                pred_chunks_exp.append((step, abs_exp))
                base_act_exp = _temporal_blend(pred_chunks_exp)

                sub_idx = step % stride
                if step > 0 and sub_idx == 0:
                    prev_eps = target_eps.copy()
                    z = rng_np.standard_normal(meta["act_dim"]).astype(np.float32) * std_vec
                    target_eps = np.clip(0.55 * prev_eps + z, -max_eps, max_eps)
                alpha = 0.5 * (1.0 - math.cos(math.pi * float(sub_idx + 1) / float(stride)))
                cur_eps = (1.0 - alpha) * prev_eps + alpha * target_eps
                act = (base_act_exp + res_delta + cur_eps).astype(np.float32)

            # FIXED: Match env.step_joints full jaw width range [0.0, 0.10] m (retract opens to 0.080 m!)
            act[6] = float(np.clip(act[6], 0.0, 0.10))
            act[13] = float(np.clip(act[13], 0.0, 0.10))

            # Exact zero-lag executed residual relative to frozen BC mean (with same [0.0, 0.10] clipping!)
            bc_clipped = base_act_bc.copy()
            bc_clipped[6] = float(np.clip(bc_clipped[6], 0.0, 0.10))
            bc_clipped[13] = float(np.clip(bc_clipped[13], 0.0, 0.10))
            delta_from_bc = (act - bc_clipped).astype(np.float32)

            rec_obs.append(obs.astype(np.float32).copy())
            rec_delta_bc.append(delta_from_bc)
            rec_res_pred.append(res_delta.copy())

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
        m["worker_ok"] = True
        m["reward"] = 1.0 if m["success"] else 0.0
        m["seed"] = seed
        m["rep"] = rep
        m["is_neg"] = is_neg
        m["sc_arm"] = sc_arm
        m["det_rollout"] = det
        m["wall_s"] = float(time.perf_counter() - t0)
        m["bin_xy"] = env.bin_xy
        m["bin_yaw"] = env.bin_yaw
        m["target_xy"] = env.target_xy

        if not args.deterministic:
            np.savez_compressed(
                out_dir / f"roll_{tag}.npz",
                obs=np.stack(rec_obs, axis=0),
                delta_bc=np.stack(rec_delta_bc, axis=0),
                res_pred=np.stack(rec_res_pred, axis=0),
                reward=np.float32(m["reward"]),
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
    noise_scale: float,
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
            "--bc-ckpt", "UNUSED",
            "--outdir", str(out_dir),
            "--policy-ckpt", str(policy_ckpt),
            "--worker-seed", str(seed),
            "--worker-rep", str(rep),
            "--worker-outdir", str(out_dir),
            "--iter-idx", str(iter_idx),
            "--macro-stride", str(macro_stride),
            "--noise-scale", str(noise_scale),
            "--temp-k", str(temp_k),
            "--temp-k-grip", str(temp_k_grip),
            "--scale", str(scale),
            "--cup-mass-mult", str(cup_mass_mult),
        ]
        if deterministic:
            cmd.append("--deterministic")
        if seed in save_traj_seeds and rep == 0 and save_traj_dir:
            cmd.extend(["--record-traj", "--save-traj-dir", str(save_traj_dir)])
        last_err = ""
        for attempt in range(4):
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode == 0 and meta_path.exists():
                return json.loads(meta_path.read_text())
            last_err = (proc.stdout or "").strip()[-240:]
            time.sleep(3.0 + attempt * 2.0)
        print(f"  [WARN] worker failed after 4 tries: {tag} | err={last_err}", flush=True)
        return {
            "seed": seed, "rep": rep, "worker_ok": False, "success": False, "reward": 0.0, "zero_nan": False,
            "is_neg": False, "min_mouth_ratio": 1.0, "dist_tgt_m": 1.0, "max_bag_z_min": 0.0, "retract_min_m": 0.0,
        }

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i, s, r) for i, (s, r) in enumerate(jobs)]
        for f in as_completed(futs):
            results.append(f.result())
    results.sort(key=lambda m: (m["seed"], m["rep"]))
    return results


def train_sparse_value_ensemble(
    all_obs: list[np.ndarray],
    all_rew: list[float],
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    *,
    hist_len: int,
    device: torch.device,
    n_members: int = 3,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 4e-4,
    gamma: float = 0.996,
    seed: int = 0,
) -> tuple[list[SparseValueCritic], dict]:
    """Train 3-member BCE+TD Value Critic strictly from pure sparse R in {0, 1}."""
    if len(all_obs) < 8 or sum(all_rew) < 2 or sum(all_rew) > len(all_rew) - 2:
        return [], {"trained": False, "n_eps": len(all_obs)}

    X_list, X_next_list, R_mc_list, Done_list = [], [], [], []
    for ob, r in zip(all_obs, all_rew):
        ob_f = augment_obs_np(ob)
        T = len(ob)
        win = np.stack([[ob_f[max(0, t - hist_len + 1 + k)] for k in range(hist_len)] for t in range(T)], axis=0)
        X_list.append(win)
        win_next = np.concatenate([win[1:], win[-1:]], axis=0)
        X_next_list.append(win_next)
        g_mc = np.array([r * (gamma ** (T - 1 - t)) for t in range(T)], dtype=np.float32)
        R_mc_list.append(g_mc)
        dones = np.zeros(T, dtype=np.float32)
        dones[-1] = 1.0
        Done_list.append(dones)

    X_t = torch.from_numpy(np.concatenate(X_list, axis=0)).to(device)
    Xn_t = torch.from_numpy(np.concatenate(X_next_list, axis=0)).to(device)
    Rmc_t = torch.from_numpy(np.concatenate(R_mc_list, axis=0)).to(device)
    Done_t = torch.from_numpy(np.concatenate(Done_list, axis=0)).to(device)
    N = len(X_t)

    critics = []
    tot_bce = 0.0
    for mi in range(n_members):
        torch.manual_seed(seed * 31 + mi * 17 + 7)
        c = SparseValueCritic(feat_dim=X_t.shape[-1], hist_len=hist_len, hidden=128).to(device)
        c.set_obs_norm(obs_mean, obs_std)
        opt = torch.optim.AdamW(c.parameters(), lr=lr, weight_decay=1e-2)
        bce = nn.BCEWithLogitsLoss()
        c.train()
        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                xb = X_t[idx] + torch.randn_like(X_t[idx]) * (0.015 * obs_std)
                with torch.no_grad():
                    v_next = c(Xn_t[idx]) * (1.0 - Done_t[idx]) + Rmc_t[idx] * Done_t[idx]
                    tgt = torch.clamp(0.6 * Rmc_t[idx] + 0.4 * gamma * v_next, 0.0, 1.0)
                logits = c.forward_logits(xb)
                loss = bce(logits, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(c.parameters(), 1.0)
                opt.step()
        c.eval()
        with torch.no_grad():
            tot_bce += float(bce(c.forward_logits(X_t), Rmc_t).item())
        critics.append(c)

    return critics, {"trained": True, "n_eps": len(all_obs), "n_win": int(sum(all_rew)), "bce": round(tot_bce / n_members, 4)}


def compute_td_frame_weights(
    critics: list[SparseValueCritic],
    obs_clips: list[np.ndarray],
    clip_grp_w: list[float],
    *,
    hist_len: int,
    td_horizon: int,
    beta_td: float,
    device: torch.device,
) -> tuple[list[np.ndarray], float]:
    """Compute per-frame TD advantage weights from pure-sparse V(s) for each breakthrough clip."""
    w_clips = []
    pos_td_vals = []
    for ob, gw in zip(obs_clips, clip_grp_w):
        T = len(ob)
        if critics:
            ob_f = augment_obs_np(ob)
            win = np.stack([[ob_f[max(0, t - hist_len + 1 + k)] for k in range(hist_len)] for t in range(T)], axis=0).astype(np.float32)
            with torch.no_grad():
                wt = torch.from_numpy(win).to(device)
                v = torch.stack([c(wt) for c in critics], dim=0).mean(dim=0).cpu().numpy()
            idx_fut = np.minimum(T - 1, np.arange(T) + td_horizon)
            td_adv = np.clip(v[idx_fut] - v, 0.0, 0.5)
            pos_td_vals.append(float(td_adv.mean()))
            frame_w = gw * np.minimum(4.0, np.exp(td_adv / max(0.05, beta_td)))
        else:
            frame_w = np.full(T, gw, dtype=np.float32)
        w_clips.append(frame_w.astype(np.float32))
    mean_all = float(np.mean(np.concatenate(w_clips, axis=0)))
    w_clips = [(wc / max(1e-6, mean_all)).astype(np.float32) for wc in w_clips]
    return w_clips, float(np.mean(pos_td_vals)) if pos_td_vals else 0.0


def update_residual_ensemble_side(
    res_actors: list[ResidualActor],
    X_anc_t: torch.Tensor,
    brk_obs: list[np.ndarray],
    brk_delta: list[np.ndarray],
    brk_grp_w: list[float],
    det_win_obs: list[np.ndarray],
    det_win_delta: list[np.ndarray],
    critics: list[SparseValueCritic],
    *,
    hist_len: int,
    lr: float,
    epochs: int,
    batch_size: int,
    anchor_coef: float,
    anchor_rms_budget: float,
    max_rl_mix: float,
    out_l2: float,
    td_horizon: int,
    beta_td: float,
    device: torch.device,
    seed: int,
) -> dict:
    if len(brk_obs) < 1:
        return {
            "n_brk": 0, "n_det": len(det_win_obs), "rl_mix": 0.0,
            "brk_loss": 0.0, "anc_rms_mrad": 0.0, "brk_rms_mrad": 0.0, "early_stop": False,
        }

    W_clips, mean_td = compute_td_frame_weights(
        critics, brk_obs, brk_grp_w, hist_len=hist_len, td_horizon=td_horizon, beta_td=beta_td, device=device,
    )

    # Pre-build per-clip tensors so each ensemble member bootstraps clips cleanly
    clip_X = [torch.from_numpy(build_obs_hist_windows([ob], hist_len=hist_len)).to(device) for ob in brk_obs]
    clip_Y = [torch.from_numpy(dy.astype(np.float32)).to(device) for dy in brk_delta]
    clip_W = [torch.from_numpy(wc).to(device) for wc in W_clips]

    # Preservation anchor: BC demos (target=0) + clean deterministic rep=0 RL wins (target=winning residual)
    if det_win_obs:
        X_det_t = torch.from_numpy(build_obs_hist_windows(det_win_obs, hist_len=hist_len)).to(device)
        Y_det_t = torch.from_numpy(np.concatenate(det_win_delta, axis=0).astype(np.float32)).to(device)
        X_pres_t = torch.cat([X_anc_t, X_det_t], dim=0)
        Y_pres_t = torch.cat([torch.zeros((len(X_anc_t), 14), device=device, dtype=torch.float32), Y_det_t], dim=0)
    else:
        X_pres_t = X_anc_t
        Y_pres_t = torch.zeros((len(X_anc_t), 14), device=device, dtype=torch.float32)

    # Balanced scale: 1 unit = 1 mrad (arm) or 1 mm (gripper) -> zero cross-talk!
    scale_vec = torch.full((1, 14), 0.001, device=device, dtype=torch.float32)
    rl_mix = float(min(max_rl_mix, len(brk_obs) / (len(brk_obs) + 6.0)))
    loss_fn = nn.SmoothL1Loss(reduction="none", beta=1.0)
    N_pres = len(X_pres_t)
    eval_idx = torch.arange(0, len(X_anc_t), max(1, len(X_anc_t) // 2048), device=device)

    rng = np.random.default_rng(seed)
    losses, anc_rmss, brk_rmss, stops = [], [], [], []

    X_brk_all = torch.cat(clip_X, dim=0)
    for mi, res_actor in enumerate(res_actors):
        torch.manual_seed(seed * 29 + mi * 13 + 3)
        if len(brk_obs) >= 3:
            keep = rng.choice(len(brk_obs), size=len(brk_obs), replace=True)
            # Always include at least 75% unique coverage if tiny
            if len(set(keep.tolist())) < max(2, int(0.65 * len(brk_obs))):
                keep = np.arange(len(brk_obs))
        else:
            keep = np.arange(len(brk_obs))

        X_brk_t = torch.cat([clip_X[c] for c in keep], dim=0)
        Y_brk_t = torch.cat([clip_Y[c] for c in keep], dim=0)
        W_brk_t = torch.cat([clip_W[c] for c in keep], dim=0)
        N_brk = len(X_brk_t)
        steps_per_ep = max(10, min(36, N_brk // batch_size + 3))

        ema_actor = copy.deepcopy(res_actor).eval()
        opt = torch.optim.AdamW(res_actor.parameters(), lr=lr, weight_decay=1e-2)

        res_actor.train()
        early_stop = False
        last_brk_loss = 0.0
        for ep in range(epochs):
            ep_loss = 0.0
            for _ in range(steps_per_ep):
                r_idx = torch.randint(0, N_brk, (min(batch_size, N_brk),), device=device)
                xr = X_brk_t[r_idx] + torch.randn_like(X_brk_t[r_idx]) * (0.015 * res_actor.obs_std)
                pred_r = res_actor(xr)
                err_r = loss_fn(pred_r / scale_vec, Y_brk_t[r_idx] / scale_vec).mean(dim=-1)
                brk_loss = (err_r * W_brk_t[r_idx]).mean()

                a_idx = torch.randint(0, N_pres, (min(batch_size, N_pres),), device=device)
                xa = X_pres_t[a_idx] + torch.randn_like(X_pres_t[a_idx]) * (0.008 * res_actor.obs_std)
                pred_a = res_actor(xa)
                anc_loss = ((pred_a - Y_pres_t[a_idx]) / scale_vec).pow(2).mean()

                # Gentle residual-norm L2 prevents ungrounded drift on unseen OOD states
                reg_loss = (pred_r / scale_vec).pow(2).mean()

                loss = rl_mix * brk_loss + anchor_coef * anc_loss + out_l2 * reg_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(res_actor.parameters(), 0.5)
                opt.step()

                with torch.no_grad():
                    for pe, pc in zip(ema_actor.parameters(), res_actor.parameters()):
                        pe.mul_(0.92).add_(pc, alpha=0.08)
                ep_loss += float(brk_loss.item())

            last_brk_loss = ep_loss / steps_per_ep
            with torch.no_grad():
                p_anc = ema_actor(X_anc_t[eval_idx])[:, ARM_COLS]
                anc_rms = float(torch.sqrt((p_anc * p_anc).mean()).item())
            if anc_rms > anchor_rms_budget:
                early_stop = True
                break

        res_actor.load_state_dict(ema_actor.state_dict())
        res_actor.eval()
        losses.append(last_brk_loss)
        stops.append(early_stop)

    # Measure ensemble mean RMS on anchor & breakthrough states
    with torch.no_grad():
        p_anc_ens = torch.stack([a(X_anc_t[eval_idx]) for a in res_actors], dim=0).mean(dim=0)
        anc_rms = float(torch.sqrt(p_anc_ens[:, ARM_COLS].pow(2).mean()).item())
        p_brk_ens = torch.stack([a(X_brk_all[: min(2048, len(X_brk_all))]) for a in res_actors], dim=0).mean(dim=0)
        brk_rms = float(torch.sqrt(p_brk_ens[:, ARM_COLS].pow(2).mean()).item())
        brk_grip_rms = float(torch.sqrt(p_brk_ens[:, GRIP_COLS].pow(2).mean()).item())

    return {
        "n_brk": len(brk_obs),
        "n_det": len(det_win_obs),
        "rl_mix": round(rl_mix, 3),
        "brk_loss": round(float(np.mean(losses)), 4),
        "mean_td": round(mean_td, 4),
        "anc_rms_mrad": round(anc_rms * 1000.0, 3),
        "brk_rms_mrad": round(brk_rms * 1000.0, 3),
        "brk_grip_mm": round(brk_grip_rms * 1000.0, 3),
        "early_stop": any(stops),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bc-ckpt", required=True)
    p.add_argument("--anchor-demos", default="")
    p.add_argument("--outdir", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--seeds-per-iter", type=int, default=20)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--res-ensemble", type=int, default=3)
    p.add_argument("--res-hidden", type=int, default=128)
    p.add_argument("--macro-stride", type=int, default=36)
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--max-delta-arm", type=float, default=0.012)
    p.add_argument("--max-delta-grip", type=float, default=0.005)
    p.add_argument("--beta-grp", type=float, default=0.50)
    p.add_argument("--beta-td", type=float, default=0.20)
    p.add_argument("--td-horizon", type=int, default=15)
    p.add_argument("--max-awr-w", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--anchor-coef", type=float, default=0.8)
    p.add_argument("--anchor-rms-budget", type=float, default=0.00075)
    p.add_argument("--max-rl-mix", type=float, default=0.55)
    p.add_argument("--out-l2", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-eps", type=int, default=48)
    p.add_argument("--eval-seed-offset", type=int, default=10000)
    # Aligned with policy_v5_dualside (47.9% baseline)
    p.add_argument("--temp-k", type=float, default=0.35)
    p.add_argument("--temp-k-grip", type=float, default=0.90)
    p.add_argument("--scale", type=float, default=0.85)
    p.add_argument("--cup-mass-mult", type=float, default=1.0)
    p.add_argument("--beta-tol", type=float, default=0.01)
    p.add_argument("--newton-max-iter", type=int, default=6)
    p.add_argument("--eval-only-ckpt", default="")
    p.add_argument("--baseline-sr", type=float, default=0.479166, help="BC baseline unseen-48 SR (v5 cloth=0.479, v6 plastic=0.604)")
    p.add_argument("--save-traj-n", type=int, default=8)
    p.add_argument("--parity-seed", type=int, default=None, help="Run 1-seed iter-0 parity check and exit")
    # Worker flags
    p.add_argument("--policy-ckpt", default="")
    p.add_argument("--worker-seed", type=int, default=None)
    p.add_argument("--worker-rep", type=int, default=0)
    p.add_argument("--worker-outdir", default="")
    p.add_argument("--iter-idx", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ms = run_parallel_rollouts(
            policy_ckpt=ckpt, jobs=[(s, 0) for s in eval_seeds],
            workers=args.workers, out_dir=out_dir / "eval_shards", iter_idx=999,
            deterministic=True, macro_stride=args.macro_stride, noise_scale=0.0,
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
        print(f"=== RL-RESAC-V4 EVAL-ONLY SR={sr*100:.1f}% ({rec['success']}/{len(ms)}) | R->L={rec['sr_neg_R2L']*100:.1f}% L->R={rec['sr_pos_L2R']*100:.1f}% ===", flush=True)
        print(json.dumps({k: v for k, v in rec.items() if k != "per_episode"}, indent=2), flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bc_ckpt = Path(args.bc_ckpt).resolve()
    bc_neg, bc_pos, meta = _load_bc_ensemble(bc_ckpt, device)
    K = int(meta["hist_len"])

    def _init_res_list(obs_mean, obs_std):
        out = []
        for mi in range(args.res_ensemble):
            torch.manual_seed(1000 + mi * 73)
            a = ResidualActor(
                feat_dim=meta["feat_dim"], act_dim=meta["act_dim"], hist_len=K,
                hidden=args.res_hidden, max_delta_arm=args.max_delta_arm, max_delta_grip=args.max_delta_grip,
            ).to(device)
            a.set_obs_norm(obs_mean, obs_std)
            a.eval()
            out.append(a)
        return out

    res_neg_list = _init_res_list(bc_neg[0].obs_mean, bc_neg[0].obs_std)
    res_pos_list = _init_res_list(bc_pos[0].obs_mean, bc_pos[0].obs_std)

    cur_ckpt = out_dir / "rl_latest.pt"
    best_ckpt = out_dir / "best_rl_policy.pt"
    _save_res_ckpt(cur_ckpt, bc_ckpt, res_neg_list, res_pos_list, meta)
    _save_res_ckpt(best_ckpt, bc_ckpt, res_neg_list, res_pos_list, meta)

    if args.parity_seed is not None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ms = run_parallel_rollouts(
            policy_ckpt=cur_ckpt, jobs=[(args.parity_seed, 0)], workers=1,
            out_dir=out_dir / "parity_check", iter_idx=0, deterministic=True,
            macro_stride=args.macro_stride, noise_scale=0.0,
            temp_k=args.temp_k, temp_k_grip=args.temp_k_grip,
        )
        print("[PARITY]", json.dumps(ms[0], indent=2), flush=True)
        return

    anc_paths = [Path(s.strip()) for s in args.anchor_demos.split(",") if s.strip()]
    anc_obs, _ = load_demos(anc_paths)
    anc_obs_neg = [o for o in anc_obs if float(o[0, 59]) < 0.0]
    anc_obs_pos = [o for o in anc_obs if float(o[0, 59]) >= 0.0]
    X_anc_neg_t = torch.from_numpy(build_obs_hist_windows(anc_obs_neg, hist_len=K)).to(device)
    X_anc_pos_t = torch.from_numpy(build_obs_hist_windows(anc_obs_pos, hist_len=K)).to(device)
    print(
        f"[INIT] RL-ResAC v4 ready | Frozen BC={bc_ckpt.name} | ResEns={args.res_ensemble}x{args.res_hidden} | "
        f"Anchor R->L={len(anc_obs_neg)} ({len(X_anc_neg_t)}), L->R={len(anc_obs_pos)} ({len(X_anc_pos_t)}) | "
        f"grip_clip=[0,0.10] temp_k=({args.temp_k},{args.temp_k_grip}) stride={args.macro_stride} budget={args.anchor_rms_budget*1000:.2f}mrad",
        flush=True,
    )

    # Fresh balanced RL seeds (70000+ strictly disjoint from eval 10000..10047, demos 0..350, v1-v3 40000..69999)
    neg_pool, pos_pool = [], []
    sc = 70000
    need_each = args.iters * (args.seeds_per_iter // 2 + 2)
    while len(neg_pool) < need_each or len(pos_pool) < need_each:
        swap = bool(np.random.default_rng(sc).integers(0, 2) == 1)
        if not swap and len(neg_pool) < need_each:
            neg_pool.append(sc)
        elif swap and len(pos_pool) < need_each:
            pos_pool.append(sc)
        sc += 1

    all_obs_neg, all_rew_neg = [], []
    all_obs_pos, all_rew_pos = [], []
    brk_obs_neg, brk_delta_neg, brk_w_neg = [], [], []
    brk_obs_pos, brk_delta_pos, brk_w_pos = [], [], []
    det_obs_neg, det_delta_neg = [], []
    det_obs_pos, det_delta_pos = [], []

    best_sr = float(args.baseline_sr)  # frozen BC baseline unseen-48 SR
    no_gain_evals = 0
    cur_anchor_coef = float(args.anchor_coef)
    cur_rms_budget = float(args.anchor_rms_budget)
    history = []
    half = args.seeds_per_iter // 2

    for it in range(1, args.iters + 1):
        t_it0 = time.perf_counter()
        batch_seeds = neg_pool[(it - 1) * half : it * half] + pos_pool[(it - 1) * half : it * half]
        jobs = [(s, r) for s in batch_seeds for r in range(args.group_size)]
        roll_dir = out_dir / f"iter_{it:02d}_rolls"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ms = run_parallel_rollouts(
            policy_ckpt=cur_ckpt, jobs=jobs, workers=args.workers,
            out_dir=roll_dir, iter_idx=it, deterministic=False,
            macro_stride=args.macro_stride, noise_scale=args.noise_scale,
            temp_k=args.temp_k, temp_k_grip=args.temp_k_grip,
        )

        by_seed: dict[int, list[dict]] = {}
        for m in ms:
            by_seed.setdefault(m["seed"], []).append(m)

        n_mixed = n_all_win = n_all_fail = n_breakthrough = n_crashed = 0
        for s, grp in by_seed.items():
            grp.sort(key=lambda g: g["rep"])
            n_crashed += sum(1 for g in grp if not g.get("worker_ok", True))
            # Never mislabel an OOM/crashed rep=0 as a breakthrough!
            if not grp[0].get("worker_ok", True):
                continue
            valid_grp = [g for g in grp if g.get("worker_ok", True)]
            rews = np.array([g["reward"] for g in valid_grp], dtype=np.float32)
            r_mean = float(rews.mean())
            det_ok = bool(grp[0]["success"])

            loaded = {}
            for g in valid_grp:
                rp = roll_dir / f"roll_s{s:05d}_r{g['rep']:02d}.npz"
                if not rp.exists():
                    continue
                dd = np.load(rp)
                loaded[g["rep"]] = dd
                if g["is_neg"]:
                    all_obs_neg.append(dd["obs"])
                    all_rew_neg.append(float(g["reward"]))
                else:
                    all_obs_pos.append(dd["obs"])
                    all_rew_pos.append(float(g["reward"]))

            if r_mean >= 0.999:
                n_all_win += 1
            elif r_mean <= 0.001:
                n_all_fail += 1
                continue
            else:
                n_mixed += 1

            if det_ok:
                if 0 in loaded:
                    dd0 = loaded[0]
                    if grp[0]["is_neg"]:
                        det_obs_neg.append(dd0["obs"])
                        det_delta_neg.append(dd0["res_pred"])
                    else:
                        det_obs_pos.append(dd0["obs"])
                        det_delta_pos.append(dd0["res_pred"])
            else:
                n_breakthrough += 1
                adv = max(0.0, 1.0 - r_mean)
                grp_w = float(min(args.max_awr_w, math.exp(adv / args.beta_grp)))
                for g in valid_grp:
                    if g["rep"] > 0 and g["success"] and g["rep"] in loaded:
                        dd = loaded[g["rep"]]
                        w_eff = grp_w / (1.0 + 0.25 * (g["rep"] - 1))
                        if g["is_neg"]:
                            brk_obs_neg.append(dd["obs"])
                            brk_delta_neg.append(dd["delta_bc"])
                            brk_w_neg.append(w_eff)
                        else:
                            brk_obs_pos.append(dd["obs"])
                            brk_delta_pos.append(dd["delta_bc"])
                            brk_w_pos.append(w_eff)

        crit_neg, cv_neg = train_sparse_value_ensemble(
            all_obs_neg, all_rew_neg, bc_neg[0].obs_mean, bc_neg[0].obs_std,
            hist_len=K, device=device, seed=it * 53 + 1,
        )
        crit_pos, cv_pos = train_sparse_value_ensemble(
            all_obs_pos, all_rew_pos, bc_pos[0].obs_mean, bc_pos[0].obs_std,
            hist_len=K, device=device, seed=it * 53 + 2,
        )

        res_neg_list, res_pos_list, _, _ = _load_res_ckpt(best_ckpt, device)
        upd_neg = update_residual_ensemble_side(
            res_neg_list, X_anc_neg_t,
            brk_obs_neg, brk_delta_neg, brk_w_neg, det_obs_neg, det_delta_neg, crit_neg,
            hist_len=K, lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            anchor_coef=cur_anchor_coef, anchor_rms_budget=cur_rms_budget,
            max_rl_mix=args.max_rl_mix, out_l2=args.out_l2,
            td_horizon=args.td_horizon, beta_td=args.beta_td,
            device=device, seed=it * 101 + 1,
        )
        upd_pos = update_residual_ensemble_side(
            res_pos_list, X_anc_pos_t,
            brk_obs_pos, brk_delta_pos, brk_w_pos, det_obs_pos, det_delta_pos, crit_pos,
            hist_len=K, lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            anchor_coef=cur_anchor_coef, anchor_rms_budget=cur_rms_budget,
            max_rl_mix=args.max_rl_mix, out_l2=args.out_l2,
            td_horizon=args.td_horizon, beta_td=args.beta_td,
            device=device, seed=it * 101 + 2,
        )
        _save_res_ckpt(cur_ckpt, bc_ckpt, res_neg_list, res_pos_list, meta)
        _save_res_ckpt(out_dir / f"rl_iter{it:02d}.pt", bc_ckpt, res_neg_list, res_pos_list, meta)

        det_ms = [m for m in ms if m["rep"] == 0 and m.get("worker_ok", True)]
        exp_ms = [m for m in ms if m["rep"] > 0 and m.get("worker_ok", True)]
        det_sr = sum(1 for m in det_ms if m["success"]) / max(1, len(det_ms))
        exp_sr = sum(1 for m in exp_ms if m["success"]) / max(1, len(exp_ms))
        valid_seeds = [grp for grp in by_seed.values() if grp[0].get("worker_ok", True)]
        pass4 = sum(1 for grp in valid_seeds if any(g["success"] for g in grp if g.get("worker_ok", True))) / max(1, len(valid_seeds))
        it_wall = time.perf_counter() - t_it0

        rec = {
            "iter": it, "wall_s": round(it_wall, 1), "n_crashed": n_crashed,
            "det_sr": round(det_sr, 4), "exp_sr": round(exp_sr, 4), "pass4_sr": round(pass4, 4),
            "groups": {"mixed": n_mixed, "breakthrough": n_breakthrough, "all_win": n_all_win, "all_fail": n_all_fail},
            "buf": {
                "brk_neg": len(brk_obs_neg), "brk_pos": len(brk_obs_pos),
                "det_neg": len(det_obs_neg), "det_pos": len(det_obs_pos),
                "all_neg": len(all_obs_neg), "all_pos": len(all_obs_pos),
            },
            "critic_neg": cv_neg, "critic_pos": cv_pos,
            "upd_neg": upd_neg, "upd_pos": upd_pos,
        }
        print(
            f"[RL-RESAC-V4 iter={it:02d}/{args.iters}] det={det_sr*100:4.1f}% exp={exp_sr*100:4.1f}% pass@4={pass4*100:4.1f}% "
            f"brk={n_breakthrough} crash={n_crashed} buf_brk=({len(brk_obs_neg)},{len(brk_obs_pos)}) "
            f"anc_rms=({upd_neg['anc_rms_mrad']:.2f},{upd_pos['anc_rms_mrad']:.2f})mrad "
            f"brk_rms=({upd_neg['brk_rms_mrad']:.2f},{upd_pos['brk_rms_mrad']:.2f})mrad wall={it_wall:.0f}s",
            flush=True,
        )

        if (it % args.eval_every == 0) or (it == args.iters):
            eval_seeds = [args.eval_seed_offset + i for i in range(args.eval_eps)]
            ev_dir = out_dir / f"eval_iter{it:02d}"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ev_ms = run_parallel_rollouts(
                policy_ckpt=cur_ckpt, jobs=[(s, 0) for s in eval_seeds],
                workers=args.workers, out_dir=ev_dir / "shards", iter_idx=it,
                deterministic=True, macro_stride=args.macro_stride, noise_scale=0.0,
                temp_k=args.temp_k, temp_k_grip=args.temp_k_grip,
                save_traj_dir=str(ev_dir / "trajs"), save_traj_seeds=set(eval_seeds[:12]),
            )
            ev_crash = sum(1 for m in ev_ms if not m.get("worker_ok", True))
            ev_sr = sum(1 for m in ev_ms if m["success"]) / max(1, len(ev_ms))
            ev_neg = [m for m in ev_ms if m.get("is_neg", False)]
            ev_pos = [m for m in ev_ms if not m.get("is_neg", False)]
            ev_sr_neg = sum(1 for m in ev_neg if m["success"]) / max(1, len(ev_neg))
            ev_sr_pos = sum(1 for m in ev_pos if m["success"]) / max(1, len(ev_pos))
            ev_sub = {k: sum(1 for m in ev_ms if m.get(k, False)) / max(1, len(ev_ms)) for k in ("zero_nan", "mouth_cinched", "lifted_over_bin", "bag_in_zone", "trash_contained", "both_open")}
            rec["eval_unseen"] = {
                "eps": len(ev_ms),
                "crashed": ev_crash,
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
                _save_res_ckpt(best_ckpt, bc_ckpt, res_neg_list, res_pos_list, meta)
            else:
                no_gain_evals += 1
                if ev_sr < best_sr - 0.01:
                    cur_anchor_coef = min(8.0, cur_anchor_coef * 1.4)
                    cur_rms_budget = max(0.00030, cur_rms_budget * 0.80)
                    bn, bp, _, _ = _load_res_ckpt(best_ckpt, device)
                    _save_res_ckpt(cur_ckpt, bc_ckpt, bn, bp, meta)
            print(
                f"=== [RL-RESAC-V4 EVAL iter={it:02d}] UNSEEN-48 SR={ev_sr*100:.1f}% ({rec['eval_unseen']['success']}/{len(ev_ms)}) "
                f"[best={best_sr*100:.1f}% crash={ev_crash}] | R->L={ev_sr_neg*100:.1f}% L->R={ev_sr_pos*100:.1f}% | "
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
