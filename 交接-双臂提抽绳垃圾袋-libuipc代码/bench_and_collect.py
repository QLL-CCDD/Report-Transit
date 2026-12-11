"""Crash-proof, zero-VRAM-leak multi-process MPS benchmark + wide-domain Dual-PiPER X libuipc dataset collector.

Each episode runs in an isolated subprocess (ThreadPoolExecutor + subprocess.run) so:
1. OS/CUDA driver reclaims 100% of libuipc's CUDA mempool after every episode -> 0 MB VRAM leak forever.
2. Any transient CUDA/MPS child crash is automatically retried cleanly instead of hanging mp.Pool.
3. Per-episode JSON + demo shard are saved atomically on disk -> resumable across restarts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def _run_single_episode(args) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from uipc_bimanual_bag_env import UipcBimanualBagEnv, run_expert_episode

    out_dir = Path(args.outdir)
    ep_dir = out_dir / "ep_shards"
    ep_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.single_seed)
    rec_traj = bool(args.record_traj)

    env = UipcBimanualBagEnv(newton_max_iter=args.newton_max_iter, beta_tol=args.beta_tol, bag_material=args.bag_material,
                             expert_cfg=(json.loads(args.expert_cfg) if args.expert_cfg else None))
    t0 = time.perf_counter()
    try:
        res = run_expert_episode(env, seed=seed, randomize=args.randomize, record_traj=rec_traj, verbose=False)
        wall_s = time.perf_counter() - t0
        m = res["metrics"]
        m["seed"] = seed
        m["wall_s"] = float(wall_s)

        if rec_traj:
            traj_dir = out_dir / "trajs"
            traj_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(traj_dir / f"traj_s{seed:04d}.npz", **res["traj"])

        if args.save_dataset and m["success"]:
            np.savez_compressed(ep_dir / f"demo_s{seed:04d}.npz", obs=res["obs"], actions=res["actions"])

        (ep_dir / f"meta_s{seed:04d}.json").write_text(json.dumps(m))
        print(
            f"[ep] seed={seed:04d} ok={int(m['success'])} "
            f"mouth={m['min_mouth_ratio']*100:4.1f}% zmax={m['max_bag_z_min']:.3f} "
            f"dtgt={m['dist_tgt_m']:.3f} cupd={m['cup_bag_max_d']:.3f} "
            f"ret={m['retract_min_m']*1000:4.0f}mm ik={m['max_ik_pos_err_mm']:.1f}mm "
            f"fps={m['fps']:.1f} wall={wall_s:.1f}s",
            flush=True,
        )
    finally:
        env.close()


def _dispatch_one(seed: int, slot: int, args, save_traj: bool) -> dict:
    out_dir = Path(args.outdir)
    meta_path = out_dir / "ep_shards" / f"meta_s{seed:04d}.json"
    if meta_path.exists() and not args.overwrite:
        return json.loads(meta_path.read_text())

    # Small stagger on initial launch to avoid simultaneous CUDA context creation spikes
    if slot < args.workers:
        time.sleep(slot * 0.8)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--outdir", str(out_dir),
        "--single-seed", str(seed),
        "--beta-tol", str(args.beta_tol),
        "--newton-max-iter", str(args.newton_max_iter),
        "--bag-material", str(args.bag_material),
        "--expert-cfg", str(args.expert_cfg),
    ]
    if args.randomize:
        cmd.append("--randomize")
    if args.save_dataset:
        cmd.append("--save-dataset")
    if save_traj:
        cmd.append("--record-traj")

    for attempt in range(1, 3):
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout.splitlines():
            if line.startswith("[ep]"):
                print(line, flush=True)
        if proc.returncode == 0 and meta_path.exists():
            return json.loads(meta_path.read_text())
        print(f"[retry] seed={seed:04d} attempt={attempt} rc={proc.returncode} (retrying in 2s)", flush=True)
        time.sleep(2.0)

    return {"seed": int(seed), "success": False, "error": f"failed after 2 attempts (rc={proc.returncode})"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--episodes", type=int, default=24)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--seeds", default="", help="Optional comma-separated explicit seed list")
    p.add_argument("--only-side", choices=["all", "neg", "pos"], default="all", help="Filter seeds by bin_y < 0 (neg) or >= 0 (pos)")
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--save-dataset", action="store_true")
    p.add_argument("--save-traj-n", type=int, default=4)
    p.add_argument("--beta-tol", type=float, default=1.0e-2)
    p.add_argument("--newton-max-iter", type=int, default=6)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--bag-material", default=os.environ.get("UIPC_BAG_MATERIAL", "cloth"), help="cloth (v18 baseline) | plastic_* | abl_*")
    p.add_argument("--expert-cfg", default="", help='JSON overrides, e.g. {"cinch_z":0.20,"up_z":0.20}')
    # Internal single-episode worker flag
    p.add_argument("--single-seed", type=int, default=None)
    p.add_argument("--record-traj", action="store_true")
    args = p.parse_args()

    if args.single_seed is not None:
        _run_single_episode(args)
        return

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.seeds.strip():
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    elif args.only_side != "all":
        seeds = []
        s_cur = args.seed_offset
        while len(seeds) < args.episodes:
            swap = bool(np.random.default_rng(s_cur).integers(0, 2) == 1)
            # swap=False -> bin_y in [-0.15, -0.11] (neg); swap=True -> bin_y in [+0.11, +0.15] (pos)
            if (args.only_side == "neg" and not swap) or (args.only_side == "pos" and swap):
                seeds.append(s_cur)
            s_cur += 1
        print(f"Selected {len(seeds)} seeds for only_side={args.only_side}: {seeds[:6]}..{seeds[-3:]}", flush=True)
    else:
        seeds = [args.seed_offset + i for i in range(args.episodes)]
    save_traj_seeds = set(seeds[: args.save_traj_n])

    t_all0 = time.perf_counter()
    metrics_list = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(_dispatch_one, s, idx, args, (s in save_traj_seeds)): s
            for idx, s in enumerate(seeds)
        }
        for fut in as_completed(futs):
            metrics_list.append(fut.result())
    wall_total = time.perf_counter() - t_all0

    metrics_list.sort(key=lambda m: m["seed"])
    n_ok = sum(1 for m in metrics_list if m.get("success", False))
    n_tot = len(metrics_list)
    total_steps = n_tot * 270
    agg_fps = total_steps / max(1e-6, wall_total)

    valid = [m for m in metrics_list if "min_mouth_ratio" in m]
    summary = {
        "workers": args.workers,
        "episodes": n_tot,
        "success": n_ok,
        "success_rate": n_ok / max(1, n_tot),
        "wall_total_s": wall_total,
        "aggregate_fps": agg_fps,
        "sub_rates": {
            k: sum(1 for m in metrics_list if m.get(k, False)) / max(1, n_tot)
            for k in ("zero_nan", "mouth_cinched", "lifted_over_bin", "bag_in_zone", "trash_contained", "both_open")
        },
        "mean_min_mouth_ratio": float(np.mean([m["min_mouth_ratio"] for m in valid])) if valid else 1.0,
        "mean_max_bag_z_min": float(np.mean([m["max_bag_z_min"] for m in valid])) if valid else 0.0,
        "mean_dist_tgt_m": float(np.mean([m["dist_tgt_m"] for m in valid])) if valid else 1.0,
        "mean_retract_min_m": float(np.mean([m["retract_min_m"] for m in valid])) if valid else 0.0,
        "max_ik_pos_err_mm": float(np.max([m["max_ik_pos_err_mm"] for m in valid])) if valid else 999.0,
        "per_episode": metrics_list,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2), flush=True)

    if args.save_dataset:
        ep_dir = out_dir / "ep_shards"
        ok_obs, ok_act, ok_seeds = [], [], []
        for m in metrics_list:
            if m.get("success", False):
                dp = ep_dir / f"demo_s{m['seed']:04d}.npz"
                if dp.exists():
                    dd = np.load(dp)
                    ok_obs.append(dd["obs"])
                    ok_act.append(dd["actions"])
                    ok_seeds.append(m["seed"])
        if ok_obs:
            ds_path = out_dir / "demos.npz"
            np.savez_compressed(
                ds_path,
                obs=np.stack(ok_obs, axis=0),
                actions=np.stack(ok_act, axis=0),
                seeds=np.array(ok_seeds, dtype=np.int32),
            )
            print(f"Saved {len(ok_obs)} successful demos -> {ds_path} (shape={np.stack(ok_obs,0).shape})", flush=True)


if __name__ == "__main__":
    main()
