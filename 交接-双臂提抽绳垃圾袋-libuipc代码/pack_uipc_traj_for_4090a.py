#!/usr/bin/env python3
"""Compress a libuipc trajectory .npz to < 700 KB (stride-2 + float16 + lzma) for fast 4090a RTX upload."""
from __future__ import annotations

import argparse
import lzma
import pickle
from pathlib import Path
import numpy as np


def pack_traj(in_npz: Path, out_xz: Path, stride: int = 2):
    d = np.load(in_npz, allow_pickle=True)
    T = len(d["fem_pos"])
    idx = sorted(set(range(0, T, max(1, stride))) | {T - 1})
    fem = d["fem_pos"][idx].astype(np.float32)
    # Quantize fem_pos to 0.1 mm precision (int16 mm*10) -> lossless visually, 4x smaller!
    fem_origin = fem.min(axis=(0, 1)).astype(np.float32)
    fem_q = np.round((fem - fem_origin) * 10000.0).astype(np.uint16)
    payload = {
        "fem_origin": fem_origin,
        "fem_q": fem_q,
        "abd_xform": d["abd_xform"][idx].astype(np.float32),
        "q_L": d["q_L"][idx].astype(np.float32),
        "w_L": d["w_L"][idx].astype(np.float32),
        "q_R": d["q_R"][idx].astype(np.float32),
        "w_R": d["w_R"][idx].astype(np.float32),
        "shell_f": d["shell_f"].astype(np.int32),
        "cord_a_t": d["cord_a_t"].astype(np.int32),
        "cord_b_t": d["cord_b_t"].astype(np.int32),
        "bin_v": d["bin_v"].astype(np.float32),
        "bin_f": d["bin_f"].astype(np.int32),
        "cup_v": d["cup_v"].astype(np.float32),
        "cup_f": d["cup_f"].astype(np.int32),
        "target_xy": d["target_xy"].astype(np.float32),
        "orig_stride": int(stride),
        "orig_T": int(T),
    }
    raw = pickle.dumps(payload, protocol=4)
    comp = lzma.compress(raw, preset=6)
    out_xz.write_bytes(comp)
    print(f"Packed {in_npz.name} ({len(idx)} frames) -> {out_xz.name} ({len(comp)/1024:.1f} KB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stride", type=int, default=2)
    args = p.parse_args()
    pack_traj(args.input, args.output, args.stride)
