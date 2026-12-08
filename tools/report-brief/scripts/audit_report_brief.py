#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit a concise brief HTML report:
1) Verify all local img/video relative src paths exist and are non-empty.
2) Scan visible text for unwanted internal engineering jargon (PR#, Issue#, Seed-, Fixed-200, etc.).
3) Optionally capture headless Edge screenshots per tab for visual inspection.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_JARGON_PATTERN = (
    r"PR #\d+|Issue #\d+|Seed-\d+|Fixed-200|256-env|1024-env|2048-env|Gate [1-4①-④]|"
    r"\bA11\b|\bC13\b|\bF1[234]\b|\bT12\b|\bE-\d+\b|\bO-\d+\b|\bPH-\d+\b|"
    r"SPEC_SOURCES|sop_guard|speed_tiers|voxel_shell|cover_missing|"
    r"SnapLatchPlugin|HelicalScrewPlugin|CohesiveFilmPeelPlugin|WarpFluidBody|plastic_crease|warp_xpbd|"
    r"SerratedFilmTearPlugin|SurfaceShavingModule|KerfGougeWedgeModule|check_bank_health|SpecEnv|"
    r"--home_only|Stage \d+|\bW\d+-[A-Z]\b|\bCAPS\b|\bDART\b|\bV2a[fq]\b|\bv19[tu]\b|bank_v5"
)

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def find_browser() -> str | None:
    for p in EDGE_CANDIDATES:
        if os.path.exists(p):
            return p
    for name in ("msedge", "google-chrome", "chromium"):
        hit = shutil.which(name)
        if hit:
            return hit
    return None


def audit_html(html_path: Path, jargon_regex: str) -> tuple[int, list[str], list[str]]:
    base_dir = html_path.parent
    raw = html_path.read_text(encoding="utf-8", errors="ignore")

    # 1. Media path check (skip data: and http(s):)
    srcs = re.findall(r'\bsrc="([^"]+)"', raw)
    local_srcs = [s for s in srcs if s and not s.startswith(("data:", "http://", "https://"))]
    missing: list[str] = []
    for s in local_srcs:
        target = base_dir / s
        if not target.exists() or target.stat().st_size == 0:
            missing.append(s)

    # 2. Visible text jargon check
    visible = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S | re.I)
    visible = re.sub(r"<[^>]+>", " ", visible)
    jargon_hits = sorted(set(re.findall(jargon_regex, visible))) if jargon_regex else []
    return len(local_srcs), missing, jargon_hits


def capture_shots(
    html_path: Path,
    tabs: list[str],
    shot_dir: Path,
    width: int,
    height: int,
    overview_height: int,
) -> list[Path]:
    browser = find_browser()
    if not browser:
        print("[WARN] 未找到 Edge/Chrome，跳过无头浏览器截屏。", file=sys.stderr)
        return []

    shot_dir.mkdir(parents=True, exist_ok=True)
    file_url = html_path.resolve().as_uri()
    written: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="report_brief_prof_") as prof_dir:
        targets = tabs if tabs else [""]
        for tab in targets:
            name = f"{html_path.stem}_{tab}.png" if tab else f"{html_path.stem}.png"
            dst = shot_dir / name
            h = overview_height if tab == "overview" else height
            url = f"{file_url}#{tab}" if tab else file_url
            cmd = [
                browser,
                "--headless=new",
                f"--user-data-dir={prof_dir}",
                "--disable-gpu",
                f"--window-size={width},{h}",
                "--virtual-time-budget=3500",
                f"--screenshot={dst}",
                url,
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if dst.exists() and dst.stat().st_size > 0:
                written.append(dst)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="校验省流版 HTML 汇报：媒体完整性、内部黑话清零与无头截屏。")
    ap.add_argument("--html", required=True, help="待检查的 HTML 文件路径")
    ap.add_argument("--tabs", default="", help="逗号分隔的 hash 标签页名（如 overview,tasks,pipeline,sampling）；留空则直接截整页")
    ap.add_argument("--shot-dir", default="", help="截屏输出目录；留空则仅做静态校验")
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=1950)
    ap.add_argument("--overview-height", type=int, default=1050)
    ap.add_argument("--jargon-regex", default=DEFAULT_JARGON_PATTERN, help="自定义需拦截的内部黑话正则")
    ap.add_argument("--allow-jargon", action="store_true", help="跳过内部黑话检查")
    args = ap.parse_args()

    html_path = Path(args.html)
    if not html_path.exists():
        print(f"[ERROR] 找不到文件: {html_path}", file=sys.stderr)
        return 2

    total_media, missing, jargon_hits = audit_html(
        html_path, "" if args.allow_jargon else args.jargon_regex
    )
    size_kb = html_path.stat().st_size // 1024
    print(f"HTML: {html_path.name} ({size_kb} KB)")
    print(f"  local_media={total_media}, missing={len(missing)}")
    if missing:
        for m in missing:
            print(f"    [MISSING] {m}")
    print(f"  jargon_hits={len(jargon_hits)} {jargon_hits}")

    if args.shot_dir:
        tabs = [t.strip() for t in args.tabs.split(",") if t.strip()]
        shots = capture_shots(
            html_path, tabs, Path(args.shot_dir), args.width, args.height, args.overview_height
        )
        print(f"  screenshots={len(shots)}:")
        for s in shots:
            print(f"    {s} ({s.stat().st_size // 1024} KB)")

    if missing or jargon_hits:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
