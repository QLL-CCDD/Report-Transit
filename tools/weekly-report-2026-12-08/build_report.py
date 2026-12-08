#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build weekly-report-2026-12-08.html from report_data.json (report-brief style).

Unified zero-date teacher brief organized by contribution type:
  - overview : Summary KPIs & 3 contribution entry cards
  - tasks    : ① 任务构建 (deduplicated bimanual + single-arm tasks)
  - modules  : ② 模块整理 (求解器模块 / 通用模块)
  - pipeline : ③ 管线总结与升级 (end-to-end authoring, sampling, audit & training)

Usage (from Report-Transit root):
    python tools/weekly-report-2026-12-08/build_report.py
    python tools/report-brief/scripts/audit_report_brief.py \
        --html weekly-report-2026-12-08.html \
        --tabs overview,tasks,modules,pipeline
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DATA_PATH = HERE / "report_data.json"
OUT_HTML = REPO_ROOT / "weekly-report-2026-12-08.html"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def render_task_card(t: dict, group: str) -> str:
    cls = "bimanual" if group == "bimanual" else "single"
    bcls = "hard" if group == "bimanual" else "single"
    v1 = t.get("v1_src", "")
    v2 = t.get("v2_src", "")
    has_pair = bool(v1 and v2)
    sync_btn = (
        f'<button type="button" class="sync-btn" data-pair="card-{esc(t["id"])}">▶ 同步对比</button>'
        if has_pair
        else ""
    )
    tags = [f'<span class="tbadge {bcls}">{esc(t["badge"])}</span>']
    if t.get("upgraded"):
        tags.append('<span class="tbadge up">升级去重</span>')
    if t.get("merged"):
        tags.append('<span class="tbadge mg">已合入主干</span>')
    tags_html = "".join(tags)
    up_attr = ' data-up="1"' if t.get("upgraded") else ""

    if has_pair:
        vids_html = (
            '<div class="pair-vids">'
            f'<div class="vid-box"><div class="vid-cap"><span class="vtag exp">{esc(t["v1_tag"])}</span></div>'
            f'<video controls muted loop playsinline preload="metadata" src="{esc(v1)}"></video></div>'
            f'<div class="vid-box"><div class="vid-cap"><span class="vtag rl">{esc(t["v2_tag"])}</span></div>'
            f'<video controls muted loop playsinline preload="metadata" src="{esc(v2)}"></video></div>'
            '</div>'
        )
    elif v1:
        vids_html = (
            '<div class="single-vid">'
            f'<div class="vid-box"><div class="vid-cap"><span class="vtag rl">{esc(t["v1_tag"])}</span></div>'
            f'<video controls muted loop playsinline preload="metadata" src="{esc(v1)}"></video></div>'
            '</div>'
        )
    else:
        note = t.get("media_note") or "数据已核验 · 实拍视频待补充挂载"
        vids_html = f'<div class="vid-pending">{esc(note)}</div>'

    return (
        f'<article class="task-card {cls}" id="card-{esc(t["id"])}"{up_attr}>'
        '<div class="task-top"><div>'
        f'<div class="badge-row">{tags_html}</div>'
        f'<h3>{esc(t["title"])}</h3>'
        f'<p class="task-desc">{esc(t["desc"])}</p>'
        '</div><div class="stat-group">'
        f'<div class="stat-pill"><span class="sk">专家</span><b>{esc(t["expert"])}</b></div>'
        f'<div class="stat-pill rl"><span class="sk">RL</span><b>{esc(t["rl"])}</b></div>'
        f'<div class="stat-pill hi"><b>{esc(t["highlight"])}</b></div>'
        f'{sync_btn}</div></div>{vids_html}</article>'
    )


def build_html(data: dict) -> str:
    m = data["meta"]
    bi_tasks = data["bimanual_tasks"]
    sg_tasks = data["single_tasks"]
    total_n = len(bi_tasks) + len(sg_tasks)
    up_n = sum(1 for t in bi_tasks + sg_tasks if t.get("upgraded"))

    kpi_html = "\n".join(
        f'<div class="kpi" style="--c:{k["color"]}">'
        f'<div class="kn">{esc(k["num"])}</div>'
        f'<div class="kl">{esc(k["label"])}</div>'
        f'<div class="kd">{esc(k["desc"])}</div></div>'
        for k in data["kpis"]
    )

    cover_html = "\n".join(
        f'<button type="button" class="cover-card" data-go="{esc(c["target"])}" style="--c:{c["color"]};--cs:{c["soft"]}">'
        f'<div class="cn">{esc(c["cn"])}</div>'
        f'<h2>{esc(c["title"])}</h2>'
        f'<p>{esc(c["desc"])}</p>'
        f'<span class="big">{esc(c["cta"])}</span></button>'
        for c in data["cover_cards"]
    )

    bi_cards_html = "\n".join(render_task_card(t, "bimanual") for t in bi_tasks)
    sg_cards_html = "\n".join(render_task_card(t, "single") for t in sg_tasks)

    pipe_rows_html = "\n".join(
        f'<tr>'
        f'<td><span class="gtag {"g2t" if r["group"] == "体检与训练" else ""}">{esc(r["group"])}</span>'
        f'<b>{esc(r["item"])}</b><span class="sub-muted">{esc(r["sub"])}</span></td>'
        f'<td class="mono">{esc(r["before"])}<span class="sub-muted">{esc(r["before_sub"])}</span></td>'
        f'<td class="mono">{esc(r["after"])}<span class="sub-muted">{esc(r["after_sub"])}</span></td>'
        f'<td><span class="xbadge {esc(r.get("badge_cls", ""))}">{esc(r["badge"])}</span></td>'
        f'<td class="cons">{esc(r["consistency"])}</td>'
        f'</tr>'
        for r in data["pipeline_rows"]
    )

    sp_bars_html = "\n".join(
        f'<div class="card" id="{esc(b["id"])}"><h3>{esc(b["title"])}</h3><p class="q">{esc(b["unit"])}</p></div>'
        for b in data["sampling_bars"]
    )
    ef_bars_html = "\n".join(
        f'<div class="card" id="{esc(b["id"])}"><h3>{esc(b["title"])}</h3><p class="q">{esc(b["unit"])}</p></div>'
        for b in data["efficiency_bars"]
    )
    bars_json = json.dumps(data["sampling_bars"] + data["efficiency_bars"], ensure_ascii=False)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(m["page_title"])}</title>
<style>
:root{{
  --paper:#F7F4EE;--card:#FFFFFF;--ink:#1C1B18;--ink2:#3B3832;--muted:#6F695F;
  --line:#E4DED3;--line2:#CEC6B8;
  --p1:#B0451E;--p1-soft:#F5E5DC;
  --p2:#14706A;--p2-soft:#DDEEEA;
  --p3:#3B4C9E;--p3-soft:#E2E5F4;
  --gold:#A87A22;--gold-soft:#F3EAD6;
  --base:#8A8376;--new:#14706A;
  --serif:"Noto Serif SC","Source Han Serif SC","Songti SC","SimSun",Georgia,serif;
  --sans:"Inter","Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
  --mono:"JetBrains Mono","Cascadia Code",Consolas,ui-monospace,monospace;
}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{margin:0;background:var(--paper);color:var(--ink2);font-family:var(--sans);-webkit-font-smoothing:antialiased}}
h1,h2,h3{{font-family:var(--serif);color:var(--ink);margin:0}}
p{{margin:0}}
header.topbar{{position:sticky;top:0;z-index:40;display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:10px 22px;background:rgba(247,244,238,.96);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}}
.brand{{font:700 18px var(--serif);color:var(--ink);margin-right:10px;white-space:nowrap}}
.nav-tabs{{display:flex;gap:5px;flex-wrap:wrap;align-items:center}}
.nav-tabs button{{font:600 14.5px var(--sans);padding:6px 14px;border:1px solid transparent;border-radius:8px;background:none;color:var(--ink2);cursor:pointer;white-space:nowrap}}
.nav-tabs button:hover{{background:var(--line)}}
.nav-tabs button.on{{background:var(--ink);color:var(--paper)}}
.top-right{{margin-left:auto;display:flex;align-items:center;gap:10px}}
.mode-btn{{font:600 13px var(--sans);padding:5px 13px;border-radius:999px;border:1px solid var(--line2);background:var(--card);color:var(--ink2);cursor:pointer}}
.mode-btn.on{{background:var(--p3);border-color:var(--p3);color:#fff}}
main.wrap{{max-width:1240px;margin:0 auto;padding:34px 28px 76px}}
section.pane{{display:none;scroll-margin-top:76px;animation:fadeIn .16s ease}}
section.pane.on{{display:block}}
body.all-mode section.pane{{display:block;padding-bottom:44px;margin-bottom:44px;border-bottom:2px solid var(--line)}}
body.all-mode section.pane:last-of-type{{border-bottom:none}}
@keyframes fadeIn{{from{{opacity:.4;transform:translateY(4px)}}to{{opacity:1;transform:none}}}}
.rule{{width:56px;height:4px;border-radius:2px;margin-bottom:14px;background:var(--c,var(--p1))}}
.kicker{{font:600 13px var(--mono);letter-spacing:.05em;color:var(--muted)}}
.hero-title{{font-size:38px;line-height:1.24;margin:8px 0 12px}}
.sec-title{{font-size:31px;line-height:1.26;margin:6px 0 12px}}
.lead{{font-size:17.5px;line-height:1.64;color:var(--ink2);max-width:1000px}}
.answer{{margin:16px 0 22px;padding:15px 22px;background:var(--cs,var(--p2-soft));border-left:5px solid var(--c,var(--p2));border-radius:0 12px 12px 0;font-size:16.5px;line-height:1.58;color:var(--ink)}}
.answer b{{color:var(--c,var(--p2))}}
.kpi-row{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:26px 0 26px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-top:4px solid var(--c);border-radius:14px;padding:20px 22px}}
.kpi .kn{{font:700 34px/1.15 var(--mono);color:var(--c)}}
.kpi .kl{{font:700 17px var(--serif);color:var(--ink);margin:8px 0 5px}}
.kpi .kd{{font-size:14.2px;line-height:1.52;color:var(--muted)}}
.cover-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}}
.cover-card{{display:flex;flex-direction:column;text-align:left;font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-left:5px solid var(--c);border-radius:0 14px 14px 0;padding:22px 24px;cursor:pointer;transition:transform .12s,box-shadow .12s}}
.cover-card:hover{{transform:translateY(-2px);box-shadow:0 8px 24px rgba(40,30,10,.08)}}
.cover-card .cn{{font:700 12.5px var(--mono);color:var(--c);letter-spacing:.04em}}
.cover-card h2{{font-size:20.5px;line-height:1.35;margin:8px 0 10px}}
.cover-card p{{font-size:14.5px;line-height:1.6;color:var(--ink2);margin-bottom:16px}}
.cover-card .big{{margin-top:auto;align-self:flex-start;font:600 13.5px var(--mono);color:var(--c);background:var(--cs);padding:5px 12px;border-radius:6px}}
.gh{{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;font:700 22.5px var(--serif);color:var(--ink);margin:28px 0 16px;padding-bottom:9px;border-bottom:2px solid var(--c,var(--p2))}}
.gh span.num{{font:700 12.5px var(--mono);color:var(--paper);background:var(--c,var(--p2));border-radius:6px;padding:3px 10px}}
.gh em{{font:14.2px var(--sans);font-style:normal;color:var(--muted)}}
.filter-bar{{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 18px}}
.fbtn{{font:600 13.8px var(--sans);padding:6px 15px;border-radius:999px;border:1px solid var(--line2);background:var(--card);color:var(--ink2);cursor:pointer}}
.fbtn.on{{background:var(--ink);border-color:var(--ink);color:var(--paper)}}
.task-list{{display:grid;grid-template-columns:1fr;gap:16px}}
.task-card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:17px 21px;border-left:5px solid var(--p2)}}
.task-card.bimanual{{border-left-color:var(--p1)}}
.task-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap;margin-bottom:12px}}
.badge-row{{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px}}
.tbadge{{display:inline-block;font:700 11.8px var(--sans);padding:2.5px 9px;border-radius:999px}}
.tbadge.single{{background:var(--p2-soft);color:var(--p2)}}
.tbadge.hard{{background:var(--p1-soft);color:var(--p1)}}
.tbadge.up{{background:var(--gold-soft);color:#7E5A14}}
.tbadge.mg{{background:var(--p3-soft);color:var(--p3)}}
.task-card h3{{font-size:20px;line-height:1.28;margin-bottom:4px}}
.task-desc{{font-size:14.6px;line-height:1.52;color:var(--ink2);max-width:720px}}
.stat-group{{display:flex;gap:7px;flex-wrap:wrap;align-items:center}}
.stat-pill{{background:#FAF8F4;border:1px solid var(--line);border-radius:8px;padding:5.5px 10px;font-size:13.2px;display:flex;align-items:center;gap:5px;white-space:nowrap}}
.stat-pill .sk{{color:var(--muted);font-size:12px}}
.stat-pill b{{font-family:var(--mono);color:var(--ink)}}
.stat-pill.rl{{background:var(--p2-soft);border-color:#BFE0DA}}
.stat-pill.rl b{{color:var(--p2)}}
.stat-pill.hi{{background:var(--gold-soft);border-color:#E5D3A8}}
.stat-pill.hi b{{font-family:var(--sans);font-size:12.6px;color:#7E5A14}}
.sync-btn{{font:600 12.8px var(--sans);padding:5.5px 11px;border-radius:8px;border:1px solid var(--p2);background:#fff;color:var(--p2);cursor:pointer;white-space:nowrap}}
.sync-btn:hover{{background:var(--p2);color:#fff}}
.pair-vids{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.single-vid{{max-width:580px}}
.vid-box{{background:#FAF8F4;border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.vid-cap{{padding:6px 10px;background:#F4F0E8;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:8px;font-size:12.8px;color:var(--ink2);flex-wrap:wrap}}
.vtag{{font:700 11.2px var(--sans);padding:2px 8px;border-radius:5px;white-space:nowrap}}
.vtag.exp{{background:#E5DFD5;color:var(--ink)}}
.vtag.rl{{background:var(--p2);color:#fff}}
.vid-box video{{width:100%;display:block;background:#121210;aspect-ratio:16/9}}
.vid-pending{{padding:13px 16px;border:1px dashed var(--line2);border-radius:10px;background:#FAF8F4;font-size:13.5px;color:var(--muted)}}
.mod-overview{{background:#F4F5FB;border:1px solid #D3D8EE;border-left:5px solid var(--c,var(--p3));border-radius:0 14px 14px 0;padding:18px 22px;display:flex;flex-direction:column;gap:11px;margin-bottom:16px}}
.mod-overview h3{{font-size:19.5px;line-height:1.34}}
.mod-overview p{{font-size:14.4px;line-height:1.58;color:var(--ink2)}}
.mod-subcap{{font:600 12.6px var(--sans);color:var(--muted);letter-spacing:.03em;margin:14px 0 10px;display:flex;align-items:center;gap:10px}}
.mod-subcap::after{{content:"";flex:1;height:1px;background:var(--line)}}
.mod-grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.mod-card{{background:var(--card);border:1px solid var(--line);border-top:4px solid var(--c,var(--p3));border-radius:14px;padding:20px 22px;display:flex;flex-direction:column;gap:12px}}
.mod-card.full{{grid-column:1 / -1}}
.mod-card.primary{{border-top-width:5px;box-shadow:0 6px 22px rgba(59,76,158,.08)}}
.mod-head{{display:flex;align-items:center;gap:9px;flex-wrap:wrap}}
.prio-tag{{font:700 12px var(--sans);padding:3px 10px;border-radius:999px;background:var(--cs,var(--p3-soft));color:var(--c,var(--p3))}}
.mod-card h3{{font-size:20.5px;line-height:1.34}}
.mod-card p{{font-size:14.6px;line-height:1.6;color:var(--ink2)}}
.mod-metrics{{display:flex;gap:8px;flex-wrap:wrap}}
.mchip{{font:600 12.4px var(--mono);background:var(--cs,var(--p3-soft));color:var(--c,var(--p3));padding:3.5px 10px;border-radius:6px}}
.sub3{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.sub-item{{background:#FAF8F4;border:1px solid var(--line);border-radius:10px;padding:12px 14px}}
.sub-item>b{{display:block;font-size:14px;color:var(--ink);margin-bottom:4px}}
.sub-item span{{font-size:13px;line-height:1.5;color:var(--ink2)}}
.sub-item span b{{display:inline;color:var(--ink);font-weight:700}}
.push-bottom{{margin-top:auto}}
.img-4grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.img-fig{{margin:0;background:#FAF8F4;border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}}
.img-fig img{{width:100%;aspect-ratio:4/3;object-fit:contain;background:#fff;padding:4px;cursor:zoom-in;display:block}}
.img-fig figcaption{{padding:8px 10px;font-size:12.4px;line-height:1.45;color:var(--ink2);border-top:1px solid var(--line)}}
.img-fig figcaption b{{display:block;color:var(--ink);margin-bottom:2px}}
.mini-list{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:auto}}
.split-vid{{display:grid;grid-template-columns:1fr 1.25fr;gap:18px;align-items:center}}
.mini-box{{background:#FAF8F4;border:1px solid var(--line);border-radius:10px;padding:11px 13px}}
.mini-box b{{display:block;font-size:13.5px;color:var(--ink);margin-bottom:3px}}
.mini-box span{{font-size:12.6px;line-height:1.45;color:var(--muted)}}
.table-wrap{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:14px;margin:14px 0 20px}}
table{{border-collapse:collapse;width:100%;font-size:14.2px;line-height:1.48}}
th,td{{padding:11px 13px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}}
th{{font:700 13.2px var(--sans);color:var(--ink);background:#FAF8F4;white-space:nowrap}}
tr:last-child td{{border-bottom:none}}
td.mono{{font-family:var(--mono);font-size:13.2px;white-space:nowrap}}
td.cons{{font-size:13px;color:var(--ink2);white-space:nowrap}}
.gtag{{display:inline-block;font:700 11px var(--sans);padding:1.5px 7px;border-radius:4px;margin-right:6px;background:var(--p3-soft);color:var(--p3);vertical-align:middle}}
.gtag.g2t{{background:var(--gold-soft);color:#7E5A14}}
.xbadge{{display:inline-block;font:700 12.5px var(--mono);white-space:nowrap;background:var(--p2-soft);color:var(--p2);padding:3px 9px;border-radius:6px}}
.xbadge.gold{{background:var(--gold-soft);color:#8A5E12}}
.xbadge.blue{{background:var(--p3-soft);color:var(--p3)}}
.sub-muted{{display:block;font-size:12.2px;color:var(--muted);margin-top:2px;white-space:normal}}
.g2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.g4{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 17px}}
.card h3{{font-size:17.2px;margin-bottom:4px}}
.card .q{{font-size:12.5px;color:var(--muted);margin-bottom:10px}}
.brow{{display:grid;grid-template-columns:68px 1fr;align-items:center;gap:7px;margin:8px 0;font-size:12.2px}}
.brow .lab{{color:var(--muted);text-align:right;white-space:nowrap}}
.btrack{{position:relative;height:25px;border-left:1px solid var(--line2)}}
.bbar{{position:absolute;left:0;top:4px;height:17px;border-radius:0 4px 4px 0}}
.bval{{position:absolute;top:2.5px;line-height:20px;font:600 11.4px var(--mono);color:var(--ink);white-space:nowrap}}
.foot-note{{margin-top:20px;padding-top:12px;border-top:1px solid var(--line);font-size:13.4px;line-height:1.62;color:var(--muted)}}
#lb{{position:fixed;inset:0;z-index:90;background:rgba(20,18,15,.88);display:none;align-items:center;justify-content:center;padding:24px;cursor:zoom-out}}
#lb.on{{display:flex}}
#lb img{{max-width:95vw;max-height:90vh;border-radius:10px;background:#fff;padding:6px}}
@media (max-width:960px){{
  .kpi-row,.cover-grid,.mod-grid,.sub3,.g2,.g4,.pair-vids,.img-4grid,.mini-list,.split-vid{{grid-template-columns:1fr}}
  .hero-title{{font-size:28px}}.sec-title{{font-size:23px}}
  main.wrap{{padding:22px 14px 60px}}
}}
@media print{{
  header.topbar,.filter-bar,.sync-btn{{display:none!important}}
  section.pane{{display:block!important;page-break-after:always}}
  body{{background:#fff}}
}}
</style>
</head>
<body>

<header class="topbar">
  <span class="brand">{esc(m["brand"])}</span>
  <nav class="nav-tabs" aria-label="贡献分类导航">
    <button type="button" data-go="overview" class="on">总览</button>
    <button type="button" data-go="tasks">① 任务构建 ({total_n})</button>
    <button type="button" data-go="modules">② 模块整理</button>
    <button type="button" data-go="pipeline">③ 管线总结与升级</button>
  </nav>
  <div class="top-right">
    <button type="button" class="mode-btn" id="toggleAll">全页展开</button>
  </div>
</header>

<main class="wrap">

<!-- ==================== 0. 总览 ==================== -->
<section class="pane on" id="overview">
  <div class="rule" style="--c:var(--p1)"></div>
  <div class="kicker">{esc(m["kicker"])}</div>
  <h1 class="hero-title">{esc(m["hero_title"])}</h1>
  <p class="lead">{m["lead"]}</p>
  <div class="kpi-row">
{kpi_html}
  </div>
  <div class="cover-grid">
{cover_html}
  </div>
</section>

<!-- ==================== 1. 任务构建 ==================== -->
<section class="pane" id="tasks">
  <div class="rule" style="--c:var(--p2)"></div>
  <div class="kicker">贡献 ① · 任务构建与纯稀疏 RL 通关</div>
  <h2 class="sec-title">累计通关 {total_n} 道任务：{len(bi_tasks)} 道双臂协同 + {len(sg_tasks)} 道单臂任务</h2>
  <div class="answer" style="--c:var(--p2);--cs:var(--p2-soft)">{data["tasks_summary"]}</div>

  <div class="filter-bar" role="group" aria-label="筛选任务">
    <button type="button" class="fbtn on" data-tf="all">全部 ({total_n})</button>
    <button type="button" class="fbtn" data-tf="bimanual">双臂协同 ({len(bi_tasks)})</button>
    <button type="button" class="fbtn" data-tf="single">单臂任务 ({len(sg_tasks)})</button>
    <button type="button" class="fbtn" data-tf="upgraded">重点升级去重 ({up_n})</button>
  </div>

  <div class="task-section" data-tsec="bimanual">
    <div class="gh" style="--c:var(--p1)"><span class="num">双臂协同</span>{len(bi_tasks)} 道双臂高难任务<em>覆盖真实螺纹、密封圈、保护膜撕剥、拉铆、弹性卡扣、抽绳布袋、柔性线缆、卷屑推锉与阻尼铰接（全程 0 撞臂）</em></div>
    <div class="task-list">
{bi_cards_html}
    </div>
  </div>

  <div class="task-section" data-tsec="single">
    <div class="gh" style="--c:var(--p2)"><span class="num">单臂任务</span>{len(sg_tasks)} 道单臂操作与真实物理升级<em>含真实连续水流、3D 弹性海绵、去皱纯摩擦布料及胶囊咖啡机全套 5 题</em></div>
    <div class="task-list">
{sg_cards_html}
    </div>
  </div>

  <p class="foot-note">{esc(data["tasks_footnote"])}</p>
</section>

<!-- ==================== 2. 模块整理 ==================== -->
<section class="pane" id="modules">
  <div class="rule" style="--c:var(--p3)"></div>
  <div class="kicker">贡献 ② · 可复用模块整理（求解器模块 / 通用模块）</div>
  <h2 class="sec-title">沉淀 6 项独立求解器模块 + 5 项通用底座，全仓即插即用</h2>
  <div class="answer" style="--c:var(--p3);--cs:var(--p3-soft)">
    <b>所有能力均与具体任务解耦、逐项独立，老任务零破坏。</b><b>求解器模块（6 项）</b>含连续水流、纯摩擦布料、抽绳布袋、表层削剥、弹性卡扣与弹塑性折痕；<b>通用模块（5 项）</b>含双臂框架、碰撞自动修复、透明玻璃渲染、动作原语与速度分档早停。
  </div>

  <div class="filter-bar" role="group" aria-label="筛选模块类别">
    <button type="button" class="fbtn on" data-mf="all">全部模块 (11)</button>
    <button type="button" class="fbtn" data-mf="solver">求解器模块 (6)</button>
    <button type="button" class="fbtn" data-mf="common">通用模块 (5)</button>
  </div>

  <!-- 子区 A：求解器模块 -->
  <div class="mod-section" data-msec="solver">
    <div class="gh" style="--c:var(--p3)"><span class="num">求解器模块</span>6 项已采纳 GPU 批量物理求解器与插件<em>总览与具体条目分离，每张卡片只对应 1 项独立模块</em></div>

    <!-- 独立总览区（无编号，位于具体条目上方） -->
    <div class="mod-overview" style="--c:var(--p3);--cs:var(--p3-soft)">
      <div class="mod-head">
        <span class="prio-tag">总览 · 改前后对照</span>
        <span class="mchip">6 项已采纳</span>
        <span class="mchip">千级并发 GPU 批处理</span>
        <span class="mchip">0 破坏既有任务</span>
      </div>
      <h3>求解器整体对照：替代刚体球与假粘连近似</h3>
      <p>以下 6 项已采纳求解器均支持千级并发且零改动既有任务，下方按 1–6 逐项独立展开。</p>
      <svg viewBox="0 0 1120 222" width="100%" role="img" aria-label="6 项已采纳物理求解器优化前后整体对照图" style="display:block;margin:2px 0">
        <rect x="0" y="0" width="1120" height="222" rx="12" fill="#FFFFFF" stroke="#DCE0EE"/>
        <text x="26" y="29" font-size="14" font-weight="700" fill="#6F695F">优化前：刚体球、粒子布或简陋脚本近似（易穿模、易被 RL 钻空子）</text>
        <rect x="26" y="40" width="168" height="44" rx="7" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="110" y="59" font-size="12" font-weight="700" fill="#3B3832" text-anchor="middle">16 颗钢珠冒充倒水</text>
        <text x="110" y="75" font-size="10.8" fill="#6F695F" text-anchor="middle">无连续水流 · 难测洒漏</text>
        <rect x="206" y="40" width="168" height="44" rx="7" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="290" y="59" font-size="12" font-weight="700" fill="#3B3832" text-anchor="middle">粒子布穿指 + 硬粘</text>
        <text x="290" y="75" font-size="10.8" fill="#6F695F" text-anchor="middle">起皱翘边 · 违背摩擦</text>
        <rect x="386" y="40" width="168" height="44" rx="7" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="470" y="59" font-size="12" font-weight="700" fill="#3B3832" text-anchor="middle">布袋穿桶 + 剧烈抖动</text>
        <text x="470" y="75" font-size="10.8" fill="#6F695F" text-anchor="middle">杯体穿袋 · 落桌弹跳</text>
        <rect x="566" y="40" width="168" height="44" rx="7" fill="#F5E5DC" stroke="#B0451E"/>
        <text x="650" y="59" font-size="12" font-weight="700" fill="#B0451E" text-anchor="middle">削剥缺切槽自锁</text>
        <text x="650" y="75" font-size="10.8" fill="#B0451E" text-anchor="middle">过陡扎入可错向硬拔</text>
        <rect x="746" y="40" width="168" height="44" rx="7" fill="#F5E5DC" stroke="#B0451E"/>
        <text x="830" y="59" font-size="12" font-weight="700" fill="#B0451E" text-anchor="middle">卡扣无阻尼峰</text>
        <text x="830" y="75" font-size="10.8" fill="#B0451E" text-anchor="middle">缺弹性越峰与锁止感</text>
        <rect x="926" y="40" width="168" height="44" rx="7" fill="#F5E5DC" stroke="#B0451E"/>
        <text x="1010" y="59" font-size="12" font-weight="700" fill="#B0451E" text-anchor="middle">折弯依赖固定底座</text>
        <text x="1010" y="75" font-size="10.8" fill="#B0451E" text-anchor="middle">缺塑性折痕与回弹</text>

        <text x="26" y="123" font-size="14" font-weight="700" fill="#14706A">优化后：6 项独立 GPU 批量物理模块（对应下方 1–6 条）</text>
        <rect x="26" y="134" width="168" height="66" rx="7" fill="#DDEEEA" stroke="#14706A"/>
        <text x="110" y="157" font-size="12.5" font-weight="700" fill="#14706A" text-anchor="middle">1. 连续水流</text>
        <text x="110" y="175" font-size="11" fill="#1C1B18" text-anchor="middle">倒水/咖啡/皂液 3 题</text>
        <text x="110" y="191" font-size="10.8" font-weight="700" fill="#14706A" text-anchor="middle">RL 95.5% ~ 100%</text>
        <rect x="206" y="134" width="168" height="66" rx="7" fill="#DDEEEA" stroke="#14706A"/>
        <text x="290" y="157" font-size="12.5" font-weight="700" fill="#14706A" text-anchor="middle">2. 纯摩擦布料</text>
        <text x="290" y="175" font-size="11" fill="#1C1B18" text-anchor="middle">连续面片 + 自动展平</text>
        <text x="290" y="191" font-size="10.8" font-weight="700" fill="#14706A" text-anchor="middle">快 4–6.5× · 显存 −71%</text>
        <rect x="386" y="134" width="168" height="66" rx="7" fill="#DDEEEA" stroke="#14706A"/>
        <text x="470" y="157" font-size="12.5" font-weight="700" fill="#14706A" text-anchor="middle">3. 抽绳布袋</text>
        <text x="470" y="175" font-size="11" fill="#1C1B18" text-anchor="middle">无锚点抽绳 · 零穿桶</text>
        <text x="470" y="191" font-size="10.8" font-weight="700" fill="#14706A" text-anchor="middle">落桌抖动 −97.9%</text>
        <rect x="566" y="134" width="168" height="66" rx="7" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="650" y="157" font-size="12.5" font-weight="700" fill="#3B4C9E" text-anchor="middle">4. 表层削剥</text>
        <text x="650" y="175" font-size="11" fill="#1C1B18" text-anchor="middle">切槽自锁 + 顺槽退刀</text>
        <text x="650" y="191" font-size="10.8" font-weight="700" fill="#3B4C9E" text-anchor="middle">错向硬拉 100% 卡死</text>
        <rect x="746" y="134" width="168" height="66" rx="7" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="830" y="157" font-size="12.5" font-weight="700" fill="#3B4C9E" text-anchor="middle">5. 弹性卡扣</text>
        <text x="830" y="175" font-size="11" fill="#1C1B18" text-anchor="middle">8.5 N 扣入阻尼峰</text>
        <text x="830" y="191" font-size="10.8" font-weight="700" fill="#3B4C9E" text-anchor="middle">0.07 ms · 开关 100%</text>
        <rect x="926" y="134" width="168" height="66" rx="7" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="1010" y="157" font-size="12.5" font-weight="700" fill="#3B4C9E" text-anchor="middle">6. 弹塑性折痕</text>
        <text x="1010" y="175" font-size="11" fill="#1C1B18" text-anchor="middle">桌面纸板起折与回弹</text>
        <text x="1010" y="191" font-size="10.8" font-weight="700" fill="#3B4C9E" text-anchor="middle">9,706 步/秒 · 单手 0%</text>
      </svg>
    </div>

    <div class="mod-subcap">具体求解器模块（1–6，逐项独立）</div>
    <div class="mod-grid">
      <div class="mod-card full primary" id="phys-fluid-pair" style="--c:var(--p2);--cs:var(--p2-soft)">
        <div class="mod-head">
          <span class="prio-tag">求解器 ① · 液体</span>
          <span class="mchip">3 题 RL 95.5% ~ 100%</span>
          <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-fluid-pair">▶ 同步对比</button>
        </div>
        <h3>1. GPU 批量连续水流求解器</h3>
        <div class="sub3">
          <div class="sub-item"><b>双杯连续倒水（RL 99.0%）</b><span>数百粒子连续流体替代旧版 16 颗刚体球，支持精确统计交付水量（≥80%）与防洒比例（≥90%）。</span></div>
          <div class="sub-item"><b>带液咖啡取杯（RL 95.5% / 新机型 100%）</b><span>全程双向耦合盛液重心与晃动，约束杯身倾角 ≤15°、洒漏 ≤10%，新机型零样本通过。</span></div>
          <div class="sub-item"><b>线性按压皂液泵（RL 100.0%）</b><span>按按压行程线性挤出连续流体，随机起点 200/200 通过；正同步推进细粒度真水动力学与透射水渲染升级。</span></div>
        </div>
        <div class="pair-vids">
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">双杯连续倒水 · RL 99.0%</span><span>连续水流倾倒与静置防洒交付</span></div>
            <video controls muted loop playsinline preload="metadata" src="f13-warp-pbf-media/task2_pour_rl_pbd.mp4"></video>
          </div>
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">咖啡机带液取杯 · RL 95.5%</span><span>全程限倾 ≤15° 防洒抽出与平稳放置</span></div>
            <video controls muted loop playsinline preload="metadata" src="f13-warp-pbf-media/task1_coffee_rl_pbd.mp4"></video>
          </div>
        </div>
      </div>

      <div class="mod-card" id="phys-shirt-pair" style="--c:var(--gold);--cs:var(--gold-soft)">
        <div class="mod-head">
          <span class="prio-tag">求解器 ② · 布料</span>
          <span class="mchip">快 4–6.5× · 显存 −71%</span>
          <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-shirt-pair">▶ 同步对比</button>
        </div>
        <h3>2. 纯摩擦连续布料与自动展平</h3>
        <p>连续三角面片纯摩擦布料替换旧粒子布，取消假粘连抓握（指尖穿布 5.17 → 0、满训 27.7 → 4.4 小时），并支持自动展平去皱（起伏 15.5 → 4.1 mm）。</p>
        <div class="pair-vids push-bottom">
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag exp">去皱前</span><span>初始起皱翘边</span></div>
            <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/shirt_wrinkle_before.mp4"></video>
          </div>
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">去皱后</span><span>平铺服帖 · 3.4 秒折平</span></div>
            <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/shirt_flat_rl.mp4"></video>
          </div>
        </div>
      </div>

      <div class="mod-card" id="phys-bag-pair" style="--c:var(--p2);--cs:var(--p2-soft)">
        <div class="mod-head">
          <span class="prio-tag">求解器 ③ · 刚柔布袋</span>
          <span class="mchip">落桌抖动 −97.9%</span>
          <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-bag-pair">▶ 同步对比</button>
        </div>
        <h3>3. 抽绳布袋与刚柔耦合防穿桶</h3>
        <p>补齐无固定锚点的双臂抽绳、精确封口防露杯与历史侧性防薄壁穿桶，三款垃圾桶穿桶帧数归零；搬运抖动降 <b>84.2%</b>，落桌交接抖动 <b>11.38 → 0.24 mm</b>。</p>
        <div class="pair-vids push-bottom">
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag exp">优化前</span><span>纸杯穿袋 · 穿桶剧抖</span></div>
            <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/trash_bag_before.mp4"></video>
          </div>
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">优化后</span><span>零穿杯零穿桶 · 稳放</span></div>
            <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/trash_bag_after.mp4"></video>
          </div>
        </div>
      </div>

      <div class="mod-card full" id="phys-kerf-pair" style="--c:var(--p1);--cs:var(--p1-soft)">
        <div class="mod-head">
          <span class="prio-tag">求解器 ④ · 削剥与切槽自锁</span>
          <span class="mchip">错向硬拉 100% 自锁</span>
          <span class="mchip">8,856 步/秒</span>
          <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-kerf-pair">▶ 同步对比</button>
        </div>
        <h3>4. 表层削剥与切槽卡刀自锁插件</h3>
        <p>当刀具以过陡角度扎入工件后，沿错误方向硬拉（25–40 N）会 100% 触发几何自锁；唯有顺切槽轴向卸力退刀（100% 脱困）并调平至 22°，才能连续削剥卷屑。</p>
        <div class="pair-vids">
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag exp">反例 · 过陡扎入后错向硬拔</span><span>直向上/侧向 28 N 硬拉 100% 几何自锁</span></div>
            <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/kerf_wrong_lock.mp4"></video>
          </div>
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">正解 · 顺槽拔出并调平削剥</span><span>沿切槽退刀 100% 脱困，调平 22° 连续卷屑</span></div>
            <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/kerf_right_shave.mp4"></video>
          </div>
        </div>
      </div>

      <div class="mod-card" id="phys-latch-pair" style="--c:var(--p3);--cs:var(--p3-soft)">
        <div class="mod-head">
          <span class="prio-tag">求解器 ⑤ · 弹性卡扣</span>
          <span class="mchip">0.07 ms/步 · 8.5 N 阻尼峰</span>
          <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-latch-pair">▶ 同步对比</button>
        </div>
        <h3>5. 弹性卡扣插件</h3>
        <p>离线高精度标定卡扣越峰曲线后，在千级并发中以每步 <b>0.07 ms</b> 实时还原 <b>8.5 N</b> 弹性扣入阻尼峰与咔嗒锁止，支撑开、关饭盒双臂 RL 均达 <b>100%</b>。</p>
        <div class="pair-vids push-bottom">
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">开扣 · RL 100%</span><span>4.0 秒</span></div>
            <video controls muted loop playsinline preload="metadata" src="bimanual-lunchbox-616-715/715_rl_e0_success.mp4"></video>
          </div>
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">扣紧 · RL 100%</span><span>5.6 秒</span></div>
            <video controls muted loop playsinline preload="metadata" src="bimanual-lunchbox-616-715/616_rl_e0_success.mp4"></video>
          </div>
        </div>
      </div>

      <div class="mod-card" style="--c:var(--p3);--cs:var(--p3-soft)">
        <div class="mod-head">
          <span class="prio-tag">求解器 ⑥ · 弹塑性折痕</span>
          <span class="mchip">9,706 步/秒 · 零漂移</span>
        </div>
        <h3>6. 弹塑性折痕插件</h3>
        <p>面向无底座平铺桌面的 8 mm 瓦楞纸板等薄板件，建模真实屈服起折、塑性保持与回弹力矩，千级并发近零额外开销。</p>
        <div class="mini-list">
          <div class="mini-box"><b>状态恢复零漂移</b><span>分离恢复角度误差 0.000 rad，三轴步长减半收敛全通过。</span></div>
          <div class="mini-box"><b>严格双臂防作弊</b><span>单手未按压翘起 0% 通过，双手按压协同 100% 折弯。</span></div>
          <div class="mini-box"><b>千级并发高吞吐</b><span>实测 9,706 步/秒，几乎不增加物理步长耗时。</span></div>
          <div class="mini-box"><b>桌面纸板验证</b><span>宽域专家 99.1%（328/331），万条干净起点库已入队。</span></div>
        </div>
      </div>
    </div>
  </div>

  <!-- 子区 B：通用模块 -->
  <div class="mod-section" data-msec="common">
    <div class="gh" style="--c:var(--p2)"><span class="num">通用模块</span>5 项全仓复用框架、质检与渲染底座<em>不绑定单一物理或任务，逐项独立成卡、老任务零侵入</em></div>
    <div class="mod-subcap">具体通用模块（1–5，逐项独立）</div>
    <div class="mod-grid">
      <div class="mod-card full primary" style="--c:var(--p2);--cs:var(--p2-soft)">
        <div class="mod-head">
          <span class="prio-tag">通用 ① · 框架底座</span>
          <span class="mchip">单臂零侵入</span>
          <span class="mchip">18 道双臂任务 0 撞臂</span>
        </div>
        <h3>1. 双臂独立仿真与纯稀疏 RL 框架底座</h3>
        <div class="sub3">
          <div class="sub-item"><b>双臂独立控制与防撞红线</b><span>与单臂完全解耦的双臂控制与训练框架，内置双臂互撞硬保护红线与双向单臂冻结校验，支撑全部 18 道双臂任务 0 撞臂通关。</span></div>
          <div class="sub-item"><b>异构多资产跨款式对号入座</b><span>修复多款式评测与建库校验时的跨实例错槽问题，消除 50.5% 假失败，将真实成功率从假 <b>45.0%</b> 还原至 <b>94.0%</b>。</span></div>
          <div class="sub-item"><b>柔体状态恢复顺序 &amp; 防溢出</b><span>修正环境回溯时先刷刚体再写柔体状态的顺序（漂移 <b>51.9 → 7.09 mm</b>），并加入按幂次自动扩容碰撞缓存，大并发零溢出。</span></div>
        </div>
      </div>

      <div class="mod-card full" style="--c:var(--p1);--cs:var(--p1-soft)">
        <div class="mod-head">
          <span class="prio-tag">通用 ② · 资产碰撞质检</span>
          <span class="mchip">人工 2 小时 → 0.2–1.5 秒</span>
          <span class="mchip">6 类异构资产 6/6 全过</span>
        </div>
        <h3>2. 资产缺碰撞体双向检测、铰接穿模监测与 1 秒自动修复</h3>
        <p>补齐以前“只查碰撞体太胖、漏查模型缺碰撞体”的盲区与铰接物体运行时穿模监测；内置自动碰撞体生成算法，一键产出闭合贴合碰撞壳（点击图片可放大）。</p>
        <div class="img-4grid">
          <figure class="img-fig"><img src="weekly-2026-12-08-media/col559_img_0.png" alt="原版碰撞体截面"><figcaption><b>① 原版（漏检穿模）</b>杯位后壁缺 18.7 mm 碰撞体，杯子直接穿进机身。</figcaption></figure>
          <figure class="img-fig"><img src="weekly-2026-12-08-media/col559_img_1.png" alt="人工修补截面"><figcaption><b>② 人工修补（~2 小时）</b>补了后壁但前鼻仍缺 17.8 mm，费时且易遗漏。</figcaption></figure>
          <figure class="img-fig"><img src="weekly-2026-12-08-media/col559_img_2.png" alt="自动凸包补丁截面"><figcaption><b>③ 自动补丁（0.76 秒）</b>针对动态抓取件自动补齐缺失区域。</figcaption></figure>
          <figure class="img-fig"><img src="weekly-2026-12-08-media/col559_img_3.png" alt="自动贴合外壳截面"><figcaption><b>④ 自动贴合壳（1.46 秒）</b>缺失降为 0.00 mm，6 类真实资产一次全过。</figcaption></figure>
        </div>
      </div>

      <div class="mod-card full" style="--c:var(--gold);--cs:var(--gold-soft)">
        <div class="mod-head">
          <span class="prio-tag">通用 ③ · 视觉渲染底座</span>
          <span class="mchip">零模型改动</span>
          <span class="mchip">+3.9 ms/帧</span>
        </div>
        <div class="split-vid">
          <div>
            <h3>3. 透明玻璃与高反材质光追渲染模块</h3>
            <p style="margin-top:8px">修复无头仿真相机默认关闭光追透射与反射导致透明玻璃杯、法压壶“隐身”及金属发黑的问题，不改任何 3D 资产即可全局生效，额外渲染开销仅 <b>+3.9 毫秒/帧</b>，物理动力学零变动。</p>
          </div>
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">修复前后</span><span>上排玻璃杯隐身 → 下排玻璃杯清晰可见</span></div>
            <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/glass_render_before_after.mp4"></video>
          </div>
        </div>
      </div>

      <div class="mod-card" style="--c:var(--p3);--cs:var(--p3-soft)">
        <div class="mod-head">
          <span class="prio-tag">通用 ④ · 建题原语与守卫</span>
          <span class="mchip">代码 −66% ~ −71%</span>
        </div>
        <h3>4. 模块化专家动作原语库与自动守卫</h3>
        <p>把每道新题重复手写的几何计算、容器避障、抓取接近与关节余量逆解抽成可复用积木，并在起仿真前自动检查规则。</p>
        <div class="mini-list">
          <div class="mini-box"><b>模块化动作原语</b><span>单题脚本由 200–450 行压至 60–80 行，老任务零破坏。</span></div>
          <div class="mini-box"><b>毫秒级自动守卫</b><span>开跑前直接拦截违规写法，全库 83 题零误报。</span></div>
        </div>
      </div>

      <div class="mod-card" style="--c:var(--p2);--cs:var(--p2-soft)">
        <div class="mod-head">
          <span class="prio-tag">通用 ⑤ · 训练调度组件</span>
          <span class="mchip">空手 3× · 接触 1×</span>
        </div>
        <h3>5. 动作速度分档与训练原地自动早停</h3>
        <p>按接触阶段自动切换动作步幅，并在训练过程中自动执行确定性评测，达标即早停收尾，减少无效算力消耗与人工盯卡。</p>
        <div class="mini-list">
          <div class="mini-box"><b>动作速度分档</b><span>远处空手移动 3× 提速、贴近接触切 1× 精细，稳而不碰飞。</span></div>
          <div class="mini-box"><b>原地考试自动早停</b><span>达标即自动结束并转验收，节省训练耗时。</span></div>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 3. 管线总结与升级 ==================== -->
<section class="pane" id="pipeline">
  <div class="rule" style="--c:var(--gold)"></div>
  <div class="kicker">贡献 ③ · 端到端管线总结与全链路升级</div>
  <h2 class="sec-title">建题 → 采样 → 体检 → 稳训全链路提速，新题落地快 3–4 倍</h2>
  <div class="answer" style="--c:var(--p2);--cs:var(--p2-soft)">
    <b>不止提单步帧率，更把 70%–85% 的无效等待与返工直接砍掉。</b>从前端自动化专家脚本建题（代码 −70%）、中端起点数据采样（重放综合 ~12.2×、评测采样 22.6×、数据 100% 逐位一致），到后端 2 秒免显卡审库、2048 路冷启动提速 ~25× 与防冻僵稳训，形成标准化的高可靠闭环。
  </div>

  <!-- 独立总览区（无编号，位于具体对照表与原理图上方） -->
  <div class="mod-overview" style="--c:var(--p3);--cs:var(--p3-soft)">
    <div class="mod-head"><span class="prio-tag">总览 · 端到端闭环</span><span class="mchip">新题落地 27.4–32.4 h → 7.7–9.0 h</span></div>
    <h3>端到端 5 步标准交付管线：每一步加装提速与防返工护栏</h3>
    <p class="q">前后端优化完全互补叠加 · 单道高难双臂新题落地周期由 27.4–32.4 小时压至 7.7–9.0 小时</p>
    <svg viewBox="0 0 1120 124" width="100%" role="img" aria-label="端到端 5 步标准交付管线图" style="display:block">
      <rect x="0" y="0" width="1120" height="124" rx="12" fill="#FAF8F4" stroke="#E4DED3"/>
      <rect x="18" y="20" width="194" height="84" rx="10" fill="#E2E5F4" stroke="#3B4C9E"/>
      <text x="115" y="45" font-size="13.5" font-weight="700" fill="#3B4C9E" text-anchor="middle">① 模块化建题</text>
      <text x="115" y="67" font-size="11.8" fill="#1C1B18" text-anchor="middle">动作原语 + 充分随机化</text>
      <text x="115" y="88" font-size="11.5" font-weight="700" fill="#14706A" text-anchor="middle">代码 −70% · 守卫零误报</text>
      <text x="225" y="67" font-size="18" font-weight="700" fill="#8A8376" text-anchor="middle">→</text>

      <rect x="238" y="20" width="194" height="84" rx="10" fill="#F5E5DC" stroke="#B0451E"/>
      <text x="335" y="45" font-size="13.5" font-weight="700" fill="#B0451E" text-anchor="middle">② 资产准入修复</text>
      <text x="335" y="67" font-size="11.8" fill="#1C1B18" text-anchor="middle">双向碰撞检测 + 光追玻璃</text>
      <text x="335" y="88" font-size="11.5" font-weight="700" fill="#B0451E" text-anchor="middle">2 小时 → 1 秒自动修补</text>
      <text x="445" y="67" font-size="18" font-weight="700" fill="#8A8376" text-anchor="middle">→</text>

      <rect x="458" y="20" width="194" height="84" rx="10" fill="#F3EAD6" stroke="#A87A22"/>
      <text x="555" y="45" font-size="13.5" font-weight="700" fill="#8A5E12" text-anchor="middle">③ 高速采样建库</text>
      <text x="555" y="67" font-size="11.8" fill="#1C1B18" text-anchor="middle">去空转 + 多路并发 + 减浪费</text>
      <text x="555" y="88" font-size="11.5" font-weight="700" fill="#8A5E12" text-anchor="middle">最高 ×22.6 · 省盘 260×</text>
      <text x="665" y="67" font-size="18" font-weight="700" fill="#8A8376" text-anchor="middle">→</text>

      <rect x="678" y="20" width="194" height="84" rx="10" fill="#E2E5F4" stroke="#3B4C9E"/>
      <text x="775" y="45" font-size="13.5" font-weight="700" fill="#3B4C9E" text-anchor="middle">④ 开训前审库</text>
      <text x="775" y="67" font-size="11.8" fill="#1C1B18" text-anchor="middle">纯 CPU 7 项连续性扫描</text>
      <text x="775" y="88" font-size="11.5" font-weight="700" fill="#14706A" text-anchor="middle">2 秒拦坏库 · 0 误报</text>
      <text x="885" y="67" font-size="18" font-weight="700" fill="#8A8376" text-anchor="middle">→</text>

      <rect x="898" y="20" width="204" height="84" rx="10" fill="#DDEEEA" stroke="#14706A"/>
      <text x="1000" y="45" font-size="13.5" font-weight="700" fill="#14706A" text-anchor="middle">⑤ 高并发稳训验收</text>
      <text x="1000" y="67" font-size="11.8" fill="#1C1B18" text-anchor="middle">冷启动 ×25 · 破僵 ×5.6</text>
      <text x="1000" y="88" font-size="11.5" font-weight="700" fill="#14706A" text-anchor="middle">自动双臂冻结防作弊</text>
    </svg>
  </div>

  <!-- 汇总对比表 -->
  <div class="gh" style="--c:var(--gold)"><span class="num">前后对比</span>全链路各环节优化前后对比总表<em>同机配对实测 · 不降物理精度 · 不缩随机化覆盖范围</em></div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>优化环节</th>
          <th>优化前</th>
          <th>优化后</th>
          <th>提速 / 改进幅度</th>
          <th>一致性 / 保障</th>
        </tr>
      </thead>
      <tbody>
{pipe_rows_html}
      </tbody>
    </table>
  </div>

  <!-- 原理对照 SVG 第一行：建题与数据采样 -->
  <div class="gh" style="--c:var(--p3)"><span class="num">采样与建库</span>为什么起点数据采样能快 2.4× ~ 22.6×？<em>先挤干单进程槽位空转，再砍掉四处“算完就扔”无效计算</em></div>
  <div class="g2">
    <div class="card">
      <h3>优化一：告别“64 槽里 60 槽陪跑” + GPU 多路并发</h3>
      <p class="q">先攒批吃满单进程，再单卡 3 路并行分片合并</p>
      <svg viewBox="0 0 560 214" width="100%" role="img" aria-label="攒批满载与多路并发示意图" style="display:block">
        <rect x="0" y="0" width="560" height="214" rx="10" fill="#FAF8F4"/>
        <text x="16" y="28" font-size="13.2" font-weight="700" fill="#6F695F">优化前：每批 64 槽中仅 ~4 槽有效，其余空转陪跑</text>
        <rect x="16" y="40" width="34" height="24" rx="4" fill="#B0451E"/>
        <rect x="54" y="40" width="490" height="24" rx="4" fill="#E6E0D6" stroke="#CEC6B8" stroke-dasharray="4 3"/>
        <text x="33" y="56" font-size="11.5" font-weight="700" fill="#fff" text-anchor="middle">4</text>
        <text x="299" y="56" font-size="12.2" fill="#6F695F" text-anchor="middle">60 个槽位空转陪跑 + 大量无关帧重复恢复</text>

        <text x="16" y="95" font-size="13.2" font-weight="700" fill="#14706A">优化后（第一步）：跳过无关帧 + 攒满 61/64 槽单趟算完（×5.97）</text>
        <rect x="16" y="107" width="504" height="24" rx="4" fill="#14706A"/>
        <rect x="524" y="107" width="20" height="24" rx="4" fill="#E6E0D6"/>
        <text x="268" y="123" font-size="12.2" font-weight="700" fill="#fff" text-anchor="middle">95.3% 满载 · 计算批次压缩至原来的 1/10</text>

        <text x="16" y="162" font-size="13.2" font-weight="700" fill="#3B4C9E">优化后（第二步）：单卡 3 路 GPU 并发分片 + CPU 秒合并（再 ×2.05）</text>
        <rect x="16" y="174" width="122" height="28" rx="6" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="77" y="192" font-size="12" font-weight="700" fill="#3B4C9E" text-anchor="middle">并行分片 1</text>
        <rect x="148" y="174" width="122" height="28" rx="6" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="209" y="192" font-size="12" font-weight="700" fill="#3B4C9E" text-anchor="middle">并行分片 2</text>
        <rect x="280" y="174" width="122" height="28" rx="6" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="341" y="192" font-size="12" font-weight="700" fill="#3B4C9E" text-anchor="middle">并行分片 3</text>
        <text x="416" y="193" font-size="15" font-weight="700" fill="#3B4C9E" text-anchor="middle">→</text>
        <rect x="432" y="174" width="112" height="28" rx="6" fill="#DDEEEA" stroke="#14706A"/>
        <text x="488" y="192" font-size="12" font-weight="700" fill="#14706A" text-anchor="middle">CPU 秒合并</text>
      </svg>
    </div>

    <div class="card">
      <h3>优化二：砍掉两万样本生成中的四处“算完就扔”</h3>
      <p class="q">灰色=有用计算，红虚线=算完丢弃的浪费，青绿=精准收口</p>
      <svg viewBox="0 0 560 214" width="100%" role="img" aria-label="两万样本减浪费对比图" style="display:block">
        <rect x="0" y="0" width="560" height="214" rx="10" fill="#FAF8F4"/>
        <text x="14" y="34" font-size="12.2" font-weight="700" fill="#1C1B18">① 评测起点</text>
        <rect x="104" y="19" width="22" height="16" rx="3" fill="#8A8376"/>
        <rect x="128" y="19" width="416" height="16" rx="3" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="3 2"/>
        <text x="336" y="31" font-size="10.8" fill="#B0451E" text-anchor="middle">空跑 86 分钟完整轨迹后全部扔掉（评测只用起点）</text>
        <rect x="104" y="39" width="22" height="16" rx="3" fill="#14706A"/>
        <text x="134" y="51" font-size="11.2" font-weight="700" fill="#14706A">落定即存（快 22.6× · 省盘 260×）</text>

        <text x="14" y="86" font-size="12.2" font-weight="700" fill="#1C1B18">② 派生重放</text>
        <rect x="104" y="71" width="210" height="16" rx="3" fill="#8A8376"/>
        <rect x="316" y="71" width="228" height="16" rx="3" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="3 2"/>
        <text x="430" y="83" font-size="10.8" fill="#B0451E" text-anchor="middle">多算 23%–50% 再裁尾</text>
        <rect x="104" y="91" width="210" height="16" rx="3" fill="#14706A"/>
        <text x="322" y="103" font-size="11.2" font-weight="700" fill="#14706A">动态停在 2 万边界（100% 一致）</text>

        <text x="14" y="138" font-size="12.2" font-weight="700" fill="#1C1B18">③ 候选落盘</text>
        <rect x="104" y="123" width="156" height="16" rx="3" fill="#8A8376"/>
        <rect x="262" y="123" width="282" height="16" rx="3" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="3 2"/>
        <text x="403" y="135" font-size="10.8" fill="#B0451E" text-anchor="middle">写入 4–6 万行，下游直接扔掉后半段</text>
        <rect x="104" y="143" width="156" height="16" rx="3" fill="#14706A"/>
        <text x="268" y="155" font-size="11.2" font-weight="700" fill="#14706A">只存 2 万有效前缀（省盘 50%–66%）</text>

        <text x="14" y="190" font-size="12.2" font-weight="700" fill="#1C1B18">④ 采源停机</text>
        <rect x="104" y="175" width="250" height="16" rx="3" fill="#8A8376"/>
        <rect x="356" y="175" width="188" height="16" rx="3" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="3 2"/>
        <text x="450" y="187" font-size="10.8" fill="#B0451E" text-anchor="middle">覆盖满了仍空转</text>
        <rect x="104" y="195" width="250" height="16" rx="3" fill="#14706A"/>
        <text x="362" y="207" font-size="11.2" font-weight="700" fill="#14706A">稳定早停（少跑 14%–29%）</text>
      </svg>
    </div>
  </div>

  <div class="g4" style="margin-top:14px">
{sp_bars_html}
  </div>

  <!-- 原理对照 SVG 第二行：体检与高并发训练 -->
  <div class="gh" style="--c:var(--p2)"><span class="num">体检与稳训</span>为什么双臂新题能少踩 7 成返工坑、落地快 3–4×？<em>把坏库拦在开训前 2 秒，同时消除多资产冷启动与主循环同步气泡</em></div>
  <div class="g2">
    <div class="card">
      <h3>优化三：把坏库拦在开训前 2 秒（免显卡体检）</h3>
      <p class="q">纯 CPU 扫描 7 类连续性隐患 + 单手冻结防作弊自动验算</p>
      <svg viewBox="0 0 560 206" width="100%" role="img" aria-label="2秒起点库体检原理对比图" style="display:block">
        <rect x="0" y="0" width="560" height="206" rx="10" fill="#FAF8F4"/>
        <text x="16" y="28" font-size="13" font-weight="700" fill="#6F695F">优化前：盲目开训 → 卡死 15 小时后才发现轨迹断层或错槽</text>
        <rect x="16" y="40" width="108" height="32" rx="6" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="70" y="60" font-size="12" fill="#3B3832" text-anchor="middle">建完起点库</text>
        <text x="137" y="60" font-size="14" fill="#8A8376" text-anchor="middle">→</text>
        <rect x="150" y="40" width="236" height="32" rx="6" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="4 3"/>
        <text x="268" y="60" font-size="11.8" font-weight="700" fill="#B0451E" text-anchor="middle">显卡空跑 10–18 小时卡 0% 平台</text>
        <text x="398" y="60" font-size="14" fill="#B0451E" text-anchor="middle">→</text>
        <rect x="410" y="40" width="134" height="32" rx="6" fill="#F5E5DC" stroke="#B0451E"/>
        <text x="477" y="60" font-size="11.8" fill="#B0451E" text-anchor="middle">人工逐帧回查返工</text>

        <text x="16" y="108" font-size="13" font-weight="700" fill="#14706A">优化后：2 秒免显卡自动体检（7 项物理连续性扫描，14 库 0 误报）</text>
        <rect x="16" y="122" width="110" height="58" rx="6" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="71" y="147" font-size="12" font-weight="700" fill="#3B4C9E" text-anchor="middle">2 秒 CPU 体检</text>
        <text x="71" y="165" font-size="10.8" fill="#3B3832" text-anchor="middle">静帧/空洞/姿态崖</text>
        <text x="138" y="155" font-size="14" fill="#14706A" text-anchor="middle">→</text>
        <rect x="150" y="122" width="184" height="58" rx="6" fill="#DDEEEA" stroke="#14706A"/>
        <text x="242" y="147" font-size="12" font-weight="700" fill="#14706A" text-anchor="middle">分段探索 + 防冻僵</text>
        <text x="242" y="165" font-size="10.8" fill="#3B3832" text-anchor="middle">闭爪切白噪 · 破僵 ×5.6</text>
        <text x="346" y="155" font-size="14" fill="#14706A" text-anchor="middle">→</text>
        <rect x="358" y="122" width="186" height="58" rx="6" fill="#DDEEEA" stroke="#14706A"/>
        <text x="451" y="147" font-size="12" font-weight="700" fill="#14706A" text-anchor="middle">自动双臂冻结验收</text>
        <text x="451" y="165" font-size="10.8" fill="#3B3832" text-anchor="middle">7.7–9.0 h 稳定过线</text>
      </svg>
    </div>

    <div class="card">
      <h3>优化四：砍掉大并发冷启动与同步气泡</h3>
      <p class="q">批处理挂传感器 + 稀疏留帧 + 零同步主循环 + 自动防溢出</p>
      <svg viewBox="0 0 560 206" width="100%" role="img" aria-label="多资产冷启动与主循环提速原理图" style="display:block">
        <rect x="0" y="0" width="560" height="206" rx="10" fill="#FAF8F4"/>
        <text x="16" y="28" font-size="13" font-weight="700" fill="#6F695F">优化前：逐环境串行挂传感器（35 分钟）+ 每步 GPU/CPU 同步等待</text>
        <rect x="16" y="42" width="380" height="24" rx="4" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="4 3"/>
        <text x="206" y="58" font-size="11.5" font-weight="700" fill="#B0451E" text-anchor="middle">2048 路冷启动耗时 35+ 分钟（多次触发碰撞溢出）</text>
        <rect x="402" y="42" width="142" height="24" rx="4" fill="#8A8376"/>
        <text x="473" y="58" font-size="11.2" fill="#fff" text-anchor="middle">同步气泡拖慢步频</text>

        <text x="16" y="106" font-size="13" font-weight="700" fill="#14706A">优化后：批处理挂传感器 + 零同步热路径 + 自动按幂次扩碰撞缓存</text>
        <rect x="16" y="120" width="36" height="26" rx="4" fill="#14706A"/>
        <text x="60" y="137" font-size="12" font-weight="700" fill="#14706A">84.3 秒完成冷启动（快 ~25×）</text>

        <rect x="16" y="158" width="256" height="30" rx="6" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="144" y="177" font-size="11.8" font-weight="700" fill="#3B4C9E" text-anchor="middle">双臂单路建库快 1.41×（省 482 MB）</text>
        <rect x="284" y="158" width="260" height="30" rx="6" fill="#DDEEEA" stroke="#14706A"/>
        <text x="414" y="177" font-size="11.8" font-weight="700" fill="#14706A" text-anchor="middle">2048 路训练 +17.9% · 零碰撞溢出</text>
      </svg>
    </div>
  </div>

  <div class="g4" style="margin-top:14px">
{ef_bars_html}
  </div>

  <p class="foot-note">{esc(data["pipeline_footnote"])}</p>
</section>

</main>

<div id="lb" role="dialog" aria-label="图片放大预览"><img src="" alt=""></div>

<script>
(() => {{
"use strict";
const panes = [...document.querySelectorAll("section.pane")];
const navBtns = [...document.querySelectorAll(".nav-tabs button")];
const toggleAllBtn = document.getElementById("toggleAll");
const ALIAS = {{ physics: "modules", efficiency: "pipeline", sampling: "pipeline" }};
let allMode = false;

function pauseOutside(activeId) {{
  panes.forEach(p => {{
    if (!allMode && p.id !== activeId) {{
      p.querySelectorAll("video").forEach(v => v.pause());
    }}
  }});
}}

function go(rawId, pushHash = true) {{
  const id = ALIAS[rawId] || rawId;
  if (allMode) {{
    const target = document.getElementById(id);
    if (target) target.scrollIntoView({{behavior: "smooth"}});
    navBtns.forEach(b => b.classList.toggle("on", b.dataset.go === id));
    return;
  }}
  panes.forEach(p => p.classList.toggle("on", p.id === id));
  navBtns.forEach(b => b.classList.toggle("on", b.dataset.go === id));
  pauseOutside(id);
  scrollTo({{top: 0, behavior: "instant"}});
  if (pushHash) history.replaceState(null, "", "#" + id);
}}

document.querySelectorAll("[data-go]").forEach(btn => btn.addEventListener("click", () => go(btn.dataset.go)));

toggleAllBtn.addEventListener("click", () => {{
  allMode = !allMode;
  document.body.classList.toggle("all-mode", allMode);
  toggleAllBtn.classList.toggle("on", allMode);
  toggleAllBtn.textContent = allMode ? "回到分页模式" : "全页展开";
  if (!allMode) {{
    const cur = document.querySelector(".nav-tabs button.on")?.dataset.go || "overview";
    go(cur, false);
  }}
}});

const rawHash = location.hash.replace("#", "");
const initHash = ALIAS[rawHash] || rawHash;
if (panes.some(p => p.id === initHash)) {{
  go(initHash, false);
  requestAnimationFrame(() => scrollTo({{top: 0, behavior: "instant"}}));
  setTimeout(() => scrollTo({{top: 0, behavior: "instant"}}), 50);
}}

// Task filter (all / bimanual / single / upgraded)
const tfBtns = [...document.querySelectorAll("[data-tf]")];
const tSecs = [...document.querySelectorAll(".task-section")];
tfBtns.forEach(b => b.addEventListener("click", () => {{
  const mode = b.dataset.tf;
  tfBtns.forEach(x => x.classList.toggle("on", x === b));
  tSecs.forEach(sec => {{
    const secOk = mode === "all" || mode === "upgraded" || sec.dataset.tsec === mode;
    sec.style.display = secOk ? "" : "none";
    sec.querySelectorAll(".task-card").forEach(card => {{
      const cardOk = secOk && (mode !== "upgraded" || card.dataset.up === "1");
      card.style.display = cardOk ? "" : "none";
      if (!cardOk) card.querySelectorAll("video").forEach(v => v.pause());
    }});
  }});
}}));

// Module filter (all / solver / common)
const mfBtns = [...document.querySelectorAll("[data-mf]")];
const mSecs = [...document.querySelectorAll(".mod-section")];
mfBtns.forEach(b => b.addEventListener("click", () => {{
  const mode = b.dataset.mf;
  mfBtns.forEach(x => x.classList.toggle("on", x === b));
  mSecs.forEach(sec => {{
    const show = mode === "all" || sec.dataset.msec === mode;
    sec.style.display = show ? "" : "none";
    if (!show) sec.querySelectorAll("video").forEach(v => v.pause());
  }});
}}));

// Sync play paired videos
document.querySelectorAll(".sync-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const card = document.getElementById(btn.dataset.pair);
    const vids = [...card.querySelectorAll("video")];
    const anyPlaying = vids.some(v => !v.paused);
    if (anyPlaying) {{
      vids.forEach(v => v.pause());
      btn.textContent = "▶ 同步对比";
    }} else {{
      vids.forEach(v => {{ v.currentTime = 0; v.play().catch(() => {{}}); }});
      btn.textContent = "⏸ 暂停对比";
    }}
  }});
}});

// Single-unit horizontal bar charts
const COL = {{ b: "var(--base)", n: "var(--new)", f: "var(--p3)", g: "var(--gold)" }};
const FMT = {{
  s: v => v.toFixed(1) + "s",
  min: v => v.toFixed(1) + "m",
  min0: v => Math.round(v) + "m",
  h: v => v.toFixed(1) + "h",
  mm: v => v.toFixed(2),
  fps: v => Math.round(v).toLocaleString("en-US")
}};
const BARS = {bars_json};
for (const b of BARS) {{
  const el = document.getElementById(b.id);
  if (!el) continue;
  const fmt = FMT[b.fmt] || (v => String(v));
  for (const [k, name, v, suffix] of b.rows) {{
    const r = document.createElement("div");
    r.className = "brow";
    const w = Math.max(v / b.max * 42, 3);
    r.innerHTML = `<div class="lab">${{name}}</div><div class="btrack"><div class="bbar" style="width:${{w}}%;background:${{COL[k]}}"></div><span class="bval" style="left:calc(${{w}}% + 5px)">${{fmt(v)}}${{suffix || ""}}</span></div>`;
    el.appendChild(r);
  }}
}}

// Image lightbox
const lb = document.getElementById("lb");
const lbImg = lb.querySelector("img");
document.querySelectorAll(".img-fig img").forEach(img => {{
  img.addEventListener("click", () => {{ lbImg.src = img.src; lbImg.alt = img.alt; lb.classList.add("on"); }});
}});
lb.addEventListener("click", () => lb.classList.remove("on"));
document.addEventListener("keydown", e => {{ if (e.key === "Escape") lb.classList.remove("on"); }});
}})();
</script>
</body>
</html>
"""


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    out = build_html(data)
    out = re.sub(r"\n[ \t]+(?=<)", "\n", out)
    OUT_HTML.write_text(out, encoding="utf-8", newline="\n")
    sz = len(out.encode("utf-8"))
    print(f"Wrote {OUT_HTML} ({sz} B / {sz / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
