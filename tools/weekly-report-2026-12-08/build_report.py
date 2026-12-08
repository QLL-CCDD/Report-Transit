#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build weekly-report-2026-12-08.html from report_data.json (report-brief style).

Usage (from Report-Transit root):
    python tools/weekly-report-2026-12-08/build_report.py
    python tools/report-brief/scripts/audit_report_brief.py \
        --html weekly-report-2026-12-08.html \
        --tabs overview,tasks,physics,efficiency
"""
from __future__ import annotations

import html
import json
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
    has_pair = bool(t.get("v2_src"))
    sync_btn = (
        f'<button type="button" class="sync-btn" data-pair="card-{esc(t["id"])}">▶ 同步对比</button>'
        if has_pair
        else ""
    )
    if has_pair:
        vids_html = f"""        <div class="pair-vids">
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag exp">{esc(t["v1_tag"])}</span></div>
            <video controls muted loop playsinline preload="metadata" src="{esc(t["v1_src"])}"></video>
          </div>
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">{esc(t["v2_tag"])}</span></div>
            <video controls muted loop playsinline preload="metadata" src="{esc(t["v2_src"])}"></video>
          </div>
        </div>"""
    else:
        vids_html = f"""        <div class="single-vid">
          <div class="vid-box">
            <div class="vid-cap"><span class="vtag rl">{esc(t["v1_tag"])}</span></div>
            <video controls muted loop playsinline preload="metadata" src="{esc(t["v1_src"])}"></video>
          </div>
        </div>"""

    return f"""      <article class="task-card {cls}" id="card-{esc(t["id"])}">
        <div class="task-top">
          <div>
            <span class="tbadge {bcls}">{esc(t["badge"])}</span>
            <h3>{esc(t["title"])}</h3>
            <p class="task-desc">{esc(t["desc"])}</p>
          </div>
          <div class="stat-group">
            <div class="stat-pill"><span class="sk">专家</span><b>{esc(t["expert"])}</b></div>
            <div class="stat-pill rl"><span class="sk">RL</span><b>{esc(t["rl"])}</b></div>
            <div class="stat-pill hi"><b>{esc(t["highlight"])}</b></div>
            {sync_btn}
          </div>
        </div>
{vids_html}
      </article>"""


def build_html(data: dict) -> str:
    m = data["meta"]
    bi_tasks = data["bimanual_tasks"]
    sg_tasks = data["single_tasks"]
    total_n = len(bi_tasks) + len(sg_tasks)

    kpi_html = "\n".join(
        f"""    <div class="kpi" style="--c:{k["color"]}">
      <div class="kn">{esc(k["num"])}</div>
      <div class="kl">{esc(k["label"])}</div>
      <div class="kd">{esc(k["desc"])}</div>
    </div>"""
        for k in data["kpis"]
    )

    cover_html = "\n".join(
        f"""    <button type="button" class="cover-card" data-go="{esc(c["target"])}" style="--c:{c["color"]};--cs:{c["soft"]}">
      <div class="cn">{esc(c["cn"])}</div>
      <h2>{esc(c["title"])}</h2>
      <p>{esc(c["desc"])}</p>
      <span class="big">{esc(c["cta"])}</span>
    </button>"""
        for c in data["cover_cards"]
    )

    bi_cards_html = "\n\n".join(render_task_card(t, "bimanual") for t in bi_tasks)
    sg_cards_html = "\n\n".join(render_task_card(t, "single") for t in sg_tasks)

    eff_rows_html = "\n".join(
        f"""        <tr>
          <td><b>{esc(r["item"])}</b><span class="sub-muted">{esc(r["sub"])}</span></td>
          <td class="mono">{esc(r["before"])}<span class="sub-muted">{esc(r["before_sub"])}</span></td>
          <td class="mono">{esc(r["after"])}<span class="sub-muted">{esc(r["after_sub"])}</span></td>
          <td><span class="xbadge {esc(r.get("badge_cls", ""))}">{esc(r["badge"])}</span></td>
        </tr>"""
        for r in data["efficiency_rows"]
    )

    bar_cards_html = "\n".join(
        f"""    <div class="card" id="{esc(b["id"])}">
      <h3>{esc(b["title"])}</h3>
      <p class="q">{esc(b["unit"])}</p>
    </div>"""
        for b in data["efficiency_bars"]
    )

    bars_json = json.dumps(data["efficiency_bars"], ensure_ascii=False)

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

header.topbar{{
  position:sticky;top:0;z-index:40;
  display:flex;align-items:center;gap:6px;flex-wrap:wrap;
  padding:10px 22px;background:rgba(247,244,238,.96);
  backdrop-filter:blur(8px);border-bottom:1px solid var(--line);
}}
.brand{{font:700 18px var(--serif);color:var(--ink);margin-right:10px;white-space:nowrap}}
.nav-tabs{{display:flex;gap:5px;flex-wrap:wrap;align-items:center}}
.nav-tabs button{{
  font:600 14.5px var(--sans);padding:6px 14px;border:1px solid transparent;border-radius:8px;
  background:none;color:var(--ink2);cursor:pointer;white-space:nowrap;
}}
.nav-tabs button:hover{{background:var(--line)}}
.nav-tabs button.on{{background:var(--ink);color:var(--paper)}}
.top-right{{margin-left:auto;display:flex;align-items:center;gap:10px}}
.mode-btn{{
  font:600 13px var(--sans);padding:5px 12px;border-radius:999px;
  border:1px solid var(--line2);background:var(--card);color:var(--ink2);cursor:pointer;
}}
.mode-btn.on{{background:var(--p3);border-color:var(--p3);color:#fff}}
.date-pill{{font:600 12.5px var(--mono);color:var(--muted)}}

main.wrap{{max-width:1240px;margin:0 auto;padding:34px 28px 76px}}
section.pane{{display:none;scroll-margin-top:76px;animation:fadeIn .16s ease}}
section.pane.on{{display:block}}
body.all-mode section.pane{{display:block;padding-bottom:44px;margin-bottom:44px;border-bottom:2px solid var(--line)}}
body.all-mode section.pane:last-of-type{{border-bottom:none}}
@keyframes fadeIn{{from{{opacity:.4;transform:translateY(4px)}}to{{opacity:1;transform:none}}}}

.rule{{width:56px;height:4px;border-radius:2px;margin-bottom:14px;background:var(--c,var(--p1))}}
.kicker{{font:600 13px var(--mono);letter-spacing:.06em;color:var(--muted)}}
.hero-title{{font-size:38px;line-height:1.24;margin:8px 0 12px}}
.sec-title{{font-size:31px;line-height:1.26;margin:6px 0 12px}}
.lead{{font-size:18px;line-height:1.62;color:var(--ink2);max-width:960px}}
.answer{{
  margin:16px 0 24px;padding:15px 22px;background:var(--cs,var(--p2-soft));
  border-left:5px solid var(--c,var(--p2));border-radius:0 12px 12px 0;
  font-size:17px;line-height:1.58;color:var(--ink);
}}
.answer b{{color:var(--c,var(--p2))}}

/* Overview 3 pillars */
.kpi-row{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:26px 0 26px}}
.kpi{{
  background:var(--card);border:1px solid var(--line);border-top:4px solid var(--c);
  border-radius:14px;padding:20px 22px;
}}
.kpi .kn{{font:700 35px/1.15 var(--mono);color:var(--c)}}
.kpi .kl{{font:700 17px var(--serif);color:var(--ink);margin:8px 0 5px}}
.kpi .kd{{font-size:14.2px;line-height:1.52;color:var(--muted)}}

.cover-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}}
.cover-card{{
  display:flex;flex-direction:column;text-align:left;font:inherit;color:inherit;
  background:var(--card);border:1px solid var(--line);border-left:5px solid var(--c);
  border-radius:0 14px 14px 0;padding:22px 24px;cursor:pointer;
  transition:transform .12s,box-shadow .12s;
}}
.cover-card:hover{{transform:translateY(-2px);box-shadow:0 8px 24px rgba(40,30,10,.08)}}
.cover-card .cn{{font:700 12.5px var(--mono);color:var(--c);letter-spacing:.05em}}
.cover-card h2{{font-size:21px;line-height:1.35;margin:8px 0 10px}}
.cover-card p{{font-size:14.8px;line-height:1.6;color:var(--ink2);margin-bottom:16px}}
.cover-card .big{{
  margin-top:auto;align-self:flex-start;
  font:600 13.5px var(--mono);color:var(--c);background:var(--cs);padding:5px 12px;border-radius:6px;
}}

.gh{{
  display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;
  font:700 23px var(--serif);color:var(--ink);
  margin:28px 0 16px;padding-bottom:9px;border-bottom:2px solid var(--c,var(--p2));
}}
.gh span.num{{font:700 13px var(--mono);color:var(--paper);background:var(--c,var(--p2));border-radius:6px;padding:3px 10px}}
.gh em{{font:14.5px var(--sans);font-style:normal;color:var(--muted)}}

.filter-bar{{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 18px}}
.fbtn{{
  font:600 14px var(--sans);padding:6px 15px;border-radius:999px;
  border:1px solid var(--line2);background:var(--card);color:var(--ink2);cursor:pointer;
}}
.fbtn.on{{background:var(--ink);border-color:var(--ink);color:var(--paper)}}

/* Module 1: Tasks */
.task-list{{display:grid;grid-template-columns:1fr;gap:18px}}
.task-card{{
  background:var(--card);border:1px solid var(--line);border-radius:14px;
  padding:18px 22px;border-left:5px solid var(--p2);
}}
.task-card.bimanual{{border-left-color:var(--p1)}}
.task-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;margin-bottom:12px}}
.tbadge{{display:inline-block;font:700 12px var(--sans);padding:3px 10px;border-radius:999px;margin-bottom:6px}}
.tbadge.single{{background:var(--p2-soft);color:var(--p2)}}
.tbadge.hard{{background:var(--p1-soft);color:var(--p1)}}
.task-card h3{{font-size:20.5px;line-height:1.28;margin-bottom:4px}}
.task-desc{{font-size:14.8px;line-height:1.52;color:var(--ink2);max-width:740px}}

.stat-group{{display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
.stat-pill{{
  background:#FAF8F4;border:1px solid var(--line);border-radius:8px;
  padding:6px 11px;font-size:13.5px;display:flex;align-items:center;gap:5px;white-space:nowrap;
}}
.stat-pill .sk{{color:var(--muted);font-size:12.5px}}
.stat-pill b{{font-family:var(--mono);color:var(--ink)}}
.stat-pill.rl{{background:var(--p2-soft);border-color:#BFE0DA}}
.stat-pill.rl b{{color:var(--p2)}}
.stat-pill.hi{{background:var(--gold-soft);border-color:#E5D3A8}}
.stat-pill.hi b{{font-family:var(--sans);font-size:13px;color:#7E5A14}}
.sync-btn{{
  font:600 13px var(--sans);padding:6px 12px;border-radius:8px;
  border:1px solid var(--p2);background:#fff;color:var(--p2);cursor:pointer;white-space:nowrap;
}}
.sync-btn:hover{{background:var(--p2);color:#fff}}

.pair-vids{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.single-vid{{max-width:600px}}
.vid-box{{background:#FAF8F4;border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.vid-cap{{padding:6px 10px;background:#F4F0E8;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:8px;font-size:13px;color:var(--ink2)}}
.vtag{{font:700 11.5px var(--sans);padding:2px 8px;border-radius:5px;white-space:nowrap}}
.vtag.exp{{background:#E5DFD5;color:var(--ink)}}
.vtag.rl{{background:var(--p2);color:#fff}}
.vid-box video{{width:100%;display:block;background:#121210;aspect-ratio:16/9}}

/* Module 2: Physics Engines */
.mod-grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.mod-card{{
  background:var(--card);border:1px solid var(--line);border-top:4px solid var(--c,var(--p3));
  border-radius:14px;padding:20px 22px;display:flex;flex-direction:column;gap:12px;
}}
.mod-card.full{{grid-column:1 / -1}}
.mod-card.primary{{border-top-width:5px;box-shadow:0 6px 22px rgba(59,76,158,.08)}}
.mod-head{{display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
.prio-tag{{font:700 12px var(--sans);padding:3px 10px;border-radius:999px;background:var(--cs,var(--p3-soft));color:var(--c,var(--p3))}}
.mod-card h3{{font-size:21px;line-height:1.34}}
.mod-card p{{font-size:14.8px;line-height:1.6;color:var(--ink2)}}
.mod-metrics{{display:flex;gap:8px;flex-wrap:wrap}}
.mchip{{font:600 12.8px var(--mono);background:var(--cs,var(--p3-soft));color:var(--c,var(--p3));padding:4px 10px;border-radius:6px}}
.sub3{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.sub5{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}}
.sub-item{{background:#FAF8F4;border:1px solid var(--line);border-radius:10px;padding:12px 14px}}
.sub-item b{{display:block;font-size:14.2px;color:var(--ink);margin-bottom:4px}}
.sub-item span{{font-size:13.2px;line-height:1.5;color:var(--ink2)}}
.push-bottom{{margin-top:auto}}

/* Module 3: Efficiency */
.table-wrap{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:14px;margin:14px 0 20px}}
table{{border-collapse:collapse;width:100%;font-size:14.8px;line-height:1.5}}
th,td{{padding:12px 14px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}}
th{{font:700 13.5px var(--sans);color:var(--ink);background:#FAF8F4;white-space:nowrap}}
tr:last-child td{{border-bottom:none}}
td.mono{{font-family:var(--mono);font-size:13.8px;white-space:nowrap}}
.xbadge{{
  display:inline-block;font:700 13.2px var(--mono);white-space:nowrap;
  background:var(--p2-soft);color:var(--p2);padding:3px 10px;border-radius:6px;
}}
.xbadge.gold{{background:var(--gold-soft);color:#8A5E12}}
.xbadge.blue{{background:var(--p3-soft);color:var(--p3)}}
.sub-muted{{display:block;font-size:12.5px;color:var(--muted);margin-top:2px;white-space:normal}}

.g2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.g4{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 18px}}
.card h3{{font-size:18px;margin-bottom:4px}}
.card .q{{font-size:12.8px;color:var(--muted);margin-bottom:10px}}

.brow{{display:grid;grid-template-columns:76px 1fr;align-items:center;gap:8px;margin:9px 0;font-size:12.8px}}
.brow .lab{{color:var(--muted);text-align:right;white-space:nowrap}}
.btrack{{position:relative;height:26px;border-left:1px solid var(--line2)}}
.bbar{{position:absolute;left:0;top:4px;height:18px;border-radius:0 4px 4px 0}}
.bval{{position:absolute;top:3px;line-height:20px;font:600 12px var(--mono);color:var(--ink);white-space:nowrap}}

.foot-note{{margin-top:20px;padding-top:12px;border-top:1px solid var(--line);font-size:13.5px;line-height:1.6;color:var(--muted)}}

@media (max-width:960px){{
  .kpi-row,.cover-grid,.mod-grid,.sub3,.sub5,.g2,.g4,.pair-vids{{grid-template-columns:1fr}}
  .hero-title{{font-size:29px}}.sec-title{{font-size:24px}}
  main.wrap{{padding:22px 14px 60px}}
  .date-pill{{display:none}}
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
  <nav class="nav-tabs" aria-label="板块导航">
    <button type="button" data-go="overview" class="on">总览</button>
    <button type="button" data-go="tasks">① 任务与双臂 RL ({total_n})</button>
    <button type="button" data-go="physics">② 多物理仿真底座</button>
    <button type="button" data-go="efficiency">③ 效率与稳定体系</button>
  </nav>
  <div class="top-right">
    <button type="button" class="mode-btn" id="toggleAll">全页展开</button>
    <span class="date-pill">{esc(m["date_range"])}</span>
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

<!-- ==================== 1. 任务搭建与双臂 RL ==================== -->
<section class="pane" id="tasks">
  <div class="rule" style="--c:var(--p2)"></div>
  <div class="kicker">模块 ① · 真实物理与双臂纯稀疏 RL 训练</div>
  <h2 class="sec-title">新增与升级通关 {total_n} 道任务：{len(bi_tasks)} 道双臂高难 + {len(sg_tasks)} 道单臂真实物理</h2>
  <div class="answer" style="--c:var(--p2);--cs:var(--p2-soft)">{data["tasks_summary"]}</div>

  <div class="filter-bar" role="group" aria-label="筛选任务">
    <button type="button" class="fbtn on" data-tf="all">全部 ({total_n})</button>
    <button type="button" class="fbtn" data-tf="bimanual">双臂高难任务 ({len(bi_tasks)})</button>
    <button type="button" class="fbtn" data-tf="single">单臂真实物理升级 ({len(sg_tasks)})</button>
  </div>

  <div class="task-section" data-tsec="bimanual">
    <div class="gh" style="--c:var(--p1)"><span class="num">双臂高难</span>{len(bi_tasks)} 道双臂协同任务<em>覆盖真实螺纹、弹性卡扣、保护膜撕剥、抽绳布袋、柔性电线、拉铆与长程鞋盒（均 0 撞臂）</em></div>
    <div class="task-list">
{bi_cards_html}
    </div>
  </div>

  <div class="task-section" data-tsec="single">
    <div class="gh" style="--c:var(--p2)"><span class="num">真实物理升级</span>{len(sg_tasks)} 道单臂拟真任务<em>真实水流、3D 体积弹性海绵与去皱纯摩擦布料全部纯稀疏通关</em></div>
    <div class="task-list">
{sg_cards_html}
    </div>
  </div>

  <p class="foot-note">{esc(data["tasks_footnote"])}</p>
</section>

<!-- ==================== 2. 多物理仿真底座 ==================== -->
<section class="pane" id="physics">
  <div class="rule" style="--c:var(--p3)"></div>
  <div class="kicker">模块 ② · 沉淀可复用 GPU 多物理引擎（面向后续全部新任务）</div>
  <h2 class="sec-title">补齐刚体之外的 7 大类真实物理，千级并发不拖慢 RL</h2>
  <div class="answer" style="--c:var(--p3);--cs:var(--p3-soft)">
    <b>所有物理能力均解耦为即插即用的通用模块，零破坏已有任务。</b>从液体、软体、线缆、布袋到螺纹、卡扣、撕膜与折痕，一次性消灭此前“用刚体/假粘连近似”带来的仿真穿模与策略作弊问题。
  </div>

  <div class="mod-grid">
    <!-- 重点 1：置顶独占整行 + 主对比图内置在卡片内 -->
    <div class="mod-card full primary" style="--c:var(--p3);--cs:var(--p3-soft)">
      <div class="mod-head">
        <span class="prio-tag">重点 ① · 核心底座</span>
        <h3>1. 统一 GPU 批量多物理求解器底座：消灭“假物理”，保持千级并发高速</h3>
      </div>
      <p>此前复杂非刚体任务普遍只能用“钢珠冒充水流、硬块冒充海绵、粘连冒充夹布、一拔就掉冒充拧盖”等权宜近似，既失真又容易被强化学习钻空子。本阶段系统补齐 GPU 批处理多物理引擎，全部兼容高并发图形加速且保持默认老任务零改动。</p>
      <svg viewBox="0 0 1120 226" width="100%" role="img" aria-label="旧近似方案与自研多物理底座对比图" style="display:block;margin:2px 0">
        <rect x="0" y="0" width="1120" height="226" rx="12" fill="#FAF8F4" stroke="#E4DED3"/>
        <text x="24" y="30" font-size="15" font-weight="700" fill="#6F695F">优化前：用刚体与假粘连凑合（易穿模、易被 RL 钻漏洞、拖慢训练）</text>
        <rect x="24" y="42" width="196" height="44" rx="8" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="122" y="61" font-size="13" font-weight="700" fill="#3B3832" text-anchor="middle">16 颗钢珠冒充倒水</text>
        <text x="122" y="78" font-size="11.5" fill="#6F695F" text-anchor="middle">无连续水流 · 无法测洒漏</text>

        <rect x="234" y="42" width="196" height="44" rx="8" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="332" y="61" font-size="13" font-weight="700" fill="#3B3832" text-anchor="middle">硬砖块冒充软海绵</text>
        <text x="332" y="78" font-size="11.5" fill="#6F695F" text-anchor="middle">擦板不贴合 · 有限元太慢</text>

        <rect x="444" y="42" width="196" height="44" rx="8" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="542" y="61" font-size="13" font-weight="700" fill="#3B3832" text-anchor="middle">刚体硬棍冒充电线</text>
        <text x="542" y="78" font-size="11.5" fill="#6F695F" text-anchor="middle">杠杆乱甩 · RL 仅 73.8%</text>

        <rect x="654" y="42" width="196" height="44" rx="8" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="752" y="61" font-size="13" font-weight="700" fill="#3B3832" text-anchor="middle">布袋穿桶 + 衣服硬粘</text>
        <text x="752" y="78" font-size="11.5" fill="#6F695F" text-anchor="middle">剧烈抖动 · 违背真实摩擦</text>

        <rect x="864" y="42" width="232" height="44" rx="8" fill="#F5E5DC" stroke="#B0451E"/>
        <text x="980" y="61" font-size="13" font-weight="700" fill="#B0451E" text-anchor="middle">螺纹/卡扣/削剥靠简陋脚本</text>
        <text x="980" y="78" font-size="11.5" fill="#B0451E" text-anchor="middle">易拔盖作弊 · 缺自锁与阻尼峰</text>

        <text x="24" y="126" font-size="15" font-weight="700" fill="#14706A">优化后：7 大类通用 GPU 批量物理插件（真实形变/阻力 + 千级并发高吞吐 + 零破坏旧题）</text>
        <rect x="24" y="138" width="196" height="66" rx="8" fill="#DDEEEA" stroke="#14706A"/>
        <text x="122" y="162" font-size="13.5" font-weight="700" fill="#14706A" text-anchor="middle">GPU 批量连续水流</text>
        <text x="122" y="180" font-size="11.8" fill="#1C1B18" text-anchor="middle">倒水/咖啡/皂液 3 题通关</text>
        <text x="122" y="196" font-size="11.5" font-weight="700" fill="#14706A" text-anchor="middle">RL 95.5% ~ 100%</text>

        <rect x="234" y="138" width="196" height="66" rx="8" fill="#DDEEEA" stroke="#14706A"/>
        <text x="332" y="162" font-size="13.5" font-weight="700" fill="#14706A" text-anchor="middle">3D 体积弹性软体</text>
        <text x="332" y="180" font-size="11.8" fill="#1C1B18" text-anchor="middle">真实压痕 · 6,067 步/秒</text>
        <text x="332" y="196" font-size="11.5" font-weight="700" fill="#14706A" text-anchor="middle">快 2.1× · 显存 −88.5%</text>

        <rect x="444" y="138" width="196" height="66" rx="8" fill="#DDEEEA" stroke="#14706A"/>
        <text x="542" y="162" font-size="13.5" font-weight="700" fill="#14706A" text-anchor="middle">1D 柔性电线求解器</text>
        <text x="542" y="180" font-size="11.8" fill="#1C1B18" text-anchor="middle">局部弯曲吸能 · 仅占 1.7% 耗时</text>
        <text x="542" y="196" font-size="11.5" font-weight="700" fill="#14706A" text-anchor="middle">剪切 RL 跃升至 97.7%</text>

        <rect x="654" y="138" width="196" height="66" rx="8" fill="#DDEEEA" stroke="#14706A"/>
        <text x="752" y="162" font-size="13.5" font-weight="700" fill="#14706A" text-anchor="middle">抽绳布袋 + 展平纯摩擦</text>
        <text x="752" y="180" font-size="11.8" fill="#1C1B18" text-anchor="middle">三桶零穿模 · 衣物去皱平折</text>
        <text x="752" y="196" font-size="11.5" font-weight="700" fill="#14706A" text-anchor="middle">落桌抖动 −97.9%</text>

        <rect x="864" y="138" width="232" height="66" rx="8" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="980" y="162" font-size="13.5" font-weight="700" fill="#3B4C9E" text-anchor="middle">5 类机械与界面剥离插件</text>
        <text x="980" y="180" font-size="11.8" fill="#1C1B18" text-anchor="middle">螺纹 · 卡扣 · 撕膜 · 折痕 · 削剥</text>
        <text x="980" y="196" font-size="11.5" font-weight="700" fill="#3B4C9E" text-anchor="middle">步长减半收敛全过 · 零作弊</text>
      </svg>
      <div class="mod-metrics">
        <span class="mchip">7 大类通用物理模块</span>
        <span class="mchip">千级并发 GPU 原生批处理</span>
        <span class="mchip">0 破坏既有任务</span>
      </div>
    </div>

    <!-- 重点 2：3D 体积弹性海绵 + 真实水流双引擎（含对比视频） -->
    <div class="mod-card full" id="phys-sponge-pair" style="--c:var(--p2);--cs:var(--p2-soft)">
      <div class="mod-head">
        <span class="prio-tag">重点 ② · 流体与体积软体</span>
        <h3>2. 真实水流与 3D 体积弹性体双引擎：物理真实与训练速度兼得</h3>
        <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-sponge-pair">▶ 同步对比</button>
      </div>
      <div class="sub3">
        <div class="sub-item"><b>真实连续水流（3 题闭环）</b><span>数百粒子流体取代 16 颗刚体球，同时支撑连续倒水（99.0%）、带液咖啡防洒（95.5%）与行程线性按压皂液泵（100%）。</span></div>
        <div class="sub-item"><b>3D 体积弹性海绵（显存 −88.5%）</b><span>GPU 批量弹性求解器替代硬块与慢速有限元，1024 并发达 6,067 步/秒（快 2.1×），显存从 1.33 GB 压到 153 MB，数值误差 0.04%。</span></div>
        <div class="sub-item"><b>彻底扭转策略行为</b><span>刚体“硬砖海绵”擦板 50 秒超时失败；换用弹性海绵后真实下压贴合，纯稀疏 RL 仅 5.6 秒以 97.5% 高分通关。</span></div>
      </div>
      <div class="pair-vids">
        <div class="vid-box">
          <div class="vid-cap"><span class="vtag exp">优化前 · 刚体硬块海绵</span><span>无法压扁贴合砧板 · 易翘起漏擦</span></div>
          <video controls muted loop playsinline preload="metadata" src="f14-warp-elastic-sponge/sponge_rigid_box2x2.mp4"></video>
        </div>
        <div class="vid-box">
          <div class="vid-cap"><span class="vtag rl">优化后 · 自研 3D 弹性海绵</span><span>真实受压形变贴合 · RL 5.6 秒 97.5% 通关</span></div>
          <video controls muted loop playsinline preload="metadata" src="f14-warp-elastic-sponge/sponge_warp_elastic.mp4"></video>
        </div>
      </div>
    </div>

    <!-- 重点 3：5 类机械与界面剥离插件（含切槽自锁视频对比） -->
    <div class="mod-card full" id="phys-kerf-pair" style="--c:var(--p1);--cs:var(--p1-soft)">
      <div class="mod-head">
        <span class="prio-tag">重点 ③ · 精密接触与界面物理</span>
        <h3>3. 精细机械与界面剥离插件族：一次覆盖 5 类典型工业与日常阻力</h3>
        <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-kerf-pair">▶ 同步对比</button>
      </div>
      <div class="sub5">
        <div class="sub-item"><b>真实两圈螺旋副</b><span>强制 720° 旋转配合 9 mm 升程，100 N 硬拔仅动 0.3 mm，彻底堵死拔盖作弊。</span></div>
        <div class="sub-item"><b>弹性卡扣求解器</b><span>离线高精度标定后 0.07 ms 实时还原 8.5 N 扣入阻尼峰，开关饭盒均 100%。</span></div>
        <div class="sub-item"><b>薄膜剥离与锯齿撕断</b><span>还原方向各向异性粘接撕剥（6,256 步/秒），同时支持保护膜与保鲜膜任务。</span></div>
        <div class="sub-item"><b>弹塑性折痕插件</b><span>支持无底座瓦楞纸板真实按压起折与回弹，千级并发近零耗时，单手压不弯。</span></div>
        <div class="sub-item"><b>表层削剥与切槽自锁</b><span>过陡扎入后错向硬拉 100% 几何自锁，唯有顺槽卸力拔出再调平才能平稳削剥。</span></div>
      </div>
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

    <!-- 补充 4 & 5：左右并列同行 -->
    <div class="mod-card" id="phys-bag-pair" style="--c:var(--p2);--cs:var(--p2-soft)">
      <div class="mod-head">
        <span class="prio-tag">补充 ④ · 刚柔防穿桶</span>
        <h3>4. 抽绳布袋与刚柔耦合防抖防穿模</h3>
        <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-bag-pair">▶ 同步对比</button>
      </div>
      <p>补齐无固定锚点的双臂抽绳、精确封口防露杯与历史侧性防薄壁穿桶，三款垃圾桶穿桶帧数全部归零；搬运抖动降 <b>84.2%</b>，落桌交接抖动降 <b>97.9%</b>（11.4 → 0.24 mm）。</p>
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

    <div class="mod-card" id="phys-shirt-pair" style="--c:var(--gold);--cs:var(--gold-soft)">
      <div class="mod-head">
        <span class="prio-tag">补充 ⑤ · 线缆与衣物平整</span>
        <h3>5. 1D 柔性电线求解器 &amp; 衣物自动展平去皱</h3>
        <button type="button" class="sync-btn" style="margin-left:auto" data-pair="phys-shirt-pair">▶ 同步对比</button>
      </div>
      <p>1D 精确带状电线求解器在千级并发下仅占全步长 1.7% 耗时，将双臂剪线 RL 从刚体 73.8% 拉升到 <b>97.7%</b>；衣物自动展平消除初始褶皱（起伏从 15.5 → 4.1 mm），配合平整约束折得更整齐。</p>
      <div class="pair-vids push-bottom">
        <div class="vid-box">
          <div class="vid-cap"><span class="vtag exp">去皱前</span><span>衣物初始起皱翘边</span></div>
          <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/shirt_wrinkle_before.mp4"></video>
        </div>
        <div class="vid-box">
          <div class="vid-cap"><span class="vtag rl">去皱后</span><span>平铺服帖 · 3.4 秒折平</span></div>
          <video controls muted loop playsinline preload="metadata" src="weekly-2026-12-08-media/shirt_wrinkle_after.mp4"></video>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 3. 效率与稳定体系 ==================== -->
<section class="pane" id="efficiency">
  <div class="rule" style="--c:var(--gold)"></div>
  <div class="kicker">模块 ③ · 双臂 RL 提速、数据质检与工程闭环</div>
  <h2 class="sec-title">效率与稳定体系：2 秒拦坏库、冷启动快 25 倍、新题快 3–4 倍</h2>
  <div class="answer" style="--c:var(--p2);--cs:var(--p2-soft)">
    <b>不止提单步帧率，更砍掉 70%–85% 的无效返工耗时。</b>把高难双臂实战中踩过的坑沉淀为 6 项通用工程升级（免显卡 2 秒审库、2048 路冷启动提速、零等待训练循环、分阶段探索防冻僵、自动防溢出扩容与全流程标准闭环）。
  </div>

  <div class="gh" style="--c:var(--gold)"><span class="num">前后对比</span>使用前 vs 使用后核心效率指标<em>全部基于近 5 天实机同配置实测</em></div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>优化环节（通用能力）</th>
          <th>优化前</th>
          <th>优化后</th>
          <th>提速 / 改进幅度</th>
        </tr>
      </thead>
      <tbody>
{eff_rows_html}
      </tbody>
    </table>
  </div>

  <div class="g2">
    <div class="card">
      <h3>为什么能少踩 7 成返工坑？把坏库拦在开训前 2 秒</h3>
      <p class="q">免显卡体检 + 单手防作弊自动化，避免上卡空转十几小时</p>
      <svg viewBox="0 0 560 206" width="100%" role="img" aria-label="2秒起点库体检原理对比图" style="display:block">
        <rect x="0" y="0" width="560" height="206" rx="10" fill="#FAF8F4"/>
        <text x="16" y="28" font-size="13.2" font-weight="700" fill="#6F695F">优化前：盲目开训 → 卡死 15 小时后才发现轨迹断层或错槽</text>
        <rect x="16" y="40" width="110" height="32" rx="6" fill="#EFEBE3" stroke="#CEC6B8"/>
        <text x="71" y="60" font-size="12" fill="#3B3832" text-anchor="middle">建完起点库</text>
        <text x="135" y="60" font-size="14" fill="#8A8376">→</text>
        <rect x="150" y="40" width="236" height="32" rx="6" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="4 3"/>
        <text x="268" y="60" font-size="12" font-weight="700" fill="#B0451E" text-anchor="middle">显卡空跑 10–18 小时卡 0% 平台</text>
        <text x="395" y="60" font-size="14" fill="#B0451E">→</text>
        <rect x="410" y="40" width="134" height="32" rx="6" fill="#F5E5DC" stroke="#B0451E"/>
        <text x="477" y="60" font-size="12" fill="#B0451E" text-anchor="middle">人工逐帧回查返工</text>

        <text x="16" y="108" font-size="13.2" font-weight="700" fill="#14706A">优化后：2 秒免显卡自动体检（7 项物理连续性扫描，14 库 0 误报）</text>
        <rect x="16" y="122" width="110" height="58" rx="6" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="71" y="147" font-size="12.2" font-weight="700" fill="#3B4C9E" text-anchor="middle">2 秒 CPU 体检</text>
        <text x="71" y="165" font-size="11" fill="#3B3832" text-anchor="middle">静帧/空洞/姿态崖</text>
        <text x="135" y="155" font-size="14" fill="#14706A">→</text>
        <rect x="150" y="122" width="184" height="58" rx="6" fill="#DDEEEA" stroke="#14706A"/>
        <text x="242" y="147" font-size="12.2" font-weight="700" fill="#14706A" text-anchor="middle">分段探索 + 防冻僵</text>
        <text x="242" y="165" font-size="11" fill="#3B3832" text-anchor="middle">闭爪切白噪 · 破僵 ×5.6</text>
        <text x="343" y="155" font-size="14" fill="#14706A">→</text>
        <rect x="358" y="122" width="186" height="58" rx="6" fill="#DDEEEA" stroke="#14706A"/>
        <text x="451" y="147" font-size="12.2" font-weight="700" fill="#14706A" text-anchor="middle">自动双臂冻结验收</text>
        <text x="451" y="165" font-size="11" fill="#3B3832" text-anchor="middle">7.7–9.0 h 稳定过线</text>
      </svg>
    </div>

    <div class="card">
      <h3>为什么大并发快了那么多？砍掉冷启动与同步气泡</h3>
      <p class="q">批处理挂传感器 + 稀疏留帧 + 零同步主循环 + 自动防溢出</p>
      <svg viewBox="0 0 560 206" width="100%" role="img" aria-label="多资产冷启动与主循环提速原理图" style="display:block">
        <rect x="0" y="0" width="560" height="206" rx="10" fill="#FAF8F4"/>
        <text x="16" y="28" font-size="13.2" font-weight="700" fill="#6F695F">优化前：逐环境串行挂传感器（35 分钟）+ 每步 GPU/CPU 同步等待</text>
        <rect x="16" y="42" width="380" height="24" rx="4" fill="#F5E5DC" stroke="#B0451E" stroke-dasharray="4 3"/>
        <text x="206" y="58" font-size="11.8" font-weight="700" fill="#B0451E" text-anchor="middle">2048 路冷启动耗时 35+ 分钟（多次触发内存/碰撞溢出）</text>
        <rect x="402" y="42" width="142" height="24" rx="4" fill="#8A8376"/>
        <text x="473" y="58" font-size="11.5" fill="#fff" text-anchor="middle">同步气泡拖慢步频</text>

        <text x="16" y="106" font-size="13.2" font-weight="700" fill="#14706A">优化后：批处理挂传感器 + 零同步热路径 + 自动按幂次扩碰撞缓存</text>
        <rect x="16" y="120" width="36" height="26" rx="4" fill="#14706A"/>
        <text x="60" y="137" font-size="12" font-weight="700" fill="#14706A">84 秒完成冷启动（快 ~25×）</text>

        <rect x="16" y="158" width="256" height="30" rx="6" fill="#E2E5F4" stroke="#3B4C9E"/>
        <text x="144" y="177" font-size="12" font-weight="700" fill="#3B4C9E" text-anchor="middle">双臂单路建库快 1.41×（省 482 MB）</text>
        <rect x="284" y="158" width="260" height="30" rx="6" fill="#DDEEEA" stroke="#14706A"/>
        <text x="414" y="177" font-size="12" font-weight="700" fill="#14706A" text-anchor="middle">2048 路训练 +17.9% · 零碰撞溢出</text>
      </svg>
    </div>
  </div>

  <div class="g4" style="margin-top:18px">
{bar_cards_html}
  </div>

  <p class="foot-note">{esc(data["efficiency_footnote"])}</p>
</section>

</main>

<script>
(() => {{
"use strict";

const panes = [...document.querySelectorAll("section.pane")];
const navBtns = [...document.querySelectorAll(".nav-tabs button")];
const toggleAllBtn = document.getElementById("toggleAll");
let allMode = false;

function pauseOutside(activeId) {{
  panes.forEach(p => {{
    if (!allMode && p.id !== activeId) {{
      p.querySelectorAll("video").forEach(v => v.pause());
    }}
  }});
}}

function go(id, pushHash = true) {{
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

document.querySelectorAll("[data-go]").forEach(btn => {{
  btn.addEventListener("click", () => go(btn.dataset.go));
}});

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

const initHash = location.hash.replace("#", "");
if (panes.some(p => p.id === initHash)) {{
  go(initHash, false);
  requestAnimationFrame(() => scrollTo({{top: 0, behavior: "instant"}}));
  setTimeout(() => scrollTo({{top: 0, behavior: "instant"}}), 50);
}}

const tfBtns = [...document.querySelectorAll("[data-tf]")];
const tSecs = [...document.querySelectorAll(".task-section")];
tfBtns.forEach(b => b.addEventListener("click", () => {{
  const mode = b.dataset.tf;
  tfBtns.forEach(x => x.classList.toggle("on", x === b));
  tSecs.forEach(sec => {{
    const show = mode === "all" || sec.dataset.tsec === mode;
    sec.style.display = show ? "" : "none";
    if (!show) sec.querySelectorAll("video").forEach(v => v.pause());
  }});
}}));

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

const COL = {{ b: "var(--base)", n: "var(--new)", f: "var(--p3)", g: "var(--gold)" }};
const FMT = {{
  h: v => v.toFixed(1) + " h",
  min: v => v.toFixed(1) + " min",
  mm: v => v.toFixed(2) + " mm",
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
    const w = Math.max(v / b.max * 46, 3);
    r.innerHTML = `<div class="lab">${{name}}</div><div class="btrack"><div class="bbar" style="width:${{w}}%;background:${{COL[k]}}"></div><span class="bval" style="left:calc(${{w}}% + 6px)">${{fmt(v)}}${{suffix || ""}}</span></div>`;
    el.appendChild(r);
  }}
}}
}})();
</script>
</body>
</html>
"""


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    out = build_html(data)
    OUT_HTML.write_text(out, encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_HTML} ({len(out.encode('utf-8')) / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
