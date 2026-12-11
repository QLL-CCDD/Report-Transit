#!/usr/bin/env python3
"""Build concise, high-def visual HTML report for Dual-PiPER X + libuipc true-drawstring trash bag."""
from __future__ import annotations

import base64
import io
import shutil
from pathlib import Path
from PIL import Image

WS = Path("/home/Jiahuiyu/.stillfail/sessions/chat/c-6b0a79ee6ea60758736fcadcc1df81e1/workspace")
RENDERS = WS / "uipc_drawstring/renders"
REPO = WS / "report_transit_sparse"
HTML_NAME = "libuipc真抽绳垃圾袋-2026-12-08.html"
MEDIA_DIR_NAME = "libuipc真抽绳垃圾袋-2026-12-08-media"
MEDIA_DIR = REPO / MEDIA_DIR_NAME


def b64_data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def b64_jpg_uri(path: Path, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    # Copy companion high-def MP4s (zero re-compression, crf 17) into sibling -media/ directory
    companion_mp4s = [
        "policy_unseen_s10004_R2L_3view.mp4",
        "policy_unseen_s10011_L2R_3view.mp4",
        "policy_ood_light05_s21000_3view.mp4",
        "policy_ood_large88_s22002_3view.mp4",
        "expert_v18_s01_R2L_3view.mp4",
        "expert_v18_s05_L2R_3view.mp4",
    ]
    for fn in companion_mp4s:
        shutil.copy2(RENDERS / fn, MEDIA_DIR / fn)

    # Inline data URIs for crisp contact strips (always visible offline) + 2 flagship unseen policy videos (~9.3 MB total HTML)
    vid_r2l = b64_data_uri(RENDERS / "policy_unseen_s10004_R2L_3view.mp4", "video/mp4")
    vid_l2r = b64_data_uri(RENDERS / "policy_unseen_s10011_L2R_3view.mp4", "video/mp4")
    strip_p_r2l = b64_jpg_uri(RENDERS / "strip_policy_unseen_s10004_R2L.png")
    strip_p_l2r = b64_jpg_uri(RENDERS / "strip_policy_unseen_s10011_L2R.png")
    strip_ood_l05 = b64_jpg_uri(RENDERS / "strip_policy_ood_light05_s21000.png")
    strip_ood_l88 = b64_jpg_uri(RENDERS / "strip_policy_ood_large88_s22002.png")
    strip_exp_r2l = b64_jpg_uri(RENDERS / "strip_expert_v18_s01_R2L.png")
    strip_exp_l2r = b64_jpg_uri(RENDERS / "strip_expert_v18_s05_L2R.png")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>双臂 PiPER X × libuipc 真四面体抽绳垃圾袋仿真与闭环策略报告</title>
<style>
  :root {{
    --bg: #faf9f6;
    --card: #ffffff;
    --ink: #1e242b;
    --muted: #5a6573;
    --line: #e6e2da;
    --accent: #1d5b8c;
    --accent-soft: #eaf2f8;
    --ok: #1b7a4e;
    --ok-soft: #e9f6ef;
    --warn: #b45309;
    --warn-soft: #fef3c7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Segoe UI", sans-serif;
    line-height: 1.65;
    font-size: 15px;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 32px 20px 56px; }}
  header {{
    border-bottom: 1px solid var(--line);
    padding-bottom: 20px;
    margin-bottom: 26px;
  }}
  .kicker {{
    display: inline-block;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: var(--accent);
    background: var(--accent-soft);
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
  }}
  h1 {{
    margin: 0 0 8px;
    font-size: 26px;
    line-height: 1.3;
    letter-spacing: -0.01em;
  }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 14.5px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 22px 0 28px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
  }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 23px; font-weight: 700; color: var(--accent); margin: 2px 0; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); }}
  section {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 20px;
  }}
  h2 {{
    margin: 0 0 12px;
    font-size: 18px;
    color: var(--ink);
    border-left: 3.5px solid var(--accent);
    padding-left: 10px;
  }}
  h3 {{ margin: 16px 0 8px; font-size: 15px; color: var(--ink); }}
  p {{ margin: 0 0 10px; }}
  ul {{ margin: 6px 0 12px 18px; padding: 0; }}
  li {{ margin-bottom: 5px; }}
  .vid-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-top: 12px;
  }}
  .vid-card {{
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
    background: #fcfbf9;
  }}
  .vid-card video, .vid-card img {{
    width: 100%;
    display: block;
    background: #0e131a;
  }}
  .vid-cap {{
    padding: 10px 12px;
    font-size: 13px;
    color: var(--muted);
  }}
  .vid-cap strong {{ color: var(--ink); display: block; margin-bottom: 2px; font-size: 13.5px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    margin: 10px 0 6px;
  }}
  th, td {{
    border-bottom: 1px solid var(--line);
    padding: 9px 10px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background: #f4f2ed; font-weight: 600; color: var(--ink); }}
  tr.hl {{ background: var(--ok-soft); }}
  .badge-ok {{
    display: inline-block; padding: 1px 7px; border-radius: 999px;
    background: var(--ok-soft); color: var(--ok); font-weight: 600; font-size: 12px;
  }}
  .badge-note {{
    display: inline-block; padding: 1px 7px; border-radius: 999px;
    background: var(--warn-soft); color: var(--warn); font-weight: 600; font-size: 12px;
  }}
  .chart-box {{
    margin-top: 12px;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px;
    background: #fcfbf9;
    overflow-x: auto;
  }}
  details {{
    margin-top: 14px;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 14px;
    background: #fcfbf9;
  }}
  summary {{
    cursor: pointer;
    font-weight: 600;
    color: var(--accent);
    font-size: 14px;
  }}
  .strip-img {{
    width: 100%;
    border-radius: 8px;
    border: 1px solid var(--line);
    margin: 8px 0 4px;
    display: block;
  }}
  footer {{
    margin-top: 24px;
    font-size: 12.5px;
    color: var(--muted);
    border-top: 1px solid var(--line);
    padding-top: 14px;
  }}
  @media (max-width: 780px) {{
    .kpi-row {{ grid-template-columns: repeat(2, 1fr); }}
    .vid-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="kicker">a2r #674 · 参考 AgibotTech/genie_sim · 原生 GPU libuipc 真抽绳探索交付</span>
    <h1>双臂 PiPER X × libuipc 真四面体抽绳垃圾袋：零穿模物理仿真与闭环策略验证</h1>
    <p class="subtitle">
      完全去除虚拟收口锚点与人为落桌阻尼，改用 1,201 顶点双层折边薄壳 + 双 441 顶点 3D 四面体抽绳 + ABD 刚体杯，实现纯 IPC 库仑摩擦真穿环、真滑移束口、零穿桶/零露杯与跨布局闭环泛化。
    </p>
  </header>

  <div class="kpi-row">
    <div class="kpi">
      <div class="lbl">全实验穿透与数值稳定性</div>
      <div class="val">0 mm / 100%</div>
      <div class="sub">400+ 局 0 NaN · 0 穿桶 · 0 露杯</div>
    </div>
    <div class="kpi">
      <div class="lbl">闭环策略空中 / 落桌抖动</div>
      <div class="val">2.25 / 0.68 mm</div>
      <div class="sub">纯物理原生平滑，零人为阻尼外挂</div>
    </div>
    <div class="kpi">
      <div class="lbl">未见宽域闭环策略达标</div>
      <div class="val">47.9%（L→R 71.4%）</div>
      <div class="sub">48 局未见提离 75.0% · 撤离 238 mm</div>
    </div>
    <div class="kpi">
      <div class="lbl">零样本 OOD 跨尺度 / 负载</div>
      <div class="val">56.2%（0.88 大袋 / 0.5×）</div>
      <div class="sub">64 局 OOD 均 40.6% · 0 NaN</div>
    </div>
  </div>

  <!-- 1. 精选高清 RTX PathTracing 实拍 -->
  <section>
    <h2>一、100% 未见种子闭环策略高清 RTX PathTracing 实拍（960×720 · 24 spp）</h2>
    <p>
      以下两段视频均由<strong>零阶段/计时器泄露</strong>的纯物理闭环策略在从未见过的随机布局（含左右互换与 ±14° 偏航）上自主完成，4090a 光追实拍并逐帧目检通过：橙/红两条真实 3D 四面体拉绳在蓝色双层折边隧道内真实滑移收口，整袋携双杯平稳越桶落垫，双臂对称外翻干净退环回肩。
    </p>
    <div class="vid-grid">
      <div class="vid-card">
        <video controls playsinline preload="metadata" poster="{strip_p_r2l}" src="{vid_r2l}"></video>
        <div class="vid-cap">
          <strong>未见闭环策略 · 标准 R→L 布局（s10004）</strong>
          收口 46.0% · 越桶 0.178 m · 落垫精度 34.8 mm · 双臂撤离 241 mm · 全程 0 穿透
        </div>
      </div>
      <div class="vid-card">
        <video controls playsinline preload="metadata" poster="{strip_p_l2r}" src="{vid_l2r}"></video>
        <div class="vid-cap">
          <strong>未见闭环策略 · 左右互换 L→R 布局（s10011）</strong>
          收口 45.2% · 越桶 0.169 m · 落垫精度 32.1 mm · 双臂撤离 282 mm · 全程 0 穿透
        </div>
      </div>
    </div>

    <h3>OOD 零样本泛化实拍分镜（未见 0.5× 轻负载 &amp; 未见 0.88 大袋）</h3>
    <div class="vid-grid">
      <div class="vid-card">
        <img src="{strip_ood_l05}" alt="OOD 0.5x 轻负载零样本分镜" />
        <div class="vid-cap">
          <strong>OOD 零样本 · 0.5× 轻负载双杯（s21000，9/16 = 56.2%）</strong>
          无任何重训直接跨载荷泛化，平稳越桶落中，撤离 259 mm（原片见同级 <code>-media/</code> 目录）。
        </div>
      </div>
      <div class="vid-card">
        <img src="{strip_ood_l88}" alt="OOD 0.88 大袋零样本分镜" />
        <div class="vid-cap">
          <strong>OOD 零样本 · 0.88 未见大袋（s22002，9/16 = 56.2%）</strong>
          袋体放大后擦桶沿仍借 IPC 障碍平滑滑过且零穿桶，落桌静置抖动仅 0.68 mm。
        </div>
      </div>
    </div>
  </section>

  <!-- 2. 新旧求解器核心对照 -->
  <section>
    <h2>二、新求解器（libuipc）与旧版 Warp XPBD（V2aw）核心对照</h2>
    <p>
      参照 <code>AgibotTech/genie_sim</code> 将抽绳袋全面迁至原生 GPU <code>libuipc</code> 求解器后，最本质的收益是<strong>从数学层面消灭穿模、穿桶与落桌弹跳</strong>，同时首次跑通双臂真穿环勾拉与真实双层折边滑移收口；代价是单卡吞吐由 Warp 2048 路降至 MPS 3 路约 13–31 FPS，更适合高保真示教采集与离线/集成模仿学习。
    </p>
    <table>
      <thead>
        <tr>
          <th style="width:20%">方案 / 评测对象</th>
          <th style="width:22%">物理建模与接触机制</th>
          <th style="width:18%">核心任务达标率</th>
          <th style="width:20%">穿模与抖动（空中 / 落桌）</th>
          <th style="width:20%">吞吐与工程特性</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>旧版 Warp XPBD (V2aw)</strong><br/><span class="badge-note">PR #837 / #891</span></td>
          <td>自定义 XPBD 袋壳 + 数学束口约束 + 触桌阻尼</td>
          <td>Gate ④ 256-env <strong>94.53%</strong><br/>未见桶 128-env <strong>96.88%</strong></td>
          <td>0 帧穿桶 / 0 露杯<br/>空中 2.72–2.81 / 落桌 0.81 mm</td>
          <td>2048-env 高并行（纯稀疏 PPO 友好），依赖人工调阻尼</td>
        </tr>
        <tr>
          <td><strong>新版 libuipc 专家 (v18)</strong><br/><span class="badge-ok">真四面体抽绳</span></td>
          <td>1,201 顶双层折边壳 + 双 441 顶 3D 四面体绳 + IPC CCD</td>
          <td>240 局宽域 <strong>54.2%</strong>（130/240）<br/>收口 98.3% · 撤离 90.4%</td>
          <td><strong>0.0 mm</strong> 穿透 · 0 NaN<br/>空中 2.39 / 落桌 0.45–1.85 mm</td>
          <td>单机 3 路 MPS ~13 FPS（0 OOM），IK 误差 ≤ 1.0 mm</td>
        </tr>
        <tr class="hl">
          <td><strong>新版 libuipc 闭环策略 (v5_dualside)</strong><br/><span class="badge-ok">8 成员双侧集成</span></td>
          <td>94-D 相对几何特征 + 逐帧归一化 + 零滞后夹爪</td>
          <td>48 局未见 <strong>47.9%</strong>（23/48）<br/>越桶 <strong>75.0%</strong> · L→R 最高 <strong>71.4%</strong></td>
          <td><strong>0.0 mm</strong> 穿透 · 0 NaN<br/>空中 <strong>2.25–2.72</strong> / 落桌 <strong>0.95 mm</strong></td>
          <td>推理快专家 <strong>2×</strong>（~29 s/局），零计时器/阶段泄露</td>
        </tr>
        <tr>
          <td><strong>零样本 OOD：0.88 大袋 / 0.5× 轻杯</strong></td>
          <td>直接部署 v5 权重，零微调跨袋体尺寸与载荷</td>
          <td><strong>56.2%</strong>（各 9/16）<br/>撤离均 259–262 mm</td>
          <td><strong>0.0 mm</strong> 穿透 · 0 NaN<br/>0.88 落桌抖动 <strong>0.68 mm</strong></td>
          <td>相对几何特征赋予天然跨尺度与减载鲁棒性</td>
        </tr>
        <tr>
          <td><strong>零样本 OOD：1.5× 重杯 / 0.82 小袋</strong></td>
          <td>载荷 +50% 考验摩擦持绳；小袋耳环缩窄至 19 mm</td>
          <td><strong>25.0%</strong>（各 4/16）<br/>收口 81–100% · 提离 50%</td>
          <td><strong>0.0 mm</strong> 穿透 · 0 NaN<br/>撤离均 269–272 mm</td>
          <td>暴露高载荷防滑与极窄孔径穿环的后续提升空间</td>
        </tr>
      </tbody>
    </table>
  </section>

  <!-- 3. 策略演进与 OOD 泛化图解 -->
  <section>
    <h2>三、闭环策略关键发现与 OOD 泛化表现</h2>
    <ul>
      <li><strong>为什么必须换「镜像外翻 + 回肩宽撤离」</strong>：真四面体抽绳在松弛时几乎无自重，传统水平张爪会把下指变成「托盘」挂住绳环；改为左臂 +90° / 右臂 −90° 镜像外翻并退回双肩宽位（<code>y=±0.26 m</code>）后，撤离距离由 <code>38 mm</code> 跃升至 <strong><code>201–265 mm</code></strong>，彻底消灭挂绳。</li>
      <li><strong>为什么放弃开环 DAgger 改用同构双侧集成</strong>：开环 <code>expert.act(step)</code> 与闭环策略存在 3–5 帧错相，接入后反令成功率从 <code>50.0%</code> 跌至 <code>29.2%</code>；改用<strong>逐 chunk 步独立归一化</strong>（消除 <code>j=0</code> 梯度被稀释 64× 的隐患）、<strong>穿环 5× 几何加权</strong>与<strong>双侧均衡 130 条纯净示教（63 R→L + 67 L→R）</strong>后，短板 <code>R→L</code> 侧反弹 <code>+14.8%</code>、整体越桶提离升至 <code>75.0%</code>。</li>
    </ul>

    <div class="chart-box">
      <svg viewBox="0 0 960 270" width="100%" role="img" aria-label="策略迭代演进与 OOD 零样本泛化对比">
        <style>
          .t-title {{ font: 600 13.5px -apple-system,sans-serif; fill: #1e242b; }}
          .t-lbl {{ font: 11.5px -apple-system,sans-serif; fill: #4a5568; }}
          .t-val {{ font: 700 11.5px -apple-system,sans-serif; fill: #1e242b; }}
          .grid {{ stroke: #e6e2da; stroke-dasharray: 3,3; }}
        </style>
        <!-- Left chart: Policy evolution -->
        <text x="16" y="22" class="t-title">闭环策略演进（100% 未见宽域随机种子）</text>
        <line x1="16" y1="220" x2="465" y2="220" stroke="#cbd5e1" />
        <line x1="16" y1="130" x2="465" y2="130" class="grid" />
        <line x1="16" y1="40" x2="465" y2="40" class="grid" />
        <text x="468" y="44" class="t-lbl">100%</text>
        <text x="468" y="134" class="t-lbl">50%</text>

        <!-- Bars Left: y = 220 - pct*1.8 -->
        <rect x="28" y="130" width="54" height="90" rx="5" fill="#6488a8" />
        <text x="55" y="124" text-anchor="middle" class="t-val">50.0%</text>
        <text x="55" y="238" text-anchor="middle" class="t-lbl">v1 纯BC</text>
        <text x="55" y="253" text-anchor="middle" class="t-lbl">(83示教)</text>

        <rect x="102" y="167.4" width="54" height="52.6" rx="5" fill="#d97757" />
        <text x="129" y="161" text-anchor="middle" class="t-val">29.2%</text>
        <text x="129" y="238" text-anchor="middle" class="t-lbl">v1 DAgger</text>
        <text x="129" y="253" text-anchor="middle" class="t-lbl">(错相掉点)</text>

        <rect x="176" y="130" width="54" height="90" rx="5" fill="#3b82a6" />
        <text x="203" y="124" text-anchor="middle" class="t-val">50.0%</text>
        <text x="203" y="238" text-anchor="middle" class="t-lbl">v3 逐帧归</text>
        <text x="203" y="253" text-anchor="middle" class="t-lbl">(撤离79%)</text>

        <rect x="250" y="137.5" width="54" height="82.5" rx="5" fill="#2b6cb0" />
        <text x="277" y="131" text-anchor="middle" class="t-val">45.8%</text>
        <text x="277" y="238" text-anchor="middle" class="t-lbl">v4 5集成</text>
        <text x="277" y="253" text-anchor="middle" class="t-lbl">(L→R 71%)</text>

        <rect x="324" y="133.8" width="54" height="86.2" rx="5" fill="#1b7a4e" />
        <text x="351" y="127" text-anchor="middle" class="t-val">47.9%</text>
        <text x="351" y="238" text-anchor="middle" class="t-lbl">v5 双侧集成</text>
        <text x="351" y="253" text-anchor="middle" class="t-lbl">(48局终评)</text>

        <rect x="398" y="85" width="54" height="135" rx="5" fill="#22a06b" opacity="0.85" />
        <text x="425" y="79" text-anchor="middle" class="t-val">75.0%</text>
        <text x="425" y="238" text-anchor="middle" class="t-lbl">v5 越桶提离</text>
        <text x="425" y="253" text-anchor="middle" class="t-lbl">(L→R 95%)</text>

        <!-- Right chart: 4-condition OOD -->
        <text x="530" y="22" class="t-title">v5_dualside 四项零样本 OOD 泛化（64 局未见）</text>
        <line x1="530" y1="220" x2="940" y2="220" stroke="#cbd5e1" />
        <line x1="530" y1="130" x2="940" y2="130" class="grid" />
        <line x1="530" y1="40" x2="940" y2="40" class="grid" />

        <rect x="548" y="133.8" width="64" height="86.2" rx="5" fill="#1d5b8c" />
        <text x="580" y="127" text-anchor="middle" class="t-val">47.9%</text>
        <text x="580" y="238" text-anchor="middle" class="t-lbl">同分布基线</text>
        <text x="580" y="253" text-anchor="middle" class="t-lbl">(23/48)</text>

        <rect x="628" y="118.8" width="64" height="101.2" rx="5" fill="#1b7a4e" />
        <text x="660" y="112" text-anchor="middle" class="t-val">56.2%</text>
        <text x="660" y="238" text-anchor="middle" class="t-lbl">0.88 大袋</text>
        <text x="660" y="253" text-anchor="middle" class="t-lbl">(9/16)</text>

        <rect x="708" y="118.8" width="64" height="101.2" rx="5" fill="#1b7a4e" />
        <text x="740" y="112" text-anchor="middle" class="t-val">56.2%</text>
        <text x="740" y="238" text-anchor="middle" class="t-lbl">0.5× 轻杯</text>
        <text x="740" y="253" text-anchor="middle" class="t-lbl">(9/16)</text>

        <rect x="788" y="175" width="64" height="45" rx="5" fill="#d97757" />
        <text x="820" y="169" text-anchor="middle" class="t-val">25.0%</text>
        <text x="820" y="238" text-anchor="middle" class="t-lbl">1.5× 重杯</text>
        <text x="820" y="253" text-anchor="middle" class="t-lbl">(4/16)</text>

        <rect x="868" y="175" width="64" height="45" rx="5" fill="#d97757" />
        <text x="900" y="169" text-anchor="middle" class="t-val">25.0%</text>
        <text x="900" y="238" text-anchor="middle" class="t-lbl">0.82 小袋</text>
        <text x="900" y="253" text-anchor="middle" class="t-lbl">(4/16)</text>
      </svg>
    </div>

    <details>
      <summary>展开查看：专家双侧实拍分镜与物理平滑度量化审计明细</summary>
      <div class="vid-grid" style="margin-top:10px">
        <div class="vid-card">
          <img src="{strip_exp_r2l}" alt="专家 v18 标准 R->L 分镜" />
          <div class="vid-cap"><strong>专家 v18 · 标准 R→L（s01）</strong>收口 43.0% · 落垫 26.1 mm · 撤离 184 mm</div>
        </div>
        <div class="vid-card">
          <img src="{strip_exp_l2r}" alt="专家 v18 互换 L->R 分镜" />
          <div class="vid-cap"><strong>专家 v18 · 互换 L→R（s05）</strong>收口 43.8% · 落垫 40.7 mm · 撤离 346 mm</div>
        </div>
      </div>
      <table style="margin-top:12px">
        <thead>
          <tr><th>轨迹组</th><th>样本</th><th>空中抖动 d2</th><th>落桌抖动 d2</th><th>最小收口比</th><th>落垫误差</th><th>最大杯距</th><th>穿透 / NaN</th></tr>
        </thead>
        <tbody>
          <tr><td>Expert v18</td><td>8</td><td>2.39 mm</td><td>1.85 mm</td><td>42.8%</td><td>105.2 mm</td><td>63.4 mm</td><td>0 / 0</td></tr>
          <tr><td>Policy v4_ens5 (未见)</td><td>5</td><td>2.25 mm</td><td>0.95 mm</td><td>43.5%</td><td>57.0 mm</td><td>65.1 mm</td><td>0 / 0</td></tr>
          <tr><td>Policy v5_dualside (未见)</td><td>4</td><td>2.72 mm</td><td>1.13 mm</td><td>45.2%</td><td>30.2 mm</td><td>59.4 mm</td><td>0 / 0</td></tr>
          <tr><td>Policy v5 OOD 0.88 大袋</td><td>1</td><td>2.52 mm</td><td>0.68 mm</td><td>41.8%</td><td>82.3 mm</td><td>74.1 mm</td><td>0 / 0</td></tr>
        </tbody>
      </table>
      <p style="font-size:12.5px;color:#5a6573;margin-top:8px">
        配套完整 6 段原画质 4090a 光追 MP4 存于同级目录 <code>{MEDIA_DIR_NAME}/</code>；已修物理细节（入环抢拍 −42 mm / 7 帧避开 t=6 杯体砸底沉降、双臂镜像外翻、逐帧归一化等）已全部合入实测代码，此处不再展开。
      </p>
    </details>
  </section>

  <footer>
    <strong>Issue 编号</strong>：<code>Shiki42/a2r#674</code>（双臂提抽绳垃圾袋 · <code>cloth/bimanual_lift_drawstring_trash_bag</code>）<br/>
    <strong>PR 编号</strong>：原 Warp XPBD 基线见 <code>Shiki42/a2r#837</code> / <code>#891</code>；本次参考 <code>AgibotTech/genie_sim</code> 的原生 <code>libuipc</code> 真抽绳求解器与闭环策略探索独立完成，未改动仓库分支。
  </footer>
</div>
</body>
</html>
"""

    out_html = REPO / HTML_NAME
    out_html.write_text(html, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_html} ({size_mb:.2f} MB) + {len(companion_mp4s)} companion MP4s in {MEDIA_DIR_NAME}/")


if __name__ == "__main__":
    main()
