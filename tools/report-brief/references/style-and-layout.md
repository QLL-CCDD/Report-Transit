# 省流版汇报视觉与版式速查

沿用暖白纸面研究讲义视觉语言，保持清爽、克制、高对比度与零外部网络依赖（纯系统字体回退 + 内联 CSS/JS/SVG）。

## 1. 配色与字体 Token

```css
:root {
  --paper: #F7F4EE; --card: #FFFFFF;
  --ink: #1C1B18;   --ink2: #3B3832; --muted: #6F695F;
  --line: #E4DED3;  --line2: #CEC6B8;
  --p1: #B0451E;    --p1-soft: #F5E5DC; /* 重点警示 / 双臂困难任务 / 自主探索 */
  --p2: #14706A;    --p2-soft: #DDEEEA; /* 正向成果 / RL 策略 / 提速后 */
  --p3: #3B4C9E;    --p3-soft: #E2E5F4; /* Pipeline / 架构与方法 */
  --gold: #A87A22;  --gold-soft: #F3EAD6; /* 数据采样效率 / 补充项 */
  --base: #8A8376;  --new: #14706A;     /* 柱状图：旧=灰，新=青绿 */
  --serif: "Noto Serif SC", "Source Han Serif SC", "Songti SC", "SimSun", Georgia, serif;
  --sans: "Inter", "Noto Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  --mono: "JetBrains Mono", "Cascadia Code", Consolas, ui-monospace, monospace;
}
```

## 2. 典型页面骨架（按板块复用）

### A. 顶部导航 + 总览页（3 支柱布局）
- 顶栏 `header.topbar`（sticky）：左侧标题 + 中间 4 个按钮（`总览` + 3 大核心模块）+ 右侧「全页展开」开关与日期。
- 总览页：短色线 → 1 行精炼大标题（≤26 字，防单字孤行）→ 2 句总述 → **3 张大号 KPI 数字卡**（如 `14 题` / `−70%` / `~12× / 22.6×`）→ **3 张大入口卡片**（点击直跳对应模块）。

### B. 模块 ①：任务搭建与 RL 成果（极简双视频卡片）
- 顶部 1 条结论 callout + 筛选胶囊（如 `全部 / 单臂 / 双臂困难任务`）。
- 每题 1 张卡片，左边框按难度着色（单臂 `--p2`，双臂困难 `--p1`）：
  - 顶部左：难度胶囊 + 标题 + **仅 1 句白话动作描述**；
  - 顶部右：`专家 XX%` + `RL XX%` + `提速/亮点` + `▶ 同步对比` 按钮；
  - 下方：左右等宽 2 个 `<video controls muted loop playsinline preload="metadata">`（左 `专家脚本`，右 `RL 策略`）。

### C. 模块 ②：Pipeline 与可复用能力（严格主次分层）
- 使用 2 列网格 `.mod-grid { grid-template-columns: 1fr 1fr; gap: 18px; }`：
  - **重点 ①（最重要）**：`.mod-card.full.primary` 跨整行、5px 顶色线 + 微投影，**内嵌「优化前 vs 优化后」SVG 流程对比图**（注意 SVG `<text>` 内加粗一律用 `<tspan font-weight="700">`，禁用 `<b>`）。
  - **重点 ②（次重要）**：`.mod-card.full` 跨整行，内部用 3 列 `.sub3` 展示三个核心子能力。
  - **重点 ③（再次）**：`.mod-card.full` 跨整行，下方配 4 联对比图（`object-fit: contain; background: #fff` + 点击放大灯箱）。
  - **补充 ④ & ⑤（相对次要）**：两张普通 `.mod-card` 并列在同一行左右两栏，底端视频盒加 `margin-top: auto` 保证底边齐平。

### D. 模块 ③：效率与采样优化（一表 + 两原理图 + 四柱图）
- **使用前后对比表**：5 列足够——`优化环节（大白话） | 优化前 | 优化后 | 加速比 / 节省幅度（彩色徽章） | 数据一致性`。
- **原理对照 SVG（左右并排 2 张）**：每张明确标出灰色=旧有用部分、红虚线=空转/浪费部分、青绿=优化后；留足右侧边距防文字贴边裁切。
- **单一比例尺横向柱状图（4 张并排 `.g4`）**：每张卡只放同一量纲、同一实验的两条对比柱（旧灰 vs 新青绿/蓝），数值和倍率紧跟在柱条右侧。

### E. 独立拆分专题页（如自主实验探索）
- 独立 `.html` 文件，顶部用平滑锚点导航（`① 前期探索 / ② 进一步实验 / ③ 实拍对比视频 / ④ 规律分界线`），自然纵向阅读。
- 多路对比视频区配备统一控制栏：`▶ 同步播放`、`⏸ 全部暂停`、`↺ 归零重播`、`0.5× 慢放`、`1.0× 原速`。

## 3. 常见避坑清单

| 容易踩的坑 | 正确做法 |
|---|---|
| `#tab` 打开时 sticky 顶栏挡住章节标题 | `section.pane { scroll-margin-top: 76px; }` 并在 hash 初始化后 `requestAnimationFrame(() => scrollTo({top:0, behavior:'instant'}))` |
| SVG 内写 `<b>` 导致不渲染或文字丢失 | SVG `<text>` 内一律使用 `<tspan font-weight="700" fill="...">` |
| 4 联对比图用 `object-fit: cover` 裁掉坐标标题 | 一律 `object-fit: contain; background: #fff; padding: 4px;` |
| 把分钟和小时混在同一张柱状图里 | 不同量纲拆成独立小卡，严守单一比例尺 |
| 切到别的标签页时旧页面视频还在后台播放 | 切换标签或筛选隐藏分组时遍历调用 `v.pause()` |
| 无头 Edge 与桌面已开 Edge 冲突导致不写截图 | 必传独立 `--user-data-dir=<temp_dir>` 隔离配置目录 |
