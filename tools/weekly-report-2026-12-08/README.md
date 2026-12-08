# 2026-12-04 ~ 12-08 老师汇报（省流版）远端续做说明

本目录用于维护面向导师/负责人的「省流版」阶段汇报 HTML（`weekly-report-2026-12-08.html`），所有数据、脚本、规范与一键校验工具均已托管在 `QLL-CCDD/Report-Transit` 远端仓库中，任意远程环境 `git pull` 即可无缝续做。

## 文件清单

- `weekly-report-2026-12-08.html`（仓库根目录）：当前最新生成的老师汇报页（约 70 KB，零网络依赖，外链轻量 mp4）。
- `weekly-2026-12-08-media/`（仓库根目录）：从离线单文件验收报告中无损导出的代表性专家/RL/对比实拍视频（其余直接复用仓库既有任务目录 `.mp4`）。
- `tools/weekly-report-2026-12-08/report_data.json`：结构化数据源（封面 KPI、19 道任务卡片、效率对比表、4 张柱状图与页脚备注）。
- `tools/weekly-report-2026-12-08/build_report.py`：一键生成脚本（读取 `report_data.json` 覆写根目录 `weekly-report-2026-12-08.html`）。
- `tools/report-brief/`：完整的「报告--省流版」规范（`SKILL.md`、`references/style-and-layout.md`、`references/weekly-report-2026-12-03-ref.html` 与跨平台校验脚本 `scripts/audit_report_brief.py`）。

## 远程修改与补充流程（3 条命令闭环）

1. 编辑 `tools/weekly-report-2026-12-08/report_data.json`（或如需调整板块 ② 物理引擎卡片/SVG 则编辑 `build_report.py`）；若有新视频，优先直接引用仓库里已存在的 `.mp4` 相对路径，或将轻量 mp4 导出到 `weekly-2026-12-08-media/`。
2. 重新生成并跑一键硬校验（零坏链 + 零内部黑话）：
   ```bash
   python tools/weekly-report-2026-12-08/build_report.py
   python tools/report-brief/scripts/audit_report_brief.py \
     --html weekly-report-2026-12-08.html \
     --tabs overview,tasks,physics,efficiency \
     --shot-dir /tmp/weekly-shots
   ```
3. 推送到远端（本机 Windows 自动同步工具会同步到本地桌面查看器）：
   ```bash
   git pull --rebase origin main
   git add weekly-report-2026-12-08.html weekly-2026-12-08-media tools/weekly-report-2026-12-08 README.md
   git commit -m "docs(weekly): update 2026-12-08 teacher brief report"
   git push origin main
   ```

## 待远程按需补充的在训/候选条目

- **双臂撕断保鲜膜**：已有宽域专家 94.8% + 8,000 行干净库，RL 跑完后可从 `撕断保鲜膜-2026-12-07.html` 补充专家/RL 视频与无偏通过率到 `bimanual_tasks`。
- **双臂桌面无底座瓦楞纸板折弯**：已有专家 99.1%（`折弯薄板翻边桌面纸板与折痕插件-2026-12-08.html`），RL 跑完后可更新或并列展示。
- **双臂戴好血压计袖带**：专家与 RL 跑通后可加入 `bimanual_tasks`。
- **双臂折眼镜入盒（禁抓镜片版）**：若新版本突破高通过率，可更新页脚或升格为正式卡片。
- **自主探索支线（按老师需要决定是否单独附链接）**：双臂动态平衡与力耦合基准（`bibalance-routeA-validation-wechat-2026-12-04.html`、`bimanual-routeA-paper-idea-2026-12-06.html`）及论文自动实验监控页，默认遵守「省流版」铁律与主汇报解耦。
