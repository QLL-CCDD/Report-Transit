# 阶段工作汇报（省流版 · 零日期合并版）远端续做说明

本目录用于维护面向导师/负责人的「省流版」统一阶段汇报 HTML（`weekly-report-2026-12-08.html`，合并覆盖前期与近期全部成果，**页面内不显示任何日期**），按三类贡献组织：

- `overview`：**总览**（3 大 KPI + 3 大贡献入口卡）
- `tasks`：**① 任务构建**（去重后 28 道纯稀疏 RL 通关任务：18 双臂协同 + 10 单臂任务；4 道升级题合并去重；已移出非本人提交的鞋盒任务）
- `modules`：**② 模块整理**（严格 1 卡 = 1 项独立模块，总览独立置顶不编号：「求解器模块」6 项：连续水流、纯摩擦布料、抽绳布袋、表层削剥、弹性卡扣、弹塑性折痕；「通用模块」5 项：双臂框架底座、1 秒碰撞体修复、透明玻璃光追渲染、动作原语与守卫、速度分档与自动早停）
- `pipeline`：**③ 管线总结与升级**（贯通建题 → 采样 → 2 秒审库 → 高并发稳训全链路，含 10 行对比总表、4 张原理 SVG、8 张单一比例尺柱状图）

> 兼容旧锚点：`#physics` 自动跳转至 `#modules`，`#efficiency` / `#sampling` 自动跳转至 `#pipeline`。

## 文件清单

- `weekly-report-2026-12-08.html`（仓库根目录）：统一阶段汇报页（`< 100 KB`，零网络依赖，零内嵌 base64，零内部黑话，零页面日期）。
- `weekly-2026-12-08-media/`（仓库根目录）：轻量 `.mp4` 与 4 张碰撞截面 `.png`（含从历史提交 `f715f0504d` 无损找回的 23 个前期素材；已去除与 `shirt_flat_rl.mp4` 完全重复的 `shirt_wrinkle_after.mp4` 引用）。
- `tools/weekly-report-2026-12-08/report_data.json`：结构化数据源。
- `tools/weekly-report-2026-12-08/build_report.py`：一键生成脚本（读取 `report_data.json` 覆写根目录 `weekly-report-2026-12-08.html`）。
- `tools/report-brief/`：「报告--省流版」规范与跨平台校验脚本 `scripts/audit_report_brief.py`。

## 修改与校验流程（3 条命令闭环）

1. 编辑 `tools/weekly-report-2026-12-08/report_data.json`（如需调整模块 ②/③ 卡片或 SVG 则改 `build_report.py`）。
2. 重新生成并跑一键硬校验（必须 `missing=0` 且 `jargon_hits=0`）：
   ```bash
   python tools/weekly-report-2026-12-08/build_report.py
   SHOT_DIR="$(mktemp -d)"
   python tools/report-brief/scripts/audit_report_brief.py \
     --html weekly-report-2026-12-08.html \
     --tabs overview,tasks,modules,pipeline \
     --shot-dir "$SHOT_DIR"
   ```
3. 推送到远端（本地桌面自动拉取预览）：
   ```bash
   git pull --rebase origin main
   git add weekly-report-2026-12-08.html weekly-2026-12-08-media tools/weekly-report-2026-12-08 README.md
   git commit -m "docs(weekly): merge unified zero-date 28-task teacher brief report"
   git push origin main
   ```

## 可选清理（仓库内已不再引用的旧文件）

- `weekly-2026-12-08-media/shirt_wrinkle_after.mp4`（与 `shirt_flat_rl.mp4` SHA 完全相同，已合并复用）
- `weekly-2026-12-08-media/shoebox_pair_expert.mp4` / `shoebox_pair_rl.mp4`（非本人 `#605` 任务，已从汇报移出）

## 待按需补充项

- **双臂夹举无把手大箱**（`bi-lift-box`）：`bimanual10-review/` 未曾推过远端，当前为无视频数据卡；补传 2 段 `.mp4` 到 `weekly-2026-12-08-media/` 并填入 `report_data.json` 的 `v1_src`/`v2_src` 后重跑 `build_report.py` 即可自动切换为双视频同步对比卡。
- **在训/排队中任务**：双臂撕断保鲜膜（宽域专家 99.0%，RL 在训）、双臂桌面无底座瓦楞纸板折弯（专家 99.1%，10k 库排队）、双臂戴好血压计袖带（首个全流程 2/2 满贯，宽域专家调优中）、抽绳垃圾袋降抖微调（热续训排队）。
- **独立科研探索页**：`autoresearch-idea01-*`、`autoresearch-idea03-*`、`BiBalance-Bench` 等按规范保持独立 HTML，不混入主汇报。
