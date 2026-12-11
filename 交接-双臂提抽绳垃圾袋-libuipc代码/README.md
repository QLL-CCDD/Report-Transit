# #674 libuipc 真抽绳垃圾袋：探索代码归档（2026-12-11）

这是 #674 早期用 libuipc（IPC 布料，参考 AgibotTech/genie_sim）做真抽绳垃圾袋的探索代码。正式交付走的是 Warp 袋子求解器（a2r PR #837，`a2r/physics/impl/warp_drawstring_bag/`），这里的代码**没有进 a2r 仓库**，原来只放在 AutoDL 上。usc-jhy station 关闭前归档到这里，方便以后查阅或复用。

## 来源

- 原位置：`autodl-ql-2`（主）与 `autodl-ql` 的 `/root/autodl-tmp/qll/uipc_drawstring/`，Python 3.12 venv（`venv312`），`pyuipc` 用 CUDA 12.8 编译。
- `render_uipc_on_4090a.py`、`build_report.py` 是在 4090a 上渲染灰色塑料袋视频、生成报告用的脚本。
- `assets/drawstring_bag/` 只收了小于 1 MB 的文件：袋子、开口袋、桌面碰撞体、`bottle1`。`bottle2.usda`（11 MB）和 `trash_can.usda`（43 MB）来自 Genie Sim 公开资产，没有放进来，需要时从原机器或 Genie Sim 取。

## 主要文件

| 文件 | 用途 |
|---|---|
| `uipc_bimanual_bag_env.py` | 双臂 PiPER X + libuipc 袋子环境 |
| `bench_and_collect.py` | 专家采集与评测 |
| `train_uipc_policy.py` | BC |
| `train_uipc_rl*.py` | RL 尝试（AWR、ResAC 等） |
| `ik_audit_cinch*.py` | 收口姿态的 CPU IK 可达性审计 |
| `smoke_uipc_bag_v*.py` | 各版袋子的冒烟测试 |
| `px_harness/` | 运动学与核函数 |
| `*.cfg`、`run_*.sh` | 参数扫描与作业脚本 |

## 切换开关

不改代码，用环境变量切换：

- `UIPC_BAG_MATERIAL`：`cloth` 是旧的蓝色布袋（v18，默认）；`plastic_j45` 是定版的灰色 0.15 mm PE 塑料袋。
- `UIPC_EXPERT`：`v18` 或 `v19`。

## 已定结论（2026-12-09）

- 布料参数照搬 Genie Sim 时，袋子比真塑料袋重约 50 倍。
- 袋身调硬（E·t 提高）会变成硬桶，收口失败。袋子轻、弯曲刚度低才能正常收口；只把袋子变轻，收口反而会变差。
- 轻袋子主要的失败是松手时绳环挂在手指上，把袋子拖走。改法：指-绳摩擦 0.88→0.45，再配合 v19 松爪（张开 10 mm、向袋心靠 12 mm，再沿指轴退出）。12 局专家成功率从 58% 升到 83%。
- 低位水平拉绳收口（`z≤0.23`、俯仰 30°）时 IK 不可达（误差 200 mm 以上），这个方案已放弃。改专家目标前先跑 `ik_audit_cinch.py`。
- 12 局样本受 GPU 求解随机性影响大，单局结果可能翻转，只能看大致方向。
