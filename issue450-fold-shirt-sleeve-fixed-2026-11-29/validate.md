# 验证报告：fold_shirt_sleeve

commit f37e85376a80 · 机器 /root/autodl-tmp/sleeve_validate_final_20261129/machine-youxian2.yaml · 物理 d7 · 2026-11-29 · 输出 `/root/autodl-tmp/sleeve_validate_final_20261129/val_out`

## 验收线

| 项 | 结果 | 分母 | 比例 | 线 | 判定 |
|---|---|---|---|---|---|
| 资产可移植 | 绝对引用 0，打不开 0 | 1 个 USD 层 | - | 都为 0 | **pass** |
| 碰撞与视觉一致 | 全部在线内 | 0 个资产 | - | 每个碰撞体 p95 <= 5 mm（3 mm 起提示） | **pass** |
| 全状态占地 | 全部通过 | 1 个状态 | - | 离底座 >= 0.15 m 且在 +X 半平面 | **pass** |
| 名义位置关键帧链可达 | 31/31 | 摆出的起点 | 100.0 % | 报告（推不通先不跑物理） | **pass** |
| 名义位置专家 | 60/63 | 有效起点 | 95.2 % | >= 0.90 | **pass** |
| 宽范围专家（有效起点） | 355/376 | 有效起点 | 94.4 % | >= 0.90 | **pass** |
| 宽范围提议有效率（过滤接受率） | 376/384 | 全部提案 | 97.9 % | min_valid_fraction 0.10（低于则 review） | **pass** |
| 宽范围 IK 可达率（只报告） | 384/384 | 全部提案 | 100.0 % | - | **pass** |
| Home 专家（T12） | 提案 192 → 物理有效 192 → 可行 187 → 成功 183，p95=450 steps, failed=1, timeout=3 | 物理有效且通过规格关键帧可行性过滤的 Home | 97.9 % | 成功率 ≥ 90%，未完成 ≤ 5%，成功步数 p95 ≤ 30 s | **pass** |
| 建库冒烟（每组 40） | 缺 ['aligned'] | 声明的接触前类型 | - | 每个声明的类型都能截到 | **fail** |
| 穿模筛查与随机策略基线（只报告） | 未产出 | - | - | - | **review** |
| penetration 进程退出 | penetration 退出码 1：ValueError: grouped bank instance 0 misses stage groups ['aligned'] | - | - | 退出码 0（非零时报告只写到出错之前，后面的检查没有跑） | **fail** |
| 初始化视频 | 1 段，/root/autodl-tmp/sleeve_validate_final_20261129/val_out/videos | - | - | 能生成，内容由用户判断 | **pass** |
| 完整视频 | 8 段，有效起点 8/8，成功 3，/root/autodl-tmp/sleeve_validate_final_20261129/val_out/videos | - | - | 能生成，每个实例有有效起点；内容由用户判断 | **pass** |

总判定：**fail**（pass = 全部通过；review = 需要用户决定的项；fail = 未达线）

## 各步

| 步 | 任务 | env × seed | 结果 | 墙钟 s |
|---|---|---|---|---|
| preflight | `spec:dev/fold_shirt_sleeve` | 32 × 1 | 资产可移植 pass, 碰撞与视觉一致 pass, 全状态占地 pass | 90.029 |
| keyframe_check | `spec:dev/fold_shirt_sleeve` | 32 × 1 | chain 31/31 | 40.017 |
| nominal | `spec:dev/fold_shirt_sleeve` | 64 × 1 | 60/63 valid (64 proposals) | 100.042 |
| wide | `spec:cloth/fold_shirt_sleeve` | 128 × 1,2,3 | 355/376 valid, 376/384 proposals | 430.171 |
| home | `spec:cloth/fold_shirt_sleeve` | 64 × [100003, 100004, 100005] | 提案 192 → 物理有效 192 → 可行 187 → 成功 183，p95=450 steps, failed=1, timeout=3 | 410.153 |
| heldout | `spec:cloth/fold_shirt_sleeve` | 0 × - | no held-out instances (seed-only held-out: say so in the report) | - |
| bank_smoke | `spec:cloth/fold_shirt_sleeve` | 64 × 11 | 160 entries, missing ['aligned'] | 960.385 |
| penetration | `spec:cloth/fold_shirt_sleeve` | 64 × 1 | no report | 30.007 |
| videos | `spec:cloth/fold_shirt_sleeve` | 8 × 1 | 初始化 1 段, 完整 8 段 | - |

## Home 摆位与终止

物理有效中的可行比例 97.4 %。

| 项目 | 原因 | 数量 |
|---|---|---|
| 物理拒绝 | 未落定 | 0 |
| 物理拒绝 | 落定后越界 | 0 |
| 规划拒绝 | ik | 5 |
| 可行 Home 终止 | failed/pickup_0/none | 1 |
| 可行 Home 终止 | timeout/pickup_0/none | 3 |

## 关节余量（T8，只报告）

名义位置 31 个推通的起点上，3 个关键帧里有 **1** 个离关节限位的最小余量低于 0.3 rad（docs/new-task.md T8 的数）。`keyframe_check` 仍按 `--margin 0` 判，这一节不改判定。

| 关键帧 | 最小余量 rad | 在第几个关节 | 各关节中位数里最小的 rad |
|---|---|---|---|
| hover | **0.285** | J4 | 0.286 |
| pinch | 0.426 | J4 | 0.426 |
| place | 0.343 | J6 | 0.345 |

## 宽范围放置覆盖（按 target，384 个提案）

**x** 声明 [0.35, 0.45]，成功样本覆盖 [0.38294029235839844, 0.5041947364807129]

| 区间 | 提案 | 有效 | 成功 | 有效率 | 有效成功率 |
|---|---|---|---|---|---|
| +0.350 .. +0.367 | 0 | 0 | 0 | - | - |
| +0.367 .. +0.383 | 1 | 1 | 1 | 100.0 % | 100.0 % |
| +0.383 .. +0.400 | 10 | 10 | 10 | 100.0 % | 100.0 % |
| +0.400 .. +0.417 | 41 | 41 | 39 | 100.0 % | 95.1 % |
| +0.417 .. +0.433 | 90 | 89 | 84 | 98.9 % | 94.4 % |
| +0.433 .. +0.450 | 242 | 235 | 221 | 97.1 % | 94.0 % |

**y** 声明 [-0.05, 0.05]，成功样本覆盖 [-0.12601518630981445, -0.03286027908325195]

| 区间 | 提案 | 有效 | 成功 | 有效率 | 有效成功率 |
|---|---|---|---|---|---|
| -0.050 .. -0.033 | 382 | 374 | 353 | 97.9 % | 94.4 % |
| -0.033 .. -0.017 | 2 | 2 | 2 | 100.0 % | 100.0 % |
| -0.017 .. +0.000 | 0 | 0 | 0 | - | - |
| +0.000 .. +0.017 | 0 | 0 | 0 | - | - |
| +0.017 .. +0.033 | 0 | 0 | 0 | - | - |
| +0.033 .. +0.050 | 0 | 0 | 0 | - | - |

**yaw_rad** 声明 [-0.3490658503988659, 0.3490658503988659]，成功样本覆盖 [0.0, 0.0]

| 区间 | 提案 | 有效 | 成功 | 有效率 | 有效成功率 |
|---|---|---|---|---|---|
| -0.349 .. -0.233 | 0 | 0 | 0 | - | - |
| -0.233 .. -0.116 | 0 | 0 | 0 | - | - |
| -0.116 .. +0.000 | 0 | 0 | 0 | - | - |
| +0.000 .. +0.116 | 384 | 376 | 355 | 97.9 % | 94.4 % |
| +0.116 .. +0.233 | 0 | 0 | 0 | - | - |
| +0.233 .. +0.349 | 0 | 0 | 0 | - | - |

## 放置热力图（按 target 的 x × y）

![宽范围专家按放置的成功率](wide/placement_heatmap.png)

左：有效起点里的成功率；右：提案里的有效率（过滤、门禁之后）。每格写分子/分母，灰格没有样本。网格在 `wide/placement_heatmap.json`，`python -m a2r.pipelines.policy_videos heatmap --expert fold_shirt_sleeve=/root/autodl-tmp/sleeve_validate_final_20261129/val_out` 用同一组格子画策略的成功率。只报告，不改判定。

## 实测覆盖

355 个成功起点在交互点 `destination` 的凸包占共享工作区（r 0.15–0.6 m、方位 ±90°）面积的 **1.7 %**（轮廓上界，不是密度），100 % 的成功点在共享工作区内；朝向跨度占整周的 **0 %**（对称件只需一个周期）。

被拒 8 个提案，卡得最多的位置：链外（工作区 / 门禁） 7、place 1。

## 声明的放置框（不是覆盖）

声明的放置框（底座坐标，x [0.35, 0.45]，y [-0.05, 0.05]）占共享工作区（r 0.15–0.6 m、方位 ±90°）面积的 1.9 %，朝向宽度占 11 %；框中心在共享工作区内，框面积的 0 % 落在共享工作区外。

[nominal 的失败现场与逐步动作](nominal/failures/)

[wide 的失败现场与逐步动作](wide/failures/)

[bank_smoke 的失败现场与逐步动作](bank_smoke/failures/)

## 失败分型（`tasks expert-diagnose failures`，默认阈值）

按终止原语 × 终止时贴限的关节 × 物体相对手 × 末 60 步是否在动分组。改专家前先看这里：关节贴限的组先查可达和过滤口径，手和物体都不动的组先查是否卡住或顶限位，不要先调参数（docs/expert-playbook.md 排查套路 P4）。

**nominal**：失败现场 3 个，分成 2 组。全表：[nominal/diagnose/failures.md](nominal/diagnose/failures.md)

| 结局 | 终止原语 | 关节 | 物体相对手 | 末段 | 数量 | 代表 (seed:env) |
|---|---|---|---|---|---|---|
| failed | pickup_0 | J4上限 | 物体距TCP>100mm | 物体在动 | 2 | 100003:3 |
| failed | pickup_0 | J4上限 | 物体距TCP>100mm | 手动、物体不动 | 1 | 100003:40 |

**wide**：失败现场 21 个，分成 6 组。全表：[wide/diagnose/failures.md](wide/diagnose/failures.md)

| 结局 | 终止原语 | 关节 | 物体相对手 | 末段 | 数量 | 代表 (seed:env) |
|---|---|---|---|---|---|---|
| failed | pickup_0 | J4上限 | 物体距TCP>100mm | 物体在动 | 9 | 100003:7 |
| failed | pickup_0 | 关节有余量 | 物体距TCP>100mm | 物体在动 | 5 | 100003:42 |
| timeout | pickup_0 | J4上限 | 物体距TCP>100mm | 物体在动 | 4 | 100003:72 |
| timeout | pickup_0 | J4上限 | 物体距TCP 30–100mm | 手动、物体不动 | 1 | 200006:97 |
| timeout | pickup_0 | J4上限 | 物体距TCP 30–100mm | 手和物体都不动 | 1 | 200006:76 |
| timeout | pickup_0 | J4上限 | 物体距TCP>100mm | 手动、物体不动 | 1 | 200006:118 |

**home**：失败现场 4 个，分成 4 组。全表：[home/diagnose/failures.md](home/diagnose/failures.md)

| 结局 | 终止原语 | 关节 | 物体相对手 | 末段 | 数量 | 代表 (seed:env) |
|---|---|---|---|---|---|---|
| failed | pickup_0 | J4上限 | 物体距TCP>100mm | 物体在动 | 1 | 100003:18 |
| timeout | pickup_0 | J4上限 | 物体距TCP 30–100mm | 手动、物体不动 | 1 | 100005:22 |
| timeout | pickup_0 | J4上限 | 物体距TCP>100mm | 手动、物体不动 | 1 | 100004:49 |
| timeout | pickup_0 | J4上限 | 物体距TCP>100mm | 物体在动 | 1 | 100004:23 |

## 宽范围失败分布

按阶段：`{"fail:pickup_0": 14, "timeout:pickup_0": 7}`

原语失败码：`{"none": 21}`

## 待决 / 未解决

- 没有留出实例：留出集只能换 seed，不说明泛化（build-reset-bank.md §2）。

## 下一步

- 判定为 pass 或 review 时，把 `status_proposed.yaml` 的内容合入规格的 `status:` 块，并把本报告交给用户确认专家覆盖范围（docs/new-task.md 第 8 步）；正式起点库在确认之后才建（docs/build-reset-bank.md）。
- 正式起点库用哪个采样方案见 docs/build-reset-bank.md §0；建成后登记到 `configs/reset_banks/latest.yaml`（该题的现行起点库只记在那里，规格的 `status:` 块不填 `train_bank` / `test_bank` / `reset_scheme`）。本命令的建库冒烟仍是 v1 的分组冒烟，只说明各声明类型能截到。
- 判定为 fail 时按 docs/expert-playbook.md「排查套路」处理：先做前置检查 P1–P5（含上面的失败分型），分清问题在专家里还是在边界外，再改；改后用 `tasks expert-diagnose pair` 在同一批行上对照，修完重跑本命令。
