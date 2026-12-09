# 精选双臂 Demo 独立视频（2026-12-09）

集中收录三项代表性双臂操作的独立 MP4 原片（均已跳过反例/作弊案例，仅保留精选成功演示）：

## 1. 抽绳垃圾袋（`libuipc` 真四面体抽绳，2880×832 三视角 RTX 24 spp）

| 文件 | 说明 | 分辨率 | 大小 |
| --- | --- | --- | --- |
| [`trash_bag_rl_unseen_R2L_3view.mp4`](./trash-bag/trash_bag_rl_unseen_R2L_3view.mp4) | 未见闭环策略 · 标准 R→L 布局（s10004，0 穿透） | 2880×832 | 3.1 MB |
| [`trash_bag_rl_unseen_L2R_3view.mp4`](./trash-bag/trash_bag_rl_unseen_L2R_3view.mp4) | 未见闭环策略 · 左右互换 L→R 布局（s10011，0 穿透） | 2880×832 | 3.3 MB |
| [`trash_bag_rl_ood_large88_3view.mp4`](./trash-bag/trash_bag_rl_ood_large88_3view.mp4) | 零样本 OOD 0.88 大袋闭环策略（s22002） | 2880×832 | 3.3 MB |
| [`trash_bag_expert_R2L_3view.mp4`](./trash-bag/trash_bag_expert_R2L_3view.mp4) | 专家 `v18` 标准 R→L 示教 | 2880×832 | 3.1 MB |

## 2. 双臂开盒子（`bimanual_open_hinged_box` 压稳开高阻双卡扣零掀盒开盖，1920×592 三视角 RTX）

| 文件 | 说明 | 分辨率 | 大小 |
| --- | --- | --- | --- |
| [`open_hinged_box_rl_01_env0_success.mp4`](./open-hinged-box/open_hinged_box_rl_01_env0_success.mp4) | RL 策略成功回合 1（env 0，远距偏角 r=0.46 m / θ=+6°，10.5 s，快专家 2.0×） | 1920×592 | 1.7 MB |
| [`open_hinged_box_rl_02_env1_success.mp4`](./open-hinged-box/open_hinged_box_rl_02_env1_success.mp4) | RL 策略成功回合 2（env 1，正面中远距 r=0.45 m / θ=0°，10.2 s） | 1920×592 | 1.8 MB |
| [`open_hinged_box_expert_01_nominal.mp4`](./open-hinged-box/open_hinged_box_expert_01_nominal.mp4) | 专家回合 1 · 名义位姿（完整 8 阶段压盒解双扣开盖） | 1920×592 | 3.0 MB |
| [`open_hinged_box_expert_02_far_r046.mp4`](./open-hinged-box/open_hinged_box_expert_02_far_r046.mp4) | 专家回合 2 · 远距边界 r=0.46 m | 1920×592 | 3.1 MB |

## 3. 双臂锉木头（`#662 v6` 反作弊终版 · 稳木连续锉削卷起木花，1280×1072 四机位 RTX）

| 文件 | 说明 | 分辨率 | 大小 |
| --- | --- | --- | --- |
| [`file_wood_v6_rl_e0_nominal_success.mp4`](./file-wood/file_wood_v6_rl_e0_nominal_success.mp4) | v6 终版 RL 实录 e0（6.17 s，左手死压木块、右手贴木连续切削 74.1 mm 卷起完整木花） | 1280×1072 | 1.1 MB |
| [`file_wood_v6_rl_e1_yaw11deg_success.mp4`](./file-wood/file_wood_v6_rl_e1_yaw11deg_success.mp4) | v6 终版 RL 实录 e1（θ=+11° 大偏转泛化，6.27 s，连续切削 72.9 mm） | 1280×1072 | 1.2 MB |
| [`file_wood_v6_expert_nominal_success.mp4`](./file-wood/file_wood_v6_expert_nominal_success.mp4) | v6 参考专家 4 机位 RTX 示教（连续顶木 72.1 mm，木块位移 0.91 mm） | 1280×1072 | 2.1 MB |
