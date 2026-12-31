# 实验报告（2026-10-24 起，11-05 更新）

**[8B 延迟信用方案 · Fast Mask 定总额，标准化 TRACE 定回拨比例](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/README.md)** · [4B 离线复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/EVIDENCE.zh.md) · [脚本](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/inspect_share.py)

建议先关闭 B0，保留等量 Immediate 对照。4B 的 182 个窗口只用于离线诊断，新 8B 方案尚未训练。

**[一次额外前向估计证据互补 · MedPACT 双路径提案](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/FOUR_STATE.zh.md)** · [公式实现](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/four_state.py) · [算术检验](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/test_four_state.py)

保留真实下一刀，屏蔽当前回图，比较两种历史的后刀增益。仅为方法提案。

**[即时证据与延迟信用 · Fast Mask 和统一单框 TRACE](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/README.md)** · [复算脚本](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/verify.py) · [延迟读分](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/delay.csv)

本次以旧轨迹为基础，区分当前回图的证据价值与实际下一刀的标准化增益，未新增训练。

**[2026-12-25 · 视觉信用分配实验与 AUROC 总表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/README.md)**

432 题，SFT 自主生成 3,456 条路径。同题同裁数的首刀分数加入后刀信息后从 0.519 升至 0.595，单独用第二刀正增益为 0.617。

![首刀信用与同题时序](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/method/sft_latest_auc_20261225/timing.png)

[一句话、公式与判断](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/FINDINGS.zh.md) · [逐表索引](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/SOURCES.zh.md) · [实验目录](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/CATALOG.md) · [低清与 BBox 手算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/LOGP.zh.md) · [九榜 SFT](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/method/sft_latest_auc_20261225/REPORT.zh.md) · [历史协议对照](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/method/latest_auc_20261225/REPORT.zh.md) · [原始文档包](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/DOCUMENTS.zip) · [复核](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/verify.py)

**[2026-12-25 · B5 新九榜｜180 组正确率与裁图次数图解](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/REPORT.zh.md)**

五个 Step 51 检查点，各四种条件、8,548 题。B51 Full 遮旧框的 Macro 最高（62.24%），Delay Latest 遮旧框的 Micro 最高（63.32%）。Delay 在四种条件下均裁最少。新九榜含 BLINK、MMStar、ChartQA，与旧版 8,296 题分开报告。

[得分与裁数](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/summary.csv) · [分榜成绩](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/benchmarks.csv) · [配对差值](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/pairs.csv) · [敏感性分析](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/sensitivity.csv) · [复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/DATA.md)

**[2026-12-25 · B5 四组同题对照｜Qwen 与 InternVL 4B、8B SFT ＋ GLM-5.4](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/REPORT.zh.md)**

五个模型在同一批 128 题上完成 Full、Full 遮旧框、Latest、Latest 遮旧框，共 2,560 条后缀。原 16 题与补测 112 题分别列示。另附 Qwen 4B 和 8B 从原图开始的九榜 Full 记录，各 8,296 题。

[四组逐题表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/by_question.csv) · [分榜得分和裁数](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/scores.csv) · [4B Full 全量](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/qwen4b_full.csv) · [8B Full 全量](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/qwen8b_full.csv) · [复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/DATA.md)

## 2026-12-25 · B5 九榜｜Full 与 Latest

五个 Step 51 检查点各测 8,296 题。Latest 保留题图和最新一张裁图，累计输入 token 减少 12.59%，但五组均裁都增加，Macro 变化的 95% 区间均跨零。建议主评测保留 Full。

**Full → Latest**。Macro 按九榜等权，Micro 和均裁按题等权。均裁含零裁题，满五裁指用完 5 次裁图的题数。

|模型|Macro %|Micro %|均裁（次/题）|满五裁（题）|
|---|---:|---:|---:|---:|
|A51|55.91 → 55.60|53.19 → 53.19|3.721 → 3.752|3,023 → 3,290|
|B51|58.04 → 57.43|54.27 → 53.45|2.726 → 2.793|718 → 840|
|I51 · Immediate|57.44 → 57.07|53.83 → 53.03|3.137 → 3.194|1,755 → 1,979|
|D51 · Delay|57.49 → 56.67|53.91 → 53.77|2.584 → 2.628|753 → 897|
|PD51 · Positive Delay|55.86 → 56.18|52.83 → 52.52|3.417 → 3.533|2,484 → 2,997|

[对照报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/REPORT.zh.md) · [分榜热图](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/change.png) · [跑分与裁图次数](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/scores_crops.csv) · [45 组成绩](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/bench.csv) · [逐题数据与复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/REPORT.zh.md#verify)

## 2026-12-25 · Positive Delay 正式 B5 九榜

Positive Delay 答对 4,383 / 8,296 题，Micro 52.83%，Macro 55.86%，均裁 3.417。对 A51 少答对 30 题，未观察到稳定的恢复收益。

[五组得分与正反例](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/REPORT.zh.md) · [配对差值](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/contrasts.csv) · [训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/training.png) · [逐题数据与复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/REPORT.zh.md#verify)

## 2026-12-24 · Positive Evidence Gain 延迟信用

[构造、算例与对照说明](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/8cff7a310284e7c64a958c2dc73e071ad4a453ec/design/positive_delay_20261224/README.md) · [优势写入代码](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/8cff7a310284e7c64a958c2dc73e071ad4a453ec/design/positive_delay_20261224/path_credit.py) · [离线 AUROC](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/8cff7a310284e7c64a958c2dc73e071ad4a453ec/design/positive_delay_20261224/comparison_auc.csv)

本次关闭原始全对组的 B0 效率项。从第二刀起，每次正 Gold 增益的 25% 分给前刀。已从 SFT 完成 51 步单臂训练。下方固定信用实验的分数仅供历史对照。

## 2026-12-24 · 第 51 步正式 B5 评测

[构造与九榜跑分](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/3053cbeebce0492cca3302a8ab911a2d12a590a3/results/formal_b5_51_20261224/REPORT.zh.md) · [四组训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/3053cbeebce0492cca3302a8ab911a2d12a590a3/results/formal_b5_51_20261224/training.png) · [逐榜数据](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/3053cbeebce0492cca3302a8ab911a2d12a590a3/results/formal_b5_51_20261224/scores.csv)

正式 B5 九榜每组 8,296 题。A51 答对 4,413 题（Macro 55.91%），B51 答对 4,502 题（58.04%），Immediate 答对 4,466 题（57.44%），Delay 答对 4,472 题（57.49%）。

## 2026-12-24 · 固定信用在相邻两次请求间的分配

[实验日志与公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md) · [逐榜](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/benchmarks.png) · [训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/training.png) · [熵](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/entropy.png) · [本地指标](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md#local)

B0 保留。只在混合组成功轨迹首个前平后升的请求对分配一个单位的过程信用。Immediate 全给后刀，Delay 给前刀 25%、后刀 75%。两臂在九榜分别答对 4,493 和 4,478 题，Macro 57.44% 和 57.15%，均低于历史 B51 的 58.19%。本次只同步评测日志索引，未新增原图、轨迹或训练样本。

## 2026-12-19 · SG51 九榜配对结果

同一批 8,296 题，B51 → SG51 的九榜 Macro 从 58.19% 到 56.82%，Micro 从 54.32% 到 53.85%，均裁从 3.100 到 2.268。严格正确数为 4,506 和 4,467，满 11 刀的题数为 34 和 59。

两臂从同一 Qwen3-VL-4B SFT 起点训练 51 步。B51 是 GRPO 加全对组整轨 B0。SG51 再把当批策略逐刀 Gold 差分经双刀分享、同题标准化后写给 Caption 正文与 BBox 数值，所有组别均可获得局部信用。训练最多 5 刀，评测最多 11 刀。

[公式与逐题分解](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ca626fff66c5541248c952f91822e9129b7adbcc/results/signed_gold_51_20261219/REPORT.zh.md) · [九榜对比](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ca626fff66c5541248c952f91822e9129b7adbcc/results/signed_gold_51_20261219/figures/evaluation.png) · [复算说明](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ca626fff66c5541248c952f91822e9129b7adbcc/results/signed_gold_51_20261219/REPRODUCE.zh.md) · [解释限制](02_known_issues.md)

## 2026-12-18 · 逐刀 Gold 能否改变探索行为

[完整汇报](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/REPORT.zh.md) · [匿名逐题计数](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/data/panel.csv) · [分榜转对与转错](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/data/by_source.csv) · [训练及熵曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/figures/training.png) · [复算说明](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/REPRODUCE.zh.md)

同一批 1,000 题，每题每检查点采样一次，最多 11 刀。Macro 按九榜等权，平均裁图按题计算。第 8 步 SG 相对保号 FW 每题少裁 0.781 刀，正确数多 6 题，Macro 低 1.39 个百分点。第 16 步 SG 相对 B0 转对 133 题、转错 108 题，Macro 高 2.73 个百分点，均裁从 2.596 到 2.496。第 16 步两项差值的 95% 区间都跨零。

![四个检查点的千题准确率、探索长度与生成量](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/figures/evaluation.png)

一刀收尾增加，长路径仍在。相对 B0@16，SG@16 一刀轨迹从 250 增至 358，至少六刀从 80 到 81。匿名样例 P0806 与 P0188 都从六刀变成一刀，前者保持答对，后者由对转错。[结果分层与裁图成本](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/data/cost.csv) · [解释限制](02_known_issues.md)

## 2026-12-03 · 核心行为 Audit（现行）

**2026-12-03 · Conditional Continue 核心行为 Audit（现行口径）：** [构造、核心指标与同题模型实测](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/1064542c24feeb8fc1a15b40bfb44f5c5a4c93ca/results/core_behavior_testbed_20261203/REPORT.zh.md)。冻结 O3Bench 原子事实 12 家族 C/B/M/T 四态、B5、每态 n=8；以终答 pass@1/8、首轮继续请求、合法完成、零预算请求和成本计分。参考框仅构造状态。12-02 几何代理已归档，不再作为能力指标；历史原始记录不删除。API 与原生 Caption 分开协议解释。[九模型追加实测](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/1064542c24feeb8fc1a15b40bfb44f5c5a4c93ca/results/core_behavior_testbed_20261203/EXTRA_MODELS.zh.md)，终答与完成率独立。

## 2026-12-01 · 信念驱动 Conditional Continue 构造

[完整推导与独立审计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/214be817c5f7e6268a094c9ee5e07c20778277c1/personal-derivations/BELIEF_CONDITIONED_CONTINUE_20261201.zh.md)。27家族模糊/错区读出、256题树采样、源受限清晰度增量与留出宽窄规则；当前4×2使用相同首裁历史的终答兄弟差，信念摘要与Physical-LCA作为后续独立变量。

## 2026-12-01 · Gate8最终审计、权重回传与45家族本地评测

[Gate8 与本地 Table A 最终报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/82a2f6d673d98a8b91eb0fb49e1566e5934fa5c6/results/physical_route_gate8_table_a_20261201/REPORT.zh.md) · [严格 CSV](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/82a2f6d673d98a8b91eb0fb49e1566e5934fa5c6/results/physical_route_gate8_table_a_20261201/table_A.csv) · [兼容敏感性 CSV](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/82a2f6d673d98a8b91eb0fb49e1566e5934fa5c6/results/physical_route_gate8_table_a_20261201/table_A_compat_sensitivity.csv)。3份权重28.18GB无损差分5.53GB回传，42文件SHA核验；五模型本地840严格臂及840兼容结果完整。StandardGRPO兼容CCD63.16%、CAS21.05%、Strict-CAS_geo/FRR均0；Paired8 CCD31.58%、CAS15.79%。已结束的第8步保留原公式，82家族C=1.537476（SFT1.543829），无同训练长度GRPO8。

## 2026-11-30 · 个人推导与 Condition Continue 设计

[个人推导统一正文：发现、定理、公式与设计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/CORE_DERIVATIONS.zh.md) · [原始资料索引](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/INDEX.zh.md) · [Condition Continue 门控/执行设计复盘](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/CONDITION_CONTINUE_RETROSPECTIVE_20261130.zh.md)。含全部31项经典对象、同前缀门控/执行分解、G07控制变量的补偿条件、G03/WLU与两项实验的接口对照、物理图源和候选改进核查表。原报告、独立审查、历史分歧均保留；没有启动新训练。

## 2026-11-30 · Condition Continue / Behavior Testbeds

[两个实验设计及公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/condition_continue_two_experiments_20261130/EXPERIMENTS.zh.md)。Exp1已完成51步训练及B11 8296题，Micro53.13%、Macro56.64%、4.950裁/题；标准GRPO53.87%、57.80%、4.248裁/题。Exp2 Paired Continue 独立从4K SFT起步，当前第1步warmup已完成（LR=0），第8步闸门及B11结果待测。第一批256根组、173候选、110有效异窗、21自然独胜/15辅助独胜/74平、3,805改写token。

[LOO固定51步复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md)：普通同轮Δ中心化→LOO绝对优势量+15.00%，25,240,564/49,303,982 token幅值改变，0符号变化；3,861,329 token相对stock正负反转来自完整Δ及中心化。无LOO-only独立训练，不归因B11差值。

[Behavior Testbed v1–v5 数据及冻结状态](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/behavior_testbeds_20261130/REPORT.zh.md)：150家族600臂、Hard-Zoom30家族120臂、v2/v3/v4开发数据已归档；最新v5共148候选（SEU43/Dual50/Fallback55），4K SFT固定参考完成151条件；Dual18、Fallback4通过数值资格。SEU参考及正式冻结待完成。受控开发面板与自然B11不可混算。


## 2026-11-30 · Shadow Commit LOO-PBRS：Formal B11

[公式、运行代码与机制边界](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/METHOD.zh.md) · [51步训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/TRAINING.zh.md) · [全部4B/8B Formal B11 对照](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。

| B11 条件 | 正确/8296 | Micro | Macro | 实际裁图/题 |
|---|---:|---:|---:|---:|
| 4K SFT | 4108 | 49.52% | 51.62% | 2.683 |
| 标准 GRPO | 4469 | 53.87% | 57.80% | 4.248 |
| Shadow Commit LOO-PBRS | 4408 | 53.13% | 56.64% | 4.950 |

同题相对标准 GRPO：825 改对、886 改错，净−61；Micro−0.74pp、Macro−1.16pp，平均裁图+0.702。全部为同一冻结 8,296 题真实 B11，不混用 B5。训练端自然轨迹及额外探针成本另列，不称已改善观察决策。报告及图表均链接到设计库固定版本；无新增公开原图、题号或轨迹。


**快速混合 B11 已完成四组：** [独立报告及服务器聚合统计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d4eb75e4e53c081e3cac42bf7ebb26ee6a177bbe/results/4b_history_20261128/QUICK_MIXED_B11.zh.md)。严格 Micro 54.04/53.33/54.46/52.75%，Macro 58.17/56.69/58.08/56.34%，平均裁图3.92/3.98/4.93/5.02；保留 B5 原数值。真实 B11 占比约30.91/28.09/43.01/45.02%，不作统一预算效果结论。

**B4/B1 观察×终答对照：** [联合样本库](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b50e8908675e1cb75caf0bea43656b2b10d58fbe/results/4b_history_20261128/B4_B1_BEHAVIOR_REGISTRY.zh.md)；140道多区诊断题与正例、887题去重主库，原始完整题型切片和8,158道单图行为切片同时保留。TreeBench 405源图SHA完整核对，官方框局部覆盖与正确/错误的四格计数逐模型报告。

**跨基准故障诊断：** [CrossBench-100](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/0a336450501661efb6cdda13bb353d8cf88e44db/results/4b_history_20261128/CROSSBENCH_GAP.zh.md)。8,158道单原图题中1,937道五模型同题全错；从中筛100道多区域证据任务，五模型既有B5各0/100。100题为结果条件筛选，不能当作总体成绩；94题主集、59题计数/算术子集。

## 2026-11-28 · 4B 历史实验、SFT 和 13K 分源

[全量历史曲线与数值日志](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/REPORT.zh.md) · [每个具体设计与运行](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/DESIGNS.zh.md) · [分源 ZwZ2/MME/VisualProbe 曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/source_13k_zwz2.png)。

当前 SFT 为 4K 轨迹（ZwZ2 2,160、MME 1,840），13K RL 池为 ZwZ2 9,100、MME 2,000、VP 1,900；旧池和旧呈现口径单列。固定九项 B5 8,296 题：SFT 49.05% / 2.386 裁，冻结视觉标准 GRPO 54.12% / 3.316，B4 v5 53.53% / 3.394，CoordFull 54.01% / 3.648。TreeOPO 第 51 步训练和九项 B5 评测均已完成，52.48% / 3.657 裁；[名义叶同题训练审计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/tree_nominal_matched.png)不等于下游评测。

[设计谱系与 Recover](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/METHODS_AND_RECOVERY.zh.md) · [0–5 裁次数、协议词 locate/re_examine/fallback/commit/abstain、HOLD/REVISE 与逐轮行为](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/B5_BEHAVIOR.zh.md)。五模型同键 41,480 条轨迹，385 个分片。首裁后第二轮各模型 re_examine 比例 SFT 55.92%、GRPO 63.20%、B4 v5 72.28%、CoordFull 76.22%、TreeOPO 87.20%；fallback 分别 6.76%、16.26%、5.10%、5.31%、2.71%。这些是声明频率而非实际恢复成功；快速混合 B11 已单列；Formal B11 待核验。


## max2 · GRPO + 终点式 S v2（2026-11-05）

无SFT改动，A-SFT Qwen3-VL-4B；rl4k4096题，n8、32步、seed42、lr1e-6、max_grad_norm1。奖励`V·(Y+0.1·m·S)`后标准整组GRPO归一，S使用导师psi v2 max。相对GRPO+A，同时改变psi公式及索引口径（L1可判3077题，旧L2为3014题），不称单变量消融。运行身份为完整max2，不是早停max。

| 条件 | 正确/2208 | 准确率 | 首裁/条 | 后续裁图/条 | 处理token/条 |
|---|---:|---:|---:|---:|---:|
| max2（新） | 1404 | 63.59% | .9986 | 2.5417 | 14726.9891 |
| GRPO | 1411 | 63.90% | .9565 | .9488 | 8125.3800 |
| GRPO+A | 1421 | 64.36% | .9982 | 3.0217 | 18033.9316 |
| A+B | 1429 | 64.72% | .9968 | 1.4072 | 10047.4081 |
| DAPO | **1465** | **66.35%** | .9900 | 1.1024 | 8929.8478 |
| strat | 1399 | 63.36% | .9932 | 1.4796 | 10792.7595 |

粗体为准确率列最优；成本列不标最优。

max2对GRPO：共同对1125、仅max2对279、仅GRPO对286、共同错518，净−7；差−0.3170pp，按题95%区间[−2.5362,1.9022]。对DAPO：1172/232/293/511，净−61，差−2.7627pp，区间[−4.9819,−0.5435]。552题整体重采样10000次，非多训练seed。max2与GRPO、GRPO+A、A+B、strat的区间均含0，记未分辨；不作原因解释。max2分源正确数：MME-RealWorld889/1356、MMMU-Pro51/156、V*383/448、WorldBench81/248。

两例按完成前冻结规则抽取，为同题不同采样；case1 max2答案对，但所引视图未含官方目标框，不记有效找到目标；case2 max2错、GRPO第二裁包含目标后答对。全18个方法视图已打开拼图，关键3视图另单独看；本地实现hash与远端不同，不声称远端逐像素重放。公开不放题面、原图、uid。训练355行含Step0 dev；32个step计时43355.981s、双卡×计时24.0866561111GPU·小时，包含step内验证/保存，不是全run账单。

**与GRPO的差距拆分**（同键uid+sample_idx；描述性计数，不作因果归因）：按GRPO在同键上的裁图数分档，0次96条净+2、1次1024条净−13、2次574条净−7、3–4次398条净+3、5次以上116条净+8；分源净差MME−12、V*+5、WorldBench−2、MMMU-Pro+2。GRPO只裁1次的1024条，max2只有8条；max2裁5次以上541条，GRPO116条。缺答案max2 28、GRPO 19。[聚合数据](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/grpo_gap.json)·[脚本](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/grpo_gap.py)·[psi参考实现](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/psi_v2.py)（与训练代码2000/2000逐数值一致）。

![max2与GRPO的差距拆分](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/max2_vs_grpo_gap.png)

[三部分报告、分源/四格/区间及公开复算包](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/REPORT.zh.md)

![含max2的E1 family](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/family_e1.png)
![首裁、后续裁图及token](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/direct_e1_cost.png)
![训练诊断](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/max2_training_diagnostics.png)

## strat · 同结果层中心化过程advantage（2026-11-05）

无SFT改动；A-SFT / Qwen3-VL-4B，rl4k 4096题，n=8、32步、seed42、lr1e-6。奖励仍为V·Y，advantage为stock GRPO加0.1倍同题、同二值训练结果、可评分层内中心化S；不足两条或不可评分时加项为0。S使用导师psi v2；该项广播到全部有效response token。GRPO+A使用psi v1且改奖励，不是只差advantage位置的单变量消融。

| 条件 | 正确/2208 | E1 | 裁图/条 | 处理token/条 |
|---|---:|---:|---:|---:|
| strat | 1399 | 63.36% | 2.473 | 10792.76 |
| GRPO | 1411 | 63.90% | 1.905 | 8125.38 |
| GRPO+A | 1421 | 64.36% | 4.020 | 18033.93 |
| DAPO | 1465 | 66.35% | 2.092 | 8929.85 |

strat对GRPO：共同对1147、仅strat对252、仅GRPO对264、共同错545，净差−12。按题bootstrap95%区间：对GRPO −0.54 [−2.63,+1.49]pp；对GRPO+A −1.00 [−3.04,+1.09]pp；对DAPO −2.99 [−5.03,−1.04]pp。552题各四次整体重采样10,000次，不是多训练seed。DAPO过滤补采，采样预算不相等。

训练生成32768条，处理232486038 token；记录步时9.3229小时，双卡×步时18.6458 GPU·小时（不含初始化/合并/E1）。E1 exit0、2208唯一键，四条件同键GT/source及固定header设置/数据代码SHA核对无差异。原训练退出码及每rank完整optimizer事件未取得。

[完整三部分报告、分源四格及复算包](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/REPORT.zh.md) · [逐图记录与边界](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/CASE_REVIEW.zh.md)

![含strat的E1 family](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/family_e1.png)
![Reward family](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/family_01_reward.png)
![采样surprisal family，非全词表熵](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/family_03_entropy.png)
![Policy diff family](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/family_04_ppo_kl.png)


## DTPO · 固定训练终点与成本

DTPO 在固定 E1 上答对 1,447/2,208，DAPO 为 1,465/2,208。DTPO 独对 225 条，DAPO 独对 243 条；平均每条处理 token 分别为 15,579 与 8,930。训练开发集只在 0、25、32 步验证。下图涵盖九个有逐步记录的条件，橙点是开发验证；各方法采样供给及实际计算量不同。[三部分报告、全条件取舍图和可复算表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2c1f051db18ea629b3ad7f5c08fc1df432a54d09/results/dtpo_e1_20261103/RESULTS.zh.md) · [逐图实例与限制](02_known_issues.md)

![九组训练与开发验证曲线](https://raw.githubusercontent.com/CrepuscularIRIS/vlm-rl-signal-design/2c1f051db18ea629b3ad7f5c08fc1df432a54d09/results/dtpo_e1_20261103/training_curves.png)

## SAPO-VLM（2026-11-02）

SAPO-VLM 固定第 32 步在 552 题 × 4 条轨迹上答对 1,274 条（57.70%），历史 DAPO 答对 1,465 条（66.35%）。SAPO 每条生成 171 个 token，DAPO 为 287 个。 [分源数据、曲线与逐图核对](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/sapo_vlm_20261102/REPORT.md)。

## PO最终32步结果（2026-10-31）

两组已从完整step20恢复至32步并exit0；最终开发验证SP .6209、CA .5995，**不是E1**。固定最终32步E1各552题×4，原评分器与池/协议hash核验通过：SP 1410/2208=.6386，CA 1445/2208=.6544，对照DAPO 1465/2208=.6635。相对DAPO，SP新增214/失去269，CA新增223/失去243；不作因果归因。E1不是独立盲测，等步数不是等计算。

[最终报告与多源/裁图分层](../logs/po_final32_20261031/REPORT.md) · [24条逐图审查](../logs/po_final32_20261031/audit_findings.jsonl) · [验收与SHA](../logs/po_final32_20261031/PROVENANCE.json)。四来源各三题×两组已审24条，原14条训练审查独立；病理与部分小目标保留未判定。全部4416条模型轨迹已脱敏导出到同目录PO-SP-32/PO-CA-32.jsonl.gz。原图与题面不公开。

![七方法训练与开发验证曲线](../logs/po_final32_20261031/algorithm_comparison.png)

![固定E1性能与成本](../logs/po_final32_20261031/performance_cost.png)

明确观察包括：裁图排除目标却仍引用、声称读到不存在的数字、货架/人物身份转移，以及为匹配选项更换算式。也有UNCLEAR拒答实例，依既定评分计0。定向样本不外推发生率；不能由E1错答反推训练advantage或梯度。下一步仍需用户讨论具体瓶颈，不自动新建模。

本页写主线、发现（计数）、配置、正在进行的实验和统计结果，不写原因解释；发现背后的完整计数见 [docs/02](02_known_issues.md) 第一部分。还没弄清的地方写成问题，放在 §6。代码层面的已知问题与修复状态见 [docs/02](02_known_issues.md)。之前的全部报告已归档到 [docs/archive/](archive/README.md)。

## 1. 任务

导师的目标（10-18 原话）：
- “希望一个 Base model 最少要具备这些最基础的行为，而且是自主的”；
- “在这个基础上，模型可以达到最佳的 tradeoff between performance and efficiency”。

做法：
- **SFT**：在 Qwen3-VL-4B 上，用我们构造的“短证据 caption + 真实裁图”轨迹训练。
- **RL**：在 SFT 之后用 GRPO 系列方法训练。

### 1.1 主线（2026-10-26 整理）

论文结构按导师三次会议（09-13、10-10、10-24）给出的顺序：**问题发现 → 数据 / benchmark（SFT 语料）→ 方法**。

| 部分 | 内容 | 导师原话（会议日期） |
|---|---|---|
| 问题 | 多步视觉推理中，模型写出的观测、推理与图像证据不一致；最强的模型也有 | “视觉观测和文本输出是完全不对等的”“即使你用最强大的模型也是会出现这种问题”（09-13）；统称“视觉观测的幻觉”（10-24） |
| 期望行为 | 模型自主决定何时看、看哪里、落空后怎么办；不确定时回看或重来；证据够了就停 | “他应该知道他什么时候应该看”（09-13）；“最基础的行为，而且是自主的”（10-18 飞书） |
| 数据 / benchmark | 从 V*、HR-Bench、MME-RealWorld、TreeBench、O3Bench、VisualProbe 取题；SFT 语料教行为，在现有 4,040 条基础上少量加强，不大改 | 09-27、10-24 |
| 方法 | RL 阶段给出更有效的学习信号（信用分配 / 过程监督，从 advantage 入手），要简单；优化器选哪个不重要 | “更有效的信号，这是主线”（10-24） |

用户 10-25 / 10-26 的安排：
- 主线问题：降低视觉观测的幻觉；方法：更简单、更有效的 RL 信号。
- 先在 4B 上用现有 4,040 条 SFT 跑完 baseline（§4）；补强后的轨迹留到 7B 阶段（Qwen3-VL-8B、Qwen2.5-VL-7B）。模型规模、轨迹、RL 方法不同时更换。
- 弃权 / 选项 E 的用法不单列，用错按答错计；图表 / OCR 题的选项与 gold 冲突不处理，不改 gold。
- 待向导师确认（§6）：幻觉放在主线还是支线；效率（trade-off）的位置；对象 / 行列绑定错误是否单独计量。
- 导师 10-26 回复（§7）：观测与推理一致属于视觉观测幻觉；回看 / 恢复与决策预算由信用分配 + 过程监督解决；成本收益是最终目标；先把 RL 训出来。

### 1.2 已发现的问题（轨迹审查，2026-10-26）

两组材料：
- **强模型**：Astra、Argon、Sol、GLM、Grok、Gemini 等教师模型轨迹的逐图审查，已审 1,245 条（其中 1,049 条来自 MME-RealWorld）。
- **弱模型**：obsbench 935 题（V* 191、TreeBench 399、O3Bench 345）上，Qwen3-VL-4B 各检查点按同一 caption 协议生成的轨迹（§5.3）。全量做结构统计；逐图审查 12 题 × 3 个检查点 = 36 条，题目是有意挑选的，比例不能外推。

两侧都有实例的问题类别（只记录类别重合，没有发生率）：

| 类别 | 强模型实例 | 弱模型实例（题号） |
|---|---|---|
| 对象 / 行列绑定错误 | 错列读数；195 条轨迹带绑定标签 | SFT：o3bench_319、o3bench_229、treebench_253 |
| 读对数值后，终答迁就选项 | Argon 2 例 | SFT：o3bench_229 |
| 局部纠正后，后续推理没有跟着改 | Gemini 1 例（纠正后又引入无依据的说法） | 无 SFT + GRPO：o3bench_229；SFT：o3bench_000 |
| 答对，但所引视图不支持过程 | score=1 而判为 BAD 的 4 例 | SFT：o3bench_319、vs_075、vs_178；无 SFT：treebench_373 |
| fallback 后答对，但证据链不成立 | 动作纠正被计为事实纠正 1 例 | SFT：o3bench_114（8 次裁图） |
| 证据已够仍继续裁 / 重复裁 | 首次覆盖后继续裁 23 / 105 | 无 SFT + GRPO：treebench_373；无 SFT：8 次裁回整图 |

### 1.3 发现了什么（2026-10-26，计数，细节见 docs/02 §一）

- **答对不一定来自看图**（Astra，主池 934 题；[02 §1.3](02_known_issues.md#13-答对是否来自看图astra主池)）
  - 只给题面和选项、不给图，三次全对的有 335 题（36%）。
  - 不裁图就答对的 655 题里，263 题只给文字也三次全对。
  - 把整张图换成别的题的图后，仍作答的 222 题中，52 题的答案等于原题 gold。
- **裁图的作用集中在部分题上**（[02 §1.4](02_known_issues.md#14-什么时候需要裁图astra正常-vs-禁止裁图)）
  - 准确率：允许裁图 86.4%，禁止裁图 81.6%。
  - 只有允许裁图才答对的 57 题，其中 34 题在 O3Bench。
  - 按原图长边分层，禁止裁图的准确率从 85%（1024–2048 px）降到 75%（≥8192 px）；允许裁图时，≥8192 px 的 28 题答对 27 题。
- **送进模型的是缩略图**（[02 §1.5](02_known_issues.md#15-输入尺度)）
  - 整图长边集中在约 1,700 px；送入尺寸与原图之比的中位数 0.76。
  - Astra 的 297 次裁图中，296 次直接从原图裁。
- **强模型的错误集中在推理类题型**（[02 §1.7](02_known_issues.md#17-题型与场景)）
  - TreeBench 的 Comparison、Perspective Transform、Ordering 三类，Astra 合计错 61 题；这三类允许裁图 / 禁止裁图分别答对 24 / 26、61 / 57、40 / 40。
  - MME-RealWorld 中，三个教师模型在 OCR、图表子类的准确率为 88–95%，在监控、自动驾驶子类为 26–58%。
- **多步与回看：Astra 和 SFT 的差别**（[02 §1.6](02_known_issues.md#16-多步与回看astra-vs-sft)）
  - Astra 不管裁几次，准确率都在 85–90%。SFT 裁 1 次时 66%，裁 4 次以上时 23%。
  - 裁图 ≥2 次的轨迹中，引用更早裁图的比例：Astra 64 / 69，SFT 89 / 205。
- **4B 各检查点在 caption 协议下的表现**（§5.3、[02 §1.2](02_known_issues.md#12-4b-各检查点的-caption-协议轨迹)）
  - 无 SFT 的 893 / 935 条终止为协议违规；768 条含无效框，其中 756 条首个无效框落在 0–1000 范围内。
  - SFT 后协议违规为 0。
  - SFT + GRPO 答对 454 / 930（第 36 步）、450 / 933（第 47 步）；第 47 步 934 / 935 题至少裁图 1 次。
  - 答案式模型在该协议下只输出 `<answer>`，全部记为协议违规。
- **强、弱模型都出现的过程问题类别**：见 §1.2。只有类别重合，没有发生率。
- **强 / 教师模型的失败卡**（定向审查；[02 §1.10](02_known_issues.md#110-强--教师模型失败卡定向审查2026-10-26)）
  - 本轮新审 362 条：Astra 200、Gemini-4-Argon 12、Gemini-3.8-Flash 150。
  - 87 条有确认的失败或运行异常：32 条只有工具 / 执行层（L0）问题，55 条涉及取景、读取、绑定或推导（L1–L4）；162 条未见确认事件，113 条无法判定。
  - 有确认事件、但终答得分为 1 的有 20 条。例如 Astra o3bench_005 先把 75 读成 175，补看后改正。
  - 归纳成 24 张失败卡（L0 工具执行 → L6 停止 / 成本）。在 8 道同题强弱对照中，SFT 有错行绑定（EBIT 当 EBITDA）、对象错绑、所引视图不支持结论；对应的 Astra 轨迹在同一核对点上读取一致。
  - 样本经过挑选，比例不是错误率。
- **用户 10-26 的口径**：工具坐标 / 协议的改正可以提高分数，但不作为“多模态推理改善”的证据。和主线对应的是：依据新图纠正明确的事实、对象绑定保持一致、结论随证据更新。

### 1.4 还在做的实验

- 4B baseline 矩阵：§4；导师四类 baseline 的对应与完成情况见 §7.4。第 3、4 类的 4k × 8 训练（5 组）与第 32 步 E1 已于 10-29 完成（§5.1、§5.2）。
- 4B 各检查点在 obsbench 935 题上的 caption 协议轨迹：§5.3。已完成 8 个检查点（含 SFT + GRPO 第 47 步）。
- 强模型轨迹审查：失败卡定向审查已完成（新审 362 条，连续两批无新增后停止）。原暂停队列剩 1,027 条；弱模型剩 2,769 条未逐图。SFT 新增 0 条，gold 未改。

## 2. 设置

### 2.1 交互协议（caption v5.1）

每一步的格式：

```text
<think>
Step N | re_examine
[observation_k] 已看到的候选还缺一个区分条件，下一个视图检查它。
</think>
<grounding>{"bbox_2d":[x1,y1,x2,y2],"source":"observation_k"}</grounding>
```

- 动作只有两种：`<grounding>` 裁图，或 `<answer>X</answer>` 终答。
- 裁图框是相对于某个已有视图的 [0,1] 坐标。环境回到原图全分辨率重新裁取，并把新视图返回给模型。
- 最多裁图 8 次。
- 越界或倒置的框会被拒绝，这条轨迹以非法动作结束。
- 定义见 [`code/reference/caption_v51.py`](../code/reference/caption_v51.py)。

### 2.2 SFT

- 库 A 共 4,040 条轨迹（V2.2，多个教师模型生成，经过逐图审核），可在[网页目录](https://CrepuscularIRIS.github.io/vlm-caption-trajectories/)查看。
- SFT 使用其中 3,983 题，共 6,953 个监督轮，训练 2 个 epoch，得到 **SFT** 模型。
- 答案式 SFT：同样的题和图，监督目标只有最终答案。

### 2.3 RL（标准 GRPO）

| 项 | 值 |
|---|---|
| 题池 | 6,016 题：MME-RealWorld 4,577，WorldBench 790，MMMU-Pro 649（与 SFT 不重合，见下） |
| 每步 | 128 题 × 16 条 rollout |
| 每步更新 | 4 次（mini-batch 32 题） |
| 学习率 | 1e-6，warmup 5%，之后恒定 |
| clip | .2 / .3 |
| max_grad_norm | 1.0 |
| KL / 动态采样 | 不开 / 不开 |
| 温度 | .7 |
| 奖励 | 答对 1，答错 0 |
| caption 训练的序列预算 | 每轮 640 token，总响应 7,168 token（含工具回执） |
| 无工具训练的序列预算 | 响应 4,096 token |
| 图像上限 | 589,824 像素 |
| seed | 42（单 seed） |
| 硬件 | 每组 2 张 RTX PRO 6000 96GB |

**训练长度：RL 题池每道题过一遍，不重复。**
- 步数 = 题池大小 ÷ 每步题数 = 6,016 ÷ 128 = **47 步**。
- 题池取 6,016 = 47 × 128：EasyR1 会丢掉最后不满一批的题（`drop_last=True`），取整后这一遍不丢题。
- 第 25 步和最后一步各验证一次（440 道验证题），并保存完整 checkpoint。
- 启动参数：`trainer.total_epochs=1`（不设 `max_steps`），warmup 是 47 步的 5%。

**题池构建**（[`pool6k.py`](../pipeline/grpo/scripts/pool6k.py)，重叠检查 [`sft_overlap.py`](../pipeline/grpo/scripts/sft_overlap.py)）：
- 候选：v51 训练池去掉 V*、E1（uid / 图片路径 / 16×16 均值哈希）和 v51 验证集，余 13,074 题。
- 去掉与 SFT 数据（3,983 题 / 4,040 条轨迹）任一项相同的题：题面、题面加选项、原图 16×16 均值哈希（同一张图问不同问题也去掉）。去掉 1,610 题。
- 旧 2k 题池中剩下的 1,867 题全部保留，其余按 seed 42 的顺序补足到 6,016 题，同一图像哈希只取一题。
- 与 SFT 的重叠（同一脚本统计）：

| 数据 | 题数 | 题面相同 | 题面加选项相同 | 原图哈希相同 |
|---|---:|---:|---:|---:|
| 6k 题池（本次训练） | 6,016 | 0 | 0 | 0 |
| 8k 题池（10-24 13:53 的两组，已停） | 8,000 | 0 | 0 | 961 |
| 验证集（训练中每次验证用） | 440 | 0 | 0 | 18 |

每步时间和配置见 §2.4。

### 2.4 训练时间与配置（还没确定合理的配置）

**每步的实测量**（SFT + GRPO 冒烟，2 张卡）：

| 第几步 | rollout | 旧策略 log-prob | 更新（4 次） | 奖励 | 合计（不含保存） |
|---|---:|---:|---:|---:|---:|
| 1 | 509 s | 181 s | 616 s | 14 s | 1,320 s |
| 2 | 422 s | 178 s | 611 s | 14 s | 1,225 s |

第 1 步共 2,048 条轨迹（128 题 × 16 条）：
- 处理 token 合计 8.79M，生成 token 合计 0.29M；
- 每条轨迹平均裁图 0.72 次。

旧配置（每步 12 题 × 16 条 = 192 条轨迹，2 张卡）每步约 140 秒。

**时间**（实测每步时间，来自 10-24 的 8k 两组；一遍 = 47 步，另有验证和保存）：

| | SFT + GRPO（带裁图） | 无 SFT + GRPO（无工具） |
|---|---:|---:|
| 每步（实测中位数） | 20.6 分钟（1,239 s） | 11.8 分钟（707 s） |
| 一遍（47 步） | 约 16.7 小时 | 约 9.7 小时 |

**部署**：每组 2 张卡，两组同时跑。目前每组的 2 张卡都在 rollout（vLLM）和训练（FSDP）之间轮流使用。

**决定训练开销的设置**（[`grpo_v51fix.sh`](../pipeline/grpo/scripts/grpo_v51fix.sh)，加上一遍的覆盖参数）：

```bash
data.train_files=.../grpo_caption_v51_6k/train.parquet   # 6,016 题的题池
data.rollout_batch_size=128                               # 每步 128 题
worker.rollout.n=16                                       # 每题 16 条 rollout
worker.actor.global_batch_size=32                         # mini-batch 32 题 → 每步 4 次更新
data.max_response_length=7168                             # 多轮总响应预算（含工具回执）
worker.actor.micro_batch_size_per_device_for_update=2
worker.actor.micro_batch_size_per_device_for_experience=4
worker.rollout.gpu_memory_utilization=0.45                # vLLM 与训练共用显存
trainer.n_gpus_per_node=2
trainer.total_epochs=1 trainer.max_steps=null             # 题池过一遍：6016 // 128 = 47 步
trainer.val_freq=25 trainer.save_freq=25
```

**导师 10-24 的回复（此后作为通用 RL 配置）：**

> 训练时间主要是和我们在RL阶段投入的样本数对齐，所以取决于这个设定。假设我们现在rl 2k samples，按现在的设定其实150+ step就已经把每道题都过了一遍。不同于sft阶段，假设sft训练2epoch就是把相同的训练样本重复过两遍，rl阶段通常不需要重复去过题库。那么这种情况下只要你的rl steps能够覆盖所有rl samples，就算跑完了一个周期。你可以把rl samples样本量提上去，然后可以算一下所需要的steps，只需要跑满就可以了，不用重复刷。另外2 * 2的配置是合理的，一组双卡然后里面一张做rollout一张做反向传播，这个是没问题的。

题池大小：先选 8k（10-24 13:53 启动），同日改为 6k（17:58 启动），并要求与 SFT 数据完全不重合。

### 2.4.1 4k × 8 正式配置（10-28 起；第 3、4 类训练）

6k × 16 的 SFT + GRPO 一组约 29.5 小时（含续跑），用户 10-28 要求压到约 12 小时，改用下面的配置重跑第 3、4 类。没有列出的设置与 §2.3 相同（学习率、clip、grad norm、无 KL、温度、0/1 奖励、序列预算、图像上限、单 seed）。

| 项 | 值 |
|---|---|
| 题池 | 4,096 题，原图文件 sha256 互不相同：MME-RealWorld 2,987、WorldBench 610、MMMU-Pro 499。由 6k 题池（6,016 题，原图 sha256 唯一 5,330）按原图 sha256 去重后抽取（random_state 20261028）；去重按文件字节，没有做感知哈希 |
| 每步 | 128 题 × **8** 条 rollout；mini-batch 32 题，每步 4 次更新 |
| 步数 | **32 步** = 4,096 ÷ 128，题池过一遍（`trainer.max_steps=32`） |
| 验证 | 第 0 / 25 / 32 步，422 题 |
| 保存 | 每 5 步，保留 2 个；最终合并第 32 步 HF 权重 |
| 部署 | 两组同时跑，每组 2 张卡（GPU0,1 一组，GPU2,3 一组） |
| 内存 / 吞吐（只改工程实现） | 多模态输入按“原图 + 已执行裁图框”在训练时重建（lazy）；每个视图的预处理结果缓存 16 GB；16 个预取线程；rollout 每次生成 32 题；update micro batch 2、experience micro batch 4（DAPO 的 update micro batch 为 1） |
| 覆盖记录 | 每步把进入更新的题号、组统计（全对 / 全错 / 混合）、非零 advantage 的 token 占比写入 `updates.jsonl`（[`update_ledger.py`](../pipeline/grpo/v52m_c/update_ledger.py)） |

各组只差算法设置（启动参数见 [`logs/k8_20261028/common.sh`](../logs/k8_20261028/common.sh)）：

| 组 | 起点 | 算法设置 |
|---|---|---|
| SFT + GRPO | SFT | 与 §2.3 相同 |
| SFT + DAPO | SFT | `online_filtering`（组内正确率 .01–.99 之外的组丢弃，凑满 128 组）、clip .2 / .28、token 平均；没有 overlong 惩罚 |
| SFT + GSPO | SFT | `loss_type=gspo`、序列平均、clip .0003 / .0004；序列平均模式下外层按序列数加权（[`easyr1_patches.py`](../pipeline/grpo/v52m_c/easyr1_patches.py)） |
| SFT + GiGPO | SFT | episode advantage（GRPO）+ 1.0 × step advantage；step 组按（题、已返回视图数、已执行框、裁图数、轮次）完全相同分组，mean/std 归一，单成员组 step advantage 记 0，γ = 1（[`gigpo.py`](../pipeline/grpo/gigpo/gigpo.py)） |
| 无 SFT + GRPO | Qwen3-VL-4B-Instruct | 与 §2.3 相同 |

### 2.5 评测

- **E1**：552 题（440 道分层验证题 + 112 道 V* 留出题），每题采样 4 次，T = .7。
- **预算**：上下文 32,768，累计生成 8,192 token，每轮可以用完剩余预算。
- **评分**：所有条件用同一个脚本。答案取最后一个 `<answer>X</answer>`（`\boxed{}` 和 “answer is X” 作为备选）。截断或出错计为错误。
- **成本**：
  - 首裁率：至少裁过一次的轨迹比例；
  - 后续裁图：每题 max(裁图数 − 1, 0)；
  - 每题处理 token：每轮完整输入（包括重复的历史和图像 token）加生成，累计。
- **数据身份**：
  - 6k 题池含 433 道 MMMU-Pro 官方 test 来源题（8k 题池为 700 道）；
  - SFT 的训练数据含官方 V*（191 题）中的 67 题；
  - E1 的 112 道 V* 与这 67 题不重合。

## 3. 代码

| 路径 | 内容 |
|---|---|
| [`pipeline/grpo/v51fix/`](../pipeline/grpo/v51fix/) | RL：多轮裁图 rollout、裁图环境、奖励、逐轨迹成本记录 |
| [`pipeline/grpo/scripts/grpo_v51fix.sh`](../pipeline/grpo/scripts/grpo_v51fix.sh) | caption GRPO 启动脚本（§2.3 的参数） |
| [`pipeline/grpo/scripts/grpo_v51fix_notool.sh`](../pipeline/grpo/scripts/grpo_v51fix_notool.sh) | 无工具 GRPO 启动脚本 |
| [`pipeline/grpo/easyr1_602a128_local.diff`](../pipeline/grpo/easyr1_602a128_local.diff) | 对 EasyR1 的本地改动 |
| [`pipeline/eval/baselines/eval_base.py`](../pipeline/eval/baselines/eval_base.py) | 原模型评测：不带工具 / 原生 zoom 工具 |
| [`pipeline/eval/baselines/eval_caption.py`](../pipeline/eval/baselines/eval_caption.py) | caption 协议评测 |
| [`pipeline/eval/baselines/eval_minio3.py`](../pipeline/eval/baselines/eval_minio3.py) | Mini-o3-7B 原生工具接口适配（`<grounding>` 相对坐标，裁原图不放大），E1 预算 |
| [`pipeline/eval/baselines/eval_deepeyes.py`](../pipeline/eval/baselines/eval_deepeyes.py) | DeepEyes-7B 原生工具接口适配（`image_zoom_in_tool` 绝对像素坐标），E1 预算 |
| [`pipeline/eval/baselines/summarize.py`](../pipeline/eval/baselines/summarize.py) | 统一评分与成本统计 |
| [`pipeline/grpo/v52m_c/`](../pipeline/grpo/v52m_c/) | 4k × 8 训练（GRPO / DAPO / GSPO）：lazy 多模态、视图缓存、预取、更新记录、EasyR1 补丁 |
| [`pipeline/grpo/gigpo/`](../pipeline/grpo/gigpo/) | 4k × 8 GiGPO：同上 + step advantage（`gigpo.py`） |
| [`pipeline/grpo/scripts/grpo_v52m_c.sh`](../pipeline/grpo/scripts/grpo_v52m_c.sh)、[`grpo_gigpo.sh`](../pipeline/grpo/scripts/grpo_gigpo.sh) | 4k × 8 启动脚本；排程 [`logs/k8_20261028/`](../logs/k8_20261028/) |
| [`pipeline/eval/baselines/export_e1_rollouts.py`](../pipeline/eval/baselines/export_e1_rollouts.py) | E1 轨迹导出为公开 rollout 文件（[`trajectories/e1_rollouts/`](../trajectories/e1_rollouts/)） |
| [`pipeline/grpo/plot_curves_k8.py`](../pipeline/grpo/plot_curves_k8.py) | 4k × 8 训练曲线 |

### 关键代码（节选）

奖励：只看唯一一个 `<answer>` 是否等于标准答案（[`reward_caption.py`](../pipeline/grpo/v51fix/reward_caption.py)）：

```python
def _norm_answer(text):
    matches = _ANS.findall(text)            # <answer>...</answer>
    if len(matches) != 1:                   # 轨迹在第一个答案处结束；多个答案算无效
        return None
    answer = matches[0].strip().upper()
    return answer if _LETTER.fullmatch(answer) else None   # A–J

def score_one(data_source, solution_str, ground_truth, extra_info=None):
    gold = str(ground_truth).strip().upper()
    return float(bool(_LETTER.fullmatch(gold)) and _norm_answer(solution_str) == gold)
```

裁图框检查：不合法的框直接拒绝，不做截断或夹边（[`caption_env.py`](../pipeline/grpo/v51fix/caption_env.py)）：

```python
def valid_bbox(b):
    x0, y0, x1, y1 = (float(v) for v in b)
    return 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0
```

训练步数（EasyR1 的计算，`ray_trainer.py`；训练 dataloader 设置 `drop_last=True`）：

```python
# 不设 max_steps 时
self.training_steps = len(train_dataloader) * config.trainer.total_epochs   # 6016 // 128 * 1 = 47
```

## 4. 正在进行的实验

| 名称 | 条件 | GPU | 状态 |
|---|---|---|---|
| 无 SFT（无工具） | 原模型，不带工具的 prompt | — | **完成** |
| 无 SFT（原生 zoom） | 原模型 + 原生 zoom 工具 | — | **完成** |
| 无 SFT | 原模型 zero-shot + caption 协议 | — | **完成** |
| SFT | 原模型 + caption 轨迹 SFT（4,040 条） | — | **完成** |
| 答案式 SFT | 答案式 SFT | — | **完成** |
| 答案式 SFT + GRPO（旧） | 答案式 SFT + GRPO（旧训练第 160 步 checkpoint） | — | **完成**（旧规模：每步 12 题，160 步） |
| 答案式 SFT + GRPO | 答案式 SFT + 答案式协议 GRPO，6k 题池一遍 | 2, 3 | **训练完成**（10-25 20:45 – 10-26 07:09，47 步，含多次续跑）；第 47 步 E1 评测**完成**（§5.1，ID 答案式 SFT + GRPO） |
| 无 SFT + GRPO（无工具） | 原模型 + GRPO，无工具 | 2, 3 | **训练完成**（10-24 17:58 – 10-25 01:52，6k 题池一遍 47 步，见 §5.2）；第 47 步 E1 评测**完成**（§5.1） |
| SFT + GRPO | SFT 模型 + GRPO（caption 协议），6k 题池一遍 | 0, 1 | **训练完成**（`b4_6k_r3`，10-26 07:11 起单独从第 16 步续跑，10-27 04:37 存到第 47 步，见 §5.2）；第 47 步 E1 评测**完成**（§5.1），obsbench 轨迹**完成**（§5.3） |
| 无 SFT + GRPO | 原模型直接 GRPO（caption 协议），6k 题池一遍 | 2, 3 | **训练完成**（10-25 04:45 – 20:32，47 步，含 2 次续跑）；第 47 步 E1 评测**完成**（§5.1） |
| AdaptVision / CounterCredit | AdaptVision / CounterCredit（同底座适配） | — | 未开始 |
| Mini-o3-7B | Mini-o3-7B-v1（原生工具接口＋E1采样/预算适配） | — | **完成**（§5.1） |
| DeepEyes-7B | DeepEyes-7B（原生工具接口＋E1采样/预算适配） | — | **完成**（§5.1） |
| 无 SFT（直接作答） | 原模型，只要求直接给选项 | — | **完成**（10-27，§5.1） |
| SFT（CoT） / SFT（直接作答） / SFT（原生 zoom） | SFT 模型换三种提示 | — | **完成**（10-27，§5.1） |
| SFT + GRPO（4k×8） | SFT + GRPO，4k 题池一遍 32 步，n = 8 | 2, 3 | **完成**（10-28 13:52 – 20:50）；E1 **完成** |
| SFT + DAPO（4k×8） | 同上，DAPO | 0, 1 | **完成**（10-28 13:52 – 10-29 01:17）；E1 **完成** |
| SFT + GSPO（4k×8） | 同上，GSPO | 2, 3 | **完成**（10-28 20:50 – 10-29 05:14）；E1 **完成** |
| SFT + GiGPO（4k×8） | 同上，GiGPO | 0, 1 | **完成**（10-29 01:17 – 08:43）；E1 **完成** |
| 无 SFT + GRPO（4k×8） | 原模型 + GRPO，caption 协议 | 2, 3 | **完成**（10-29 05:14 – 08:43）；E1 **完成** |
| DAPO / GSPO 追加训练 | 从32步完整恢复，按用户要求停止 | 0,1 / 2,3 | **已停止；40步完整checkpoint的E1已完成**，见§5.1.1 |
| GiGPO 续训计划 | — | — | 用户取消，未启动 |
| GRPO 96步重训计划 | — | — | 用户取消，未启动；warm-start探索已停止 |
| 4B 各检查点轨迹 | 4B 各检查点在 obsbench 935 题上的 caption 协议轨迹（与 Astra 同协议） | 2, 3 | 8 个检查点**完成**（§5.3） |

## 5. 结果

### 三类基础baseline展示（2026-10-31整理已有结果）

第一、二类已于此前完成，本次只重新分组展示，无新增推理。每行552题×4，失败保留分母。

| 类别 | 模型 / 提示或训练 | 条件 | 正确/2208 | E1 |
|---|---|---|---:|---:|
| I | Base / direct answer | B0-ans | 904 | 40.94% |
| I | Base / CoT | B0 | 1152 | 52.17% |
| I | Base / 原生zoom工具提示 | B1 | 1300 | 58.88% |
| II | A-SFT / direct answer | B3-ans | 853 | 38.63% |
| II | A-SFT / CoT | B3-cot | 1188 | 53.80% |
| II | A-SFT / 原生zoom工具提示 | B3-zoom | 710 | 32.16% |
| III | A-SFT + 标准GRPO，outcome-only | K-GRPO | 1411 | 63.90% |
| III | Base + 标准GRPO，outcome-only | K-base | 12 | 0.54% |

第三类这两行均为4k×8、step32、caption v5.1。历史6k×16/step47的SFT+GRPO为66.03%，Base+GRPO caption为0.77%，Base+GRPO无工具为59.60%，不可省略预算和接口后合成同一行。A-SFT使用原caption提示另为56.70%，不是表中的原生zoom提示。

原生zoom通过模型chat template生成工具文本，由本地runner解析执行，没有调用API function-calling接口；工具schema仍采用`type: function`，不称无schema纯文本提示。E1不是独立盲测。

[设计仓库完整说明、图表、精确分母与四数据集结果](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/baseline_classes_20261031/REPORT.md)。

用户已停止DAPO-LOO两组（完整24/28步），保留checkpoint与日志，不再派发其E1。下一阶段转Reward；尚无新Reward实验结果。

### 5.1 E1（552 题 × 4 次采样 = 2,208 条轨迹）

| 条件 | 准确率 | 有 `<answer>` 标签 | 首裁率 | 后续裁图 / 题 | 处理 token / 题 | 生成 token / 题 | 截断率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 无 SFT（无工具） | .5217 | .9534 | 0 | 0 | 1,464 | 810 | .0466 |
| 无 SFT（原生 zoom） | .5888 | .9348 | .9873 | .7097 | 4,288 | 395 | .0127 |
| 无 SFT | .0068 | .0149 | .0145 | .0747 | 2,386 | 105 | .0005 |
| SFT | .5670 | .9805 | .5725 | .4216 | 5,015 | 170 | .0014 |
| 答案式 SFT | .4515 | .9995 | 0 | 0 | 1,880 | 11 | 0 |
| 答案式 SFT + GRPO（旧） | .4792 | 1.0000 | 0 | 0 | 1,880 | 11 | 0 |
| 无 SFT + GRPO（无工具） | .5960 | .9932 | 0 | 0 | 1,113 | 459 | .0068 |
| Mini-o3-7B | .6395 | .9398 | .8927 | 1.8107 | 17,280 | 680 | .0059 |
| DeepEyes-7B | .5589 | .9035 | .8483 | .0041 | 13,800 | 3,292 | .1051 |
| 无 SFT + GRPO | .0077 | .0172 | .0226 | .1250 | 2,668 | 109 | .0000 |
| 答案式 SFT + GRPO | .5041 | 1.0000 | 0 | 0 | 1,880 | 11 | .0000 |
| SFT + GRPO | .6603 | .9946 | .9982 | 1.3827 | 9,925 | 307 | .0014 |
| 无 SFT（直接作答） | .4094 | .7717 | 0 | 0 | 686 | 42 | .0036 |
| SFT（CoT） | .5380 | .9710 | 0 | 0 | 1,041 | 387 | .0236 |
| SFT（直接作答） | .3863 | .7015 | 0 | 0 | 723 | 79 | .0059 |
| SFT（原生 zoom） | .3216 | .4592 | .9995 | 4.5648 | 14,956 | 454 | .0023 |
| SFT + GRPO（4k×8） | .6390 | .9914 | .9565 | .9488 | 8,125 | 261 | .0009 |
| SFT + DAPO（4k×8） | .6635 | .9905 | .9900 | 1.1024 | 8,930 | 287 | .0023 |
| SFT + GSPO（4k×8） | .6395 | .9855 | .9869 | 1.2763 | 9,756 | 278 | .0009 |
| SFT + GiGPO（4k×8） | .6209 | .9887 | .9955 | 1.0027 | 8,506 | 275 | .0018 |
| 无 SFT + GRPO（4k×8） | .0054 | .0149 | .0172 | .0978 | 2,502 | 108 | .0005 |

- 10-27 新增：无 SFT（直接作答）、SFT（直接作答）的提示为 `Answer with the option letter directly, in the form <answer>X</answer>.`；SFT（CoT）用与“无 SFT（无工具）”相同的 “Think step by step …” 提示；SFT（原生 zoom）用与“无 SFT（原生 zoom）”相同的工具声明。
- 10-29 新增：带“（4k×8）”的五行是 §2.4.1 配置第 32 步的模型，按 caption 协议评测。不带“（4k×8）”的 SFT + GRPO、无 SFT + GRPO 是 6k × 16 第 47 步，题池、每题 rollout 数、步数都不同。
- 每条 rollout 的原文（不含题目和图像）：[`trajectories/e1_rollouts/`](../trajectories/e1_rollouts/)。

答案式 SFT、答案式 SFT + GRPO（旧）使用答案式协议评测（工具可用，2,208 条轨迹中裁图次数均为 0）。

![E1 trade-off](../media/baselines_v52_20261024/tradeoff_E1.png)

图中是上表二十一个条件。答案式 SFT + GRPO（旧）为旧规模训练（每步 12 题，第 160 步）；答案式 SFT + GRPO 为 6k 题池一遍（47 步）的最后一个 checkpoint，同样按答案式协议评测，2,208 条轨迹中裁图次数为 0。无 SFT + GRPO 为 6k 题池一遍（47 步）的最后一个 checkpoint，按 caption 协议评测（与 无 SFT 相同）。无 SFT + GRPO（无工具） 为 6k 题池一遍（47 步）的最后一个 checkpoint，使用 无工具 的不带工具 prompt 评测。Mini-o3-7B 为 Mini-o3-7B-v1（Qwen2.5-VL-7B 底座），按原生工具接口加E1预算适配评测，图像输入上限 2,000,000 像素（我们的条件为 589,824 像素），每题最多 12 张图；2,208 条轨迹中 115 条因达到 12 张图上限结束，0 条工具调用报错。DeepEyes-7B 为 DeepEyes-7B（Qwen2.5-VL-7B 底座），基于官方 `eval_vstar.py` 工具接口适配评测（原图不缩放输入，裁图用绝对像素坐标）；2,208 条轨迹中 230 条截断、2 条工具调用出错、2 条超出上下文。官方代码没有 `</tool_call>` 停止词，我们也没有加；截断的轨迹中可见 `</tool_call>` 之后继续生成、重复工具调用 JSON 直到用完 8,192 生成预算的情况。汇总数据：[`logs/baselines_v52_20261024/summary.json`](../logs/baselines_v52_20261024/summary.json)，作图脚本：[`plot_tradeoff.py`](../pipeline/eval/baselines/plot_tradeoff.py)。

按来源统计的准确率：

| 条件 | MME-RealWorld | MMMU-Pro | V* | WorldBench |
|---|---:|---:|---:|---:|
| 无 SFT（无工具） | .5273 | .3397 | .6741 | .3306 |
| 无 SFT（原生 zoom） | .6084 | .3077 | .7902 | .2944 |
| 无 SFT | .0044 | .0449 | .0045 | .0000 |
| SFT | .5708 | .2885 | .8125 | .2782 |
| 答案式 SFT | .4683 | .2885 | .5156 | .3468 |
| 答案式 SFT + GRPO（旧） | .5125 | .2564 | .5692 | .2742 |
| 无 SFT + GRPO（无工具） | .6364 | .4103 | .6920 | .3185 |
| Mini-o3-7B | .6364 | .3462 | .9085 | .3548 |
| DeepEyes-7B | .5678 | .2500 | .7746 | .3145 |
| 无 SFT + GRPO | .0059 | .0385 | .0067 | .0000 |
| 答案式 SFT + GRPO | .5280 | .2372 | .6295 | .3145 |
| SFT + GRPO | .6991 | .3077 | .8504 | .3266 |
| 无 SFT（直接作答） | .3872 | .2692 | .5491 | .3669 |
| SFT（CoT） | .5553 | .3462 | .6853 | .2984 |
| SFT（直接作答） | .3953 | .2821 | .4531 | .2823 |
| SFT（原生 zoom） | .3046 | .1603 | .4933 | .2056 |
| SFT + GRPO（4k×8） | .6645 | .3141 | .8438 | .3347 |
| SFT + DAPO（4k×8） | .6881 | .3526 | .8728 | .3468 |
| SFT + GSPO（4k×8） | .6622 | .3397 | .8348 | .3508 |
| SFT + GiGPO（4k×8） | .6342 | .2949 | .8304 | .3750 |
| 无 SFT + GRPO（4k×8） | .0044 | .0321 | .0022 | .0000 |

按执行裁图数的准确率（脚本 [`acc_by_crops.py`](../pipeline/eval/baselines/acc_by_crops.py)，数据 [`logs/acc_by_crops.json`](../logs/acc_by_crops.json)；裁图 ≥5 合并，括号内条数；无工具条件全部 0 裁，见主表）：

| 条件 | 0 裁 | 1 裁 | 2 裁 | 3 裁 | 4 裁 | 5+ 裁 |
|---|---:|---:|---:|---:|---:|---:|
| SFT | .469 (944) | .734 (767) | .523 (304) | .505 (95) | .429 (42) | .375 (56) |
| SFT + GRPO（6k） | .500 (4) | .856 (689) | .630 (721) | .544 (417) | .522 (182) | .462 (195) |
| SFT + GRPO（4k×8） | .531 (96) | .772 (1,024) | .559 (574) | .477 (287) | .522 (111) | .457 (116) |
| SFT + DAPO（4k×8） | .591 (22) | .806 (1,024) | .570 (563) | .500 (310) | .565 (124) | .491 (165) |
| SFT + GSPO（4k×8） | .414 (29) | .790 (1,001) | .544 (522) | .515 (272) | .573 (143) | .427 (241) |
| SFT + GiGPO（4k×8） | .500 (10) | .747 (1,145) | .506 (545) | .492 (246) | .474 (114) | .405 (148) |
| SFT（原生 zoom） | .000 (1) | .874 (87) | .765 (469) | .588 (255) | .579 (107) | .049 (1,289) |
| 无 SFT（原生 zoom） | .071 (28) | .705 (1,282) | .476 (550) | .470 (185) | .287 (87) | .263 (76) |
| Mini-o3-7B | .658 (237) | .803 (646) | .715 (586) | .578 (251) | .497 (145) | .294 (343) |
| DeepEyes-7B | .248 (335) | .615 (1,864) | .556 (9) | — | — | — |

上表只描述实际样本的分层分布；不同裁图档位的题目与路径不同，不能用它识别额外裁图的因果收益。23条件的精确裁数分子/分母见[统一CSV](../logs/stopped40_20261029/accuracy_by_exact_crops.csv)。

无 SFT（caption 协议）的 2,208 条轨迹按最后一轮分类：

| 最后一轮 | 条数 |
|---|---:|
| 裁图请求，但 bbox 不在 [0,1] 内，被拒绝（例如 `[355,122,595,152]`） | 1,021 |
| 既没有裁图动作也没有 `<answer>` 标签 | 830 |
| `<answer>` 终答 | 357 |

### 5.1.1 停止续训后的补评与统一导出（10-29）

原21条件保持不变；增加2个40步检查点，共**23条件、50,784条评测轨迹**，每条件552题×4次采样。统一使用原`summarize.py`，不是直接对各文件不同口径的`ok`求平均。原始轨迹与服务器逐文件SHA一致；新导出另附[来源哈希](../logs/stopped40_20261029/PROVENANCE.json)。

| 条件 | E1准确率 | 首裁 / 题 | 后续裁图 / 题 | 处理token / 题 | 相比同方法32步 |
|---|---:|---:|---:|---:|---:|
| DAPO 40步 | .6513 | .9986 | 1.3351 | 9,942.9 | −1.22pp（32步 .6635） |
| GSPO 40步 | .6531 | .9968 | 2.2405 | 14,371.0 | +1.36pp（32步 .6395） |

40步是追加预算探索，不代替32步同预算baseline；差值是点估计，没有据此宣称显著提升/下降。E1曾参与开发，不能称独立盲测。两组生成分别约32.4、31.8分钟；包含CPU合并、加载、并行生成和退出的整个评测控制器约35.7分钟，这两个口径不能相加。

- [23条件总表](../logs/stopped40_20261029/RESULTS.zh.md) / [JSON](../logs/stopped40_20261029/summary_all.json)。
- [精确裁图数×准确率CSV](../logs/stopped40_20261029/accuracy_by_exact_crops.csv)：各档同时保留正确数、条数与准确率，空档不计0；工具失败未执行的请求不计成功裁图。
- [全量轨迹](../trajectories/e1_rollouts/README.md)：助手原文、框、终答和成本，沿用公开脱敏规则，不发布题面与图片。
- [逐图复核](../data/review_k8_20261029/README.md)：两批34条记录出现、去重30条轨迹；其中最新14条为2题×7检查点的同题对照。定向抽检，不能外推全库错误率。

![23条件准确率与成本](../logs/stopped40_20261029/tradeoff_all.png)

### 5.1.2 逐图观察

具体证据见[复核包](../data/review_k8_20261029/README.md)和[已知问题补充](02_known_issues.md#10-29-补充同题轨迹复核)。出现了列/系列绑定错误、无图像依据的视图描述、看见目标后离开再返回、终答正确但引用视图不含目标、颜色与选项映射错误；工具协议失败单列。这些是病例观察，不写成训练机制或全局发生率。

### 5.2 训练

#### 5.2.1 4k × 8 五组（§2.4.1，10-28 – 10-29）

| 组 | GPU | 时间（北京） | 时长 | 验证 第 0 / 25 / 32 步 | 进入更新的不同题 / 4,096 | 组统计合计（全对 / 全错 / 混合） | 非零 advantage token 占比（32 步均值） |
|---|---|---|---:|---|---|---|---:|
| SFT + GRPO | 2, 3 | 10-28 13:52 – 20:50 | 7.0 h | .533 / .576 / .602 | 4,096，各 1 次 | 1,298 / 489 / 2,309 | .639 |
| SFT + DAPO | 0, 1 | 10-28 13:52 – 10-29 01:17 | 11.4 h | .533 / .595 / .637 | 2,648（1,447 题 2 次；1,448 题生成后全被过滤，没有进入更新） | 每步 128 组都是混合组 | 1.000 |
| SFT + GSPO | 2, 3 | 10-28 20:50 – 10-29 05:14 | 8.4 h | .533 / .600 / .621 | 4,096，各 1 次 | 1,296 / 492 / 2,308 | .647 |
| SFT + GiGPO | 0, 1 | 10-29 01:17 – 08:43 | 7.4 h | .533 / .576 / .555 | 4,096，各 1 次 | 1,248 / 515 / 2,333 | .642 |
| 无 SFT + GRPO | 2, 3 | 10-29 05:14 – 08:43 | 3.5 h | .000 / .000 / .000 | 4,096，各 1 次 | 0 / 4,096 / 0 | 0 |

- 时长含验证与保存；5 组都是 32 步正常结束（exit 0），没有续跑。
- DAPO：32 步共生成 246 次（每次 32 题 × 8 条），即 7,872 个题组次，题池 4,096 题每题生成 1–2 次；生成 token 15,635,092，处理 token 478,822,888。
- GiGPO 的 step 分组：第 1 步非根组 725 个，其中多成员 1 个；第 32 步非根组 1,929 个，其中多成员 8 个，step advantage 非零 571 轮（共 2,962 轮）。根节点（第 1 轮）128 组都是多成员。
- 逐步数据：[`logs/k8_20261028/curves_k8.json`](../logs/k8_20261028/curves_k8.json)；每步进入更新的题号与组统计：[`logs/k8_20261028/updates/`](../logs/k8_20261028/updates/)。
- 32步为4,096题的一次名义遍历；DAPO动态补采的生成题组次数另计，不能称精确一次遍历。是否覆盖题库与是否收敛是不同问题，本轮按导师要求保留一次遍历的同预算结果。
- **10-29用户要求立即停止续训，已执行**。最终日志完整记录DAPO到45步、GSPO到46步（停止前旧快照只读到45步）；两组最后完整可恢复checkpoint均为40步，之后的更新没有保存。只评测已保存的40步，结果见§5.1.1。不再派发64/80/96步，GiGPO续训和fresh GRPO队列取消。Base+GRPO低分如实保留，不为提高其结果改变baseline设置。
- **grad_norm 与 max_grad_norm**：k8 五组实测 4.7–40（Base 组恒 0），32 步全部高于当前配置 `max_grad_norm=1.0`（[`grpo_v52m_c.sh`](../pipeline/grpo/scripts/grpo_v52m_c.sh)）。旧 v51 系列脚本（每步 12 题，含答案式 SFT + GRPO 旧 160 步）为 0.1；导师 10-28（lark/Conversation.md）提到的 0.1 与旧脚本一致、与 6k×16 / 4k×8 的 1.0 不一致。k8 的 grad_norm 高于两个取值，每步都会被裁剪；本次追加训练沿用 1.0。

![4k x 8 training curves](../media/train_curves/train_curves_k8.png)

“crops / trajectory” 统计每步生成的全部 rollout（DAPO 包括之后被过滤掉的组）。“train accuracy” 是 EasyR1 日志里的 `reward/accuracy`。

6k × 16 四组的曲线（10-27 画，数据 [`logs/grpo/curves_6k.json`](../logs/grpo/curves_6k.json)；空缺是续跑时丢失的日志段）：

![6k x 16 training curves](../media/train_curves/train_curves_6k.png)

新增停止续训曲线（虚线为额外预算，竖线为32步预算边界；末段来自完整日志，缺测不补值）：

![训练与开发验证曲线](../logs/stopped40_20261029/training_curves.png)

[曲线数值](../logs/stopped40_20261029/curves_continuation.json) / [来源SHA](../logs/stopped40_20261029/curves_provenance.json)。训练、开发验证与E1分开；图中response length包含工具回执，不能当纯生成token。仅40步有本次可评测checkpoint，曲线45/46步不代表保存了这些模型。

#### 5.2.2 无 SFT + GRPO（caption 协议）的核对（10-29）

用户问：SFT + GRPO 与无 SFT + GRPO 是不是搞错了，无 SFT 为什么约 .005。核对结果：

- **模型身份**：E1 header 中，无 SFT（4k×8）的模型路径是该组 `global_step_32` 合并的权重；无 SFT 是 Qwen3-VL-4B-Instruct 原模型；SFT + GRPO（4k×8）是 SFT 起点那一组的 `global_step_32`。
- **权重**：无 SFT + GRPO（4k×8）第 32 步的合并权重与 Qwen3-VL-4B-Instruct 逐张量比较，713 个共同张量的最大差值为 0（合并权重多 1 个张量名）。
- **训练奖励**：32 步共 4,096 组全部是全错组，非零 advantage token 占比每步为 0；训练日志中能完整解析的 `[caption]` 行合计 22,495 条轨迹，`terminal_answers` 0，`invalid` 22,477。
- **奖励规则**：caption 协议下，任一轮 `check_step` 报错，轨迹即以 `invalid` 结束，奖励文本置空，记 0 分（`caption_contracts.py`，`caption_terminal != "answer"` 时 `text = ""`）。4k × 8 与 6k 的 `reward_caption.py` sha256 相同，协议模块相同。
- **E1 中的格式**：

| 条件 | 准确率 | 有 `<answer>` | 最后一轮 answer / grounding / 两者都不是 | 每条轨迹都有的 check_errors | 按训练奖励规则判对 |
|---|---:|---:|---|---|---:|
| 无 SFT | .0068 | 357 / 2,208 | 357 / 1,021 / 830 | `think_blocks=0`、`missing_header`、`empty_caption`（2,208 / 2,208） | 0 / 2,208 |
| 无 SFT + GRPO（4k×8） | .0054 | 357 / 2,208 | 357 / 1,036 / 815 | 同上（2,208 / 2,208） | 0 / 2,208 |
| 无 SFT + GRPO（6k，第 47 步） | .0077 | 362 / 2,208 | 362 / 1,044 / 802 | 同上（2,208 / 2,208） | 0 / 2,208 |
| SFT + GRPO（4k×8） | .6390 | 2,206 / 2,208 | 2,206 / 0 / 2 | 2 条 | 1,409 / 2,208 |

- 无 SFT + GRPO（4k×8）的 357 条 `<answer>` 中，260 条内容为 `UNCLEAR`。
- 同一模型在“直接作答”“CoT”“原生 zoom”提示下的 E1 为 .4094、.5217、.5888（§5.1）。

#### 5.2.3 6k × 16（10-24 – 10-27）

| 组 | GPU | 开始时间 | 步数 | 每步时间 | 预计完成 |
|---|---|---|---:|---:|---|
| 无 SFT + GRPO（无工具） | 2, 3 | 10-24 17:58 | 47 | 588 秒（均值） | 10-25 01:52 完成 |
| SFT + GRPO | 0, 1 | 10-24 17:58 | 完成 6 步后退出 | 约 21 分钟 | — |

验证准确率（440 道验证题，`accuracy_reward`）：

| 组 | 第 0 步 | 第 25 步 | 第 47 步 |
|---|---:|---:|---:|
| 无 SFT + GRPO（无工具） | .470 | .557 | .564 |
| SFT + GRPO（`b4_6k`，440 题） | .502 | — | — |
| SFT + GRPO（`b4_6k_m1` / `b4_6k_r3`，422 题） | .533 | .595 | .623 |
| 无 SFT + GRPO（`b5_6k`，422 题） | .000 | .000 | .000 |
| 答案式 SFT + GRPO（`h2_6k`，422 题） | .448 | .500 | .474 |

- SFT + GRPO 在 20:39 第 7 步的 update_actor 中退出：`torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 6.41 GiB. GPU 0 ... 6.21 GiB is free ... this process has 88.73 GiB memory in use`。没有 checkpoint（第一次保存在第 25 步）。是否重启、配置是否改动待定。

- 时间均为北京时间。预计完成时间 = 每步时间 × 47，再加上验证和保存；实际以训练日志为准。
- 之前按“到收敛为止”启动的两组（12:50 / 13:18）已在导师 10-24 回复后停止，没有使用它们的结果。
- 8k 题池的两组（13:53 启动）在 17:57 停止（SFT + GRPO 完成 10 步，无 SFT + GRPO（无工具） 完成 21 步），没有使用它们的结果。
- SFT + GRPO 启动记录（只改工程设置；题池、奖励、学习率、步数、rollout 数、batch 不变）：
  1. `b4_6k`（10-24 17:58）：第 7 步 update_actor 中 `torch.OutOfMemoryError`，见上。
  2. `b4_6k_m1`（10-25 02:08，update micro batch 2 → 1）：完成 11 步后，第 12 步 compute_log_probs 中 Ray worker 退出（`ActorDiedError`，exit type `SYSTEM_ERROR`，worker stderr 中没有 Python 报错），没有 checkpoint。
  3. `b4_6k_r3`（10-25 07:27）：另把 experience micro batch 4 → 2，每 5 步保存一次完整 checkpoint，异常退出后用同一输出目录续跑（EasyR1 `find_last_checkpoint`）。
     - 第 0 次运行在第 9 步 update_actor 中退出（`ray.exceptions.ActorUnavailableError: ... RpcError: RPC error: Socket closed rpc_code: 14`），11:17 从 `global_step_5` 续跑（日志 `Load from checkpoint: .../global_step_5`，载入 model / optimizer / extra_state）。
     - 第 1 次续跑又在第 9 步退出（`_make_batch_data` 中 `ActorUnavailableError`，rank 0 worker 的 stderr 没有报错）。两组训练共用的容器 cgroup：`memory.high` 470,298,918,912 B，`memory.max` 472,446,402,560 B；14:10 时 `memory.current` 462,295,064,576 B（其中文件缓存 252 GB），`memory.events` 中 high 计数 4,854,887、oom_kill 0。（更正：此处之前误把 `memory.high` 的值写成了 `memory.peak`，该容器没有 `memory.peak` 文件。）13:13 起改为每 2 步保存一次，从 `global_step_5` 继续。
     - 13:59 第 7 步 compute_log_probs 中 `ActorDiedError` 退出，14:01 从 `global_step_6` 续跑。14:12 起服务器上每 5 分钟对 checkpoint 文件执行 `posix_fadvise(DONTNEED)`（只清页缓存，文件不动），记录在 `memory_evict.log`；第一次执行后 `memory.current` 468 GB → 332 GB。
     - 14:47 各进程常驻内存：SFT + GRPO 约 201 GB、无 SFT + GRPO 约 191 GB，共享内存 86 GB；14:43 `memory.current` 470 GB。14:49 起改为一次只跑一组训练（只改调度）：无 SFT + GRPO 先跑完，再单独跑 SFT + GRPO（从 `global_step_6` 续跑），然后 答案式 SFT + GRPO（旧）。
     - 16:31 起按用户要求恢复两组并行。21:39–21:40 SFT + GRPO（第 13 步）与答案式 SFT + GRPO（第 5 步）的日志中出现 `ray.exceptions.OutOfMemoryError: 1 worker(s) were killed due to the node running low on memory ... 420.95GB used / 440.00GB limit (0.956701)`（此前各次退出的日志中只有 `ActorUnavailableError` / `ActorDiedError`）；两组分别从第 12、4 步续跑，页缓存清理改为每 60 秒一次。
     - 10-26 04:38：SFT + GRPO 连续 3 次（attempt 36–38）在存到第 18 步之前被 Ray 内存监控杀掉；SFT + GRPO 暂停在 `global_step_16`，等答案式 SFT + GRPO（旧） 训练结束后单独续跑（只改调度）。
- 无 SFT + GRPO 在第 35 步 `_make_batch_data` 中退出（`ActorUnavailableError`，与 SFT + GRPO 相同），最后 checkpoint 为第 25 步；10-25 13:43 从 `global_step_25` 续跑，改为每 2 步保存、异常退出后自动续跑。答案式 SFT + GRPO（旧） 排在 无 SFT + GRPO 之后（第一次启动时 GPU 3 仍被 无 SFT + GRPO 的残留 worker 占用 69 GB，vLLM 初始化失败，未开始训练）。
- 无 SFT + GRPO 第 1 步的 2,048 条 rollout：`terminal=invalid` 2,046 条、`length` 2 条，答对 0 条，裁图 0 次（`rollouts.jsonl`）。第 0 步验证 422 题中终答 0 条、invalid 422 条。
- 无 SFT + GRPO（无工具） checkpoint：`global_step_25`、`global_step_47`（EasyR1 记录的最佳验证步为 47，.5636）。

### 5.3 4B 各检查点的 caption 协议轨迹（obsbench 935 题，2026-10-26）

协议与 Astra 的同题运行相同，只换生成模型。完整设置、终止类型、违规计数和裁图分布见 [docs/02 §1.2](02_known_issues.md#12-4b-各检查点的-caption-协议轨迹)。

| 条件 | 答对 / 有分 | V* | TreeBench | O3Bench | protocol_violation |
|---|---:|---:|---:|---:|---:|
| Astra（参照） | 807 / 934 | 187 / 191 | 300 / 399 | 320 / 344 | 1 |
| 无 SFT | 4 / 37 | 0 / 16 | 3 / 7 | 1 / 14 | 893 |
| SFT | 412 / 931 | 165 / 191 | 171 / 399 | 76 / 341 | 0 |
| SFT + GRPO（第 36 步） | 454 / 930 | 170 / 191 | 176 / 399 | 108 / 340 | 1 |
| SFT + GRPO（第 47 步） | 450 / 933 | 169 / 191 | 177 / 399 | 104 / 343 | 0 |
| 无 SFT + GRPO（第 47 步） | 5 / 40 | 1 / 22 | 2 / 8 | 2 / 10 | 893 |
| 无 SFT + GRPO（无工具，第 47 步） | 3 / 11 | 0 / 5 | 1 / 2 | 2 / 4 | 924 |
| 答案式 SFT + GRPO（第 47 步） | 0 / 0 | — | — | — | 935 |
| 答案式 SFT + GRPO（旧，第 160 步） | 0 / 0 | — | — | — | 935 |

- “有分”包括 answer 和 abstain（abstain 记 0）；protocol_violation、truncated 不计分。

## 6. 还没弄清的问题


1. 原模型在 caption 协议下，为什么近一半轨迹给出 0–1000 尺度的框，另有 830 条既不裁图也不写 `<answer>`？
2. （已有数据）SFT + GRPO 与无 SFT + GRPO（无工具）过完一遍 6k 题池后的准确率与裁图成本见 §5.1。
3. （已有数据）无 SFT + GRPO 在 caption 协议下的奖励：6k 与 4k × 8 两次训练中均为 0，见 §5.2.2。
4–6. 原先待问导师的三项（幻觉主线 / 支线、效率位置、绑定错误是否单独计量）曾并入三个待问问题（[archive/40](archive/40_gap_candidates_20261026.md)）；导师 10-26 的回复见 §7。
7. `max_grad_norm` 两代配置为 0.1（v51 系列脚本）→ 1.0（6k×16 与 4k×8，见 §5.2.1）；导师 10-28 按 0.1 评（lark/Conversation.md）。k8 实测 grad_norm 4.7–40，两个取值下每步都被裁剪。本次追加训练沿用 1.0；是否调整由用户 / 导师决定。
8. 裁图次数与准确率分层见§5.1，不将条件统计写成单调规律。4k×8 训练内 crops/轨迹从 0.7 升到 1.8–2.2（§5.2.1 逐步数据）；按裁图数的分层是模型自己选择路径后的条件统计，不能推断裁图导致性能变化；新增40步结果见§5.1.1，96步计划已取消。

## 7. 主线归位（导师 10-26 回复）与训练安排

### 7.1 导师 10-26 回复

背景：10-26 把问题细化成 P1（观测与推理一致）、P2（自主回看 / 恢复）、P3（决策预算），并列了 9 条 gap 候选和三个待问问题（原文已移到 [archive/40](archive/40_gap_candidates_20261026.md)）。导师飞书回复原文：

> 问题在于这些不都是我们之前纳入考量的东西么？只是你把他们细化出来了。比如像p1两点 这种都算是视觉观测幻觉。p2、p3这不就credit assignment + process-level supervision这些要解决的东西么。你可以把p1作为这个领域本来就会存在的问题，然后你细化了一下，p2\p3是在训练过程中需要解决的问题，也就是credit assignment + process super。然后gap9不是约束，是你的最终目标，在成本收益高的情况下获得尽可能高的性能收益。不要让AI主导你的细化这些，现在其实搞得很乱。。。你再让AI细化之后可以自己把他们综合起来，不必划分的太过于细。其实你follow我说的这些就完全可以了。
>
> 另外“没有方法把"模型对所引视图的描述是否属实"当作优化目标” 这个是AI说的吧，这就是视觉观测确保，这个不需要优化，你可以理解为这是一个附带的效果...模型通过其他方式train好之后自然就可以确保视觉观测是尽可能对的，比如中间过程信用分配这些。
>
> 我的建议还是先把RL trian出来吧，主线其实就是这些差不多了。

用户：“好，那我先训练”。

导师 10-27 补充（`lark/Conversation.md` 末段），原文：

> 我觉得这样区分开来会清晰一些，方便我们后续去找一些对应领域可能有方法的文献，然后针对文献去判断目前的领域空白，或者已经有的一些文献，我们看看能否有针对这个问题的解决方法，用这个的思路先超过baseline可能会好一些
> user123236
> 我们理解为现在我们的优化的方向是针对，根据中间观察和决策对完成任务的贡献，提供更有效的训练信号，最终改善性能与成本的权衡，是这样一个优化任务。针对这个问题，我们有一些切入的视角，不过这个还是等待实验结束后看效果。不同的视角切入，其实对比较什么收益、如何形成信用、给哪个步骤、增加多少计算这些都是有帮助的，然后我们再集成成一个更加简单的问题
> Pavel
> 是的 你这样就总结的很好了[赞] 我觉得是没问题的
> 另外超过baseline这个方法论上虽然我们需要确保makesense，但是现在单纯从方法设计上分析是不够的。所以一般伴随着一些经验结果（一边做实验一边判断）

用户 10-27：“所以我们现在先去做RL训练。”

### 7.2 按导师回复归位

| 项 | 归位 |
|---|---|
| P1：观测与推理一致 | 视觉观测幻觉；这个领域本来就存在的问题，我们做的是细化 |
| P2：回看 / 恢复；P3：决策预算 | 训练过程中要解决的问题：credit assignment + process-level supervision |
| 成本（原 gap 9） | 不是约束，是最终目标：在成本收益高的情况下获得尽可能高的性能收益 |
| “所引视图的描述是否属实” | 不单独作为优化目标；通过中间过程信用分配等方式训好后的附带效果 |
| 细化程度 | 不再细分；按导师上述口径推进 |
| 下一步 | 先把 RL 训出来 |

用户 10-26 23:51：导师这次回复是对 P1–P3 的优先级做了取舍，大致给出了后续要优化的方向；接下来重新做后续的算法设计。此前的 5 张 idea card（`ideaspark_run/vlm-crop-rl-card-*`）是这次回复之前产出的。

### 7.3 训练安排

- SFT + GRPO（6k，2 卡）10-27 04:37 训练完成（第 47 步验证 .623）；第 47 步 obsbench 轨迹与 E1 评测均已完成（§5.1、§5.3）。
- 用户 10-26：这组完成后，继续用 2 卡跑训练。
- 10-27 导师给出 baseline 分类（§7.4）；用户 10-27：先把导师要求的 baseline 全部跑完，再做我们的 reward shaping 方法（代码已写并审核，暂停）。
- 10-28 用户：6k × 16 每组约 30 小时不可接受；改用 4k 题池（原图不重复）、每题 8 条 rollout、两组并行（§2.4.1），单 seed，按题池过一遍取最后一步比较。
- 10-29 第 3、4 类五组训练与第 32 步 E1 完成（§5.1、§5.2.1）。

10-29最新安排：先发布统一结果与逐图审查，再承接已有首动作收益差监督设计。已定配对是RLOO对照与RLOO＋辅助损失，不能说成两种新方法。保持A-SFT起点、同一4K题池/主采样8/32步，额外两分支各4条单列计算成本；λ=.01、β=1/256为此前信号检查值，尚非调优结论。v5.2i两组一致，不与v5.1 outcome-only GRPO作单因素归因。10-29 07:20（纽约）已在GPU0,1启动128题×8主rollout的一步方法集成检查，源码SHA通过、真实tokenizer CPU检查48项通过；正式32步两组尚未启动。GPU通过前不宣称方法训练完成，运行回执后续更新。

### 7.4 导师四类 baseline × 现状（10-29）

导师 10-27 飞书原文：

> 第一类baseline: base model direct answer / base model + cot / base model + tools prompts (模型内置tools，不用function calling)
> 第二类baseline: base model + sft 重复上三个
> 第三类baseline: base model + sft + 标准grpo (outcome-only reward), base model + 标准grpo (outcome-only reward)
> 第四类baseline: grpo换成dapo, gigpo, gspo
> 第一类纯zero-shot reasoning，第二类sft训练2epoch之后也是快速做zero-shot

（第四类最初由用户转述，随后导师在飞书中原文写出。）问到是否上 7B，导师：“先4b就好了”。下表 E1 = 552 题 × 4 次采样；SFT = 2 epoch 的 A-SFT。

| 类 | 导师要求 | 对应条件（§5.1） | E1 |
|---|---|---|---:|
| 1 | base model direct answer | 无 SFT（直接作答） | .4094 |
| 1 | base model + CoT | 无 SFT（无工具），“Think step by step” 提示 | .5217 |
| 1 | base model + tools prompts（模型内置 tools，不用 function calling） | 无 SFT（原生 zoom）：Qwen3-VL 自带 chat template 的 `tools=` 声明，模型输出 `<tool_call>`；无 SFT：caption 协议提示 | .5888；.0068 |
| 2 | SFT + direct answer | SFT（直接作答） | .3863 |
| 2 | SFT + CoT | SFT（CoT） | .5380 |
| 2 | SFT + tools prompts | SFT（原生 zoom）；SFT（caption 协议） | .3216；.5670 |
| 3 | base + SFT + 标准 GRPO（outcome-only） | SFT + GRPO（4k×8）；SFT + GRPO（6k） | .6390；.6603 |
| 3 | base + 标准 GRPO（outcome-only） | 无 SFT + GRPO（4k×8，caption 协议）；无 SFT + GRPO（6k，caption 协议）；无 SFT + GRPO（无工具，6k） | .0054；.0077；.5960 |
| 4 | GRPO → DAPO | SFT + DAPO（4k×8） | .6635 |
| 4 | GRPO → GSPO | SFT + GSPO（4k×8） | .6395 |
| 4 | GRPO → GiGPO | SFT + GiGPO（4k×8） | .6209 |

- 第 1 类“tools prompts（不用 function calling）”对应原生 zoom 还是 caption 协议提示，待用户 / 导师确认。
- 第 3 类“无 SFT + GRPO（无工具）”只有 6k 版本；4k × 8 没有跑这一组。


## 10-29 晚间：v53 完成、八方法同题审查

两组v53均从原2 epoch A-SFT起跑，4096题、128题/步×8主rollout、32步、seed42，各双卡并行；RLOO、R=Y(1−.01N)、lr1e-6、一次warmup、clip .2/.3、max_grad_norm1、无KL/动态采样。control无分叉辅助项；decision沿用两支K4、|D|加权BCE、β=1/256、H0=32。未新增模型设计。两组均exit0并保存完整step32；固定评测最终32步，没有按E1选检查点。

墙钟control 9h42m09s，decision 11h32m34s，均含验证/保存/启动。两组各32768条主轨迹；decision另有32744条分叉轨迹，额外生成2,963,110 token、处理149,423,047 token。主生成/处理token分别为control 7,163,707/214,449,299、decision 6,746,469/207,856,310。分项计时有嵌套，不能相加当总耗时；验证单独时长缺测。[训练数据](../logs/joint_review_20261029/training_summary.json)。

八组均为E1 552题×4=2208条，用同一字母评分器，保留错误与截断分母。E1曾参与开发，不是独立盲测。六本地组为caption评测；两外部模型为各自原生工具接口加E1采样/预算适配，**不是完整官方评测复现，也不是互换协议的新评测**。本次v53训练v5.2i、E1 v5.1；与旧四算法还存在奖励/配置差异，不能称单因素算法消融。

| 方法 | E1 | 首裁/条 | 后续裁图/条 | 生成token/条 | 处理token/条 | caption标记 |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | 0.6390 | 0.9565 | 0.9488 | 261.2 | 8125.4 | 0.41% |
| DAPO | 0.6635 | 0.9900 | 1.1024 | 287.0 | 8929.8 | 0.63% |
| GSPO | 0.6395 | 0.9869 | 1.2763 | 277.8 | 9756.2 | 0.41% |
| GiGPO | 0.6209 | 0.9955 | 1.0027 | 275.3 | 8506.3 | 0.59% |
| RLOO control | 0.6318 | 0.9837 | 1.0082 | 278.0 | 8535.4 | 0.50% |
| RLOO + 首动作监督 | 0.5919 | 0.7763 | 0.5960 | 203.3 | 6266.1 | 17.66% |
| Mini-o3-7B（接口适配） | 0.6395 | 0.8927 | 1.8107 | 679.7 | 17279.8 | 不适用 |
| DeepEyes-7B（接口适配） | 0.5589 | 0.8483 | 0.0041 | 3291.5 | 13799.6 | 不适用 |

首裁为至少一次实际裁图的比例，后续裁图为max(N−1,0)均值；总裁图为两项之和。处理token累加每轮完整输入与输出，包括重复历史和图像，不是唯一文本长度或FLOPs。decision与control差3.99个百分点、裁图少31.1%、处理token少26.6%；这些是结果差值，不能据此判定机制或以17.66%标记解释掉分。

![八方法结果与成本](../logs/joint_review_20261029/eight_method_comparison.png)

![分源正确数与分母](../logs/joint_review_20261029/source_accuracy.png)

![按实际裁图数分层](../logs/joint_review_20261029/crop_stratified_accuracy.png)

不同裁图层的题目组成不同，条件准确率不是裁图的因果效果。[完整分源/分层CSV](../logs/joint_review_20261029/strata.csv)保留正确数与分母；空字段为未记录，不当作0。没有独立区域/状态参考标签，当前不报告区域或观察决策precision/recall，pass@4也不作为recall替代。

![当前算法曲线对照（不展示RLOO+Decision）](../logs/po_review_20261030/algorithm_comparison.png)

曲线只有0/25/32三个实际点，连接线不是额外验证。GSPO在25步.600高于DAPO .595，32步.621低于DAPO .637；只记录交叉，不从曲线给出advantage因果。RLOO两组32步开发验证.595/.585，不能与E1 .6318/.5919混写。[验证点数值](../logs/joint_review_20261029/validation_points.json)。

12道冻结题×8方法=96条已完成带限制逐图审查（原六组72、外部24），查看原图与实际裁图、对照逐轮原文。单一模型复核者、定向抽样；音乐理论、小目标身份等仍有未判定项，不代表独立人工验真，也不外推总体错误率。[96条审查及范围](../data/joint_review_20261029/README.md)，[新增4416条v53全量轨迹](../trajectories/e1_rollouts/README.md#v53-末步32新增)，[公开产物与来源SHA](../logs/joint_review_20261029/PROVENANCE.json)。

记录包含：裁图未含声称目标、可见符号与描述不符、人物/对象身份或比较方向转移、轴与比较量混用、计算与选项不一致、重复同一视图、长输出截断，以及答对但引用不支持原句。各项都有对应题号/sample/轮次；没有将它们归结为同一个算法原因。E1不记录训练advantage，不能从这批错答反推其训练梯度或mask。先保留失败证据，未据此实施credit assignment或reward shaping新方案。

外部协议差异详见[docs/02补充](02_known_issues.md#10-29-晚间协议与审查口径)。跨协议运行范围尚未确定，没有新增官方配置或协议互换分数；现有外部得分继续保留原名称、预算与轨迹。

## 9. PO两方法阶段性审查（2026-10-30历史快照）

以下中断状态已由本页开头的最终32步结果取代，保留当时证据。

本轮SP-GPO/CA-VPO在原v5.1 DAPO主目标上增加局部信用目标；共同β=.125、H8、K4，SP M2。**训练发生工程中断，尚无PO最终E1结果。** SP完成20/32、CA23/32，双方最后完整保存step20；退出日志均为Ray主机内存阈值触发worker终止。源码与启动SHA一致，双rank恢复文件非空，未做加载恢复演练。CA21–23步已完成但未保存。

![PO已完成步骤曲线](../logs/po_review_20261030/training_curves.png)

训练accuracy最近值SP .624 / CA .649，保留批次reward .531 / .537；它们不是benchmark准确率。开发验证仅step0 .521，无step25/32新验证。完整步的局部非零anchor为70/160、129/184；对应公式复算160/160、184/184匹配，不表示过程事实已验证或方法有效。

新增3题6条**训练局部续写**逐图审查：发现主体绑定、文字与选项冲突、实际天空crop被描述成骑车人、反复寻找画外仪表等实例。原图/全部实际crop概览及完整输出已查看；单帧速度、对象类别和穷尽计数保留未判定。不是新E1审查，不外推频率。原有八方法E1和96条定向审查保持不变。

[完整阶段报告与下一步待回答问题](../logs/po_review_20261030/REPORT.md) · [逐条审查](../logs/po_review_20261030/audit_findings.jsonl) · [真实步指标](../logs/po_review_20261030/training_steps.csv) · [来源SHA](../logs/po_review_20261030/PROVENANCE.json)。PO多源benchmark、终答得失、裁图分层与token成本尚待选择评测checkpoint并完成评测，不能填入历史DAPO32步的同预算排名。


PO审查补充：训练局部轨迹已逐图核对14条/6题，新增WorldBench同图方向判断与MMMU-Pro数学、建筑题。包含无裁图的文字—选项冲突及答对但中间图文不匹配实例；定向样本不外推，PO E1仍缺测。详见[阶段报告](../logs/po_review_20261030/REPORT.md)。


PO恢复更新：用户授权从完整step20续至累计32步，先SP后CA各双卡。当前对照图保留RLOO control，加入PO-SP/CA，RLOO+Decision仅保留历史结果；PO最终E1尚未生成。
