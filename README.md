# VLM Caption Trajectories

**[8B 每刀证据与三刀时间回波 · 完整方案](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/172fdea2b4be8aa725bb939589679f0fc0144272/results/evidence_trace8b_20261231_v1/PLAN.zh.md)** · [训练代码与复核](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/172fdea2b4be8aa725bb939589679f0fc0144272/results/evidence_trace8b_20261231_v1/README.md) · [剂量回放](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/172fdea2b4be8aa725bb939589679f0fc0144272/results/evidence_trace8b_20261231_v1/README.zh.md)

8B SFT620 单臂，B0 关闭，双 Mask 开启，计划 51 步。使用真实请求和概率尺度，保留自然 rollout。此处发布训练前快照。

**[8B 延迟信用方案 · Fast Mask 定总额，标准化 TRACE 定回拨比例](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/README.md)** · [4B 离线复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/EVIDENCE.zh.md) · [脚本](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/inspect_share.py)

建议先关闭 B0，保留等量 Immediate 对照。4B 的 182 个窗口只用于离线诊断，新 8B 方案尚未训练。

**[一次额外前向估计证据互补 · MedPACT 双路径提案](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/FOUR_STATE.zh.md)** · [公式实现](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/four_state.py) · [算术检验](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/test_four_state.py)

**[即时证据与延迟信用 · Fast Mask 和统一单框 TRACE](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/README.md)** · [复算脚本](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/verify.py) · [延迟读分](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/delay.csv)

**[2026-12-25 · 视觉信用分配实验与 AUROC 总表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/README.md)**

从低清首图干预到九榜 SFT，收录历史测试、Full 与 Latest 配对、自然续裁、同题时序与失败案例。四份总表可追溯到 124 个原始来源文件。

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

## 2026-12-24 · Immediate 与 Delay 第 51 步

[实验日志与公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md) · [逐榜](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/benchmarks.png) · [训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/training.png) · [熵](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/entropy.png) · [本地指标](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md#local)

B11 九榜 8,296 题。Immediate → Delay 的 Macro 从 57.44% 到 57.15%，均裁从 3.846 到 3.251，三榜升、一榜平、五榜降。

**2026-12-19 · SG51**　[结果概览](docs/01_overview.md) · [已知限制](docs/02_known_issues.md) · [导师汇报与公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ca626fff66c5541248c952f91822e9129b7adbcc/results/signed_gold_51_20261219/REPORT.zh.md) · [训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ca626fff66c5541248c952f91822e9129b7adbcc/results/signed_gold_51_20261219/figures/training.png)

同一批 8,296 题，B51 → SG51 的九榜 Macro 从 58.19% 到 56.82%，Micro 从 54.32% 到 53.85%，均裁从 3.100 到 2.268。

**2026-12-18 · Signed Gold 逐刀信用**　[同题评测总览](docs/01_overview.md) · [计量边界](docs/02_known_issues.md) · [导师汇报与训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/REPORT.zh.md) · [优势公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/METHOD.zh.md)

固定千题 B11 的两组对照分别比较第 8 步的保号与有符号版本、第 16 步的 B0 与有符号版本。第 16 步净多答对 25 题、净少裁 100 刀，区间仍跨零。

**2026-12-03 · Conditional Continue 核心行为 Audit（现行口径）：** [构造、核心指标与同题模型实测](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/1064542c24feeb8fc1a15b40bfb44f5c5a4c93ca/results/core_behavior_testbed_20261203/REPORT.zh.md)。冻结 O3Bench 原子事实 12 家族 C/B/M/T 四态、B5、每态 n=8；以终答 pass@1/8、首轮继续请求、合法完成、零预算请求和成本计分。参考框仅构造状态。12-02 几何代理已归档，不再作为能力指标；历史原始记录不删除。API 与原生 Caption 分开协议解释。[九模型追加实测](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/1064542c24feeb8fc1a15b40bfb44f5c5a4c93ca/results/core_behavior_testbed_20261203/EXTRA_MODELS.zh.md)，终答与完成率独立。

**2026-12-01 · POMDP 信念更新构造：** [方法推导、4×2真实训练接口及最新27/256题审计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/214be817c5f7e6268a094c9ee5e07c20778277c1/personal-derivations/BELIEF_CONDITIONED_CONTINUE_20261201.zh.md)。物理清晰度场、目标信念、条件价值、局部信用及Physical-LCA分开；当前4×2只用了同首裁后缀信用。

**2026-12-01 · Gate8与本地双卡评估已结算：** [Gate8 与本地 Table A 最终报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/82a2f6d673d98a8b91eb0fb49e1566e5934fa5c6/results/physical_route_gate8_table_a_20261201/REPORT.zh.md) · [严格 CSV](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/82a2f6d673d98a8b91eb0fb49e1566e5934fa5c6/results/physical_route_gate8_table_a_20261201/table_A.csv) · [兼容敏感性 CSV](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/82a2f6d673d98a8b91eb0fb49e1566e5934fa5c6/results/physical_route_gate8_table_a_20261201/table_A_compat_sensitivity.csv)。5本地权重×168臂，45家族；102个坐标请求复放合法、29救回正确。Paired8物理L/R 102/974（10.47%），ΔC=−0.00635，95%CI[−0.1332,0.1363]，训练按gate8结束。

**2026-11-30 · 个人推导归档：** [个人推导统一正文：发现、定理、公式与设计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/CORE_DERIVATIONS.zh.md) · [原始资料索引](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/INDEX.zh.md) · [Condition Continue 门控/执行设计复盘](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/CONDITION_CONTINUE_RETROSPECTIVE_20261130.zh.md)。全部 G01–G31 原始对象、历史公式及相反选案均纳入设计仓；门/分支执行梯度分离、物理图源与信用覆盖率是下一设计的核查重点，不是已证实的训练改进。

**2026-11-30 · Condition Continue 双实验与 Behavior Testbeds：** [综合实测状态](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/condition_continue_two_experiments_20261130/REPORT.zh.md) · [两实验公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/condition_continue_two_experiments_20261130/EXPERIMENTS.zh.md) · [LOO 全51步复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md) · [v1–v5 Testbed 信息](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/behavior_testbeds_20261130/REPORT.zh.md)。Exp2首次完整warmup步已完成，B11未测；v5候选148，Dual/Fallback参考条件资格18/50、4/55，正式未冻结。


**2026-11-30 · Shadow Commit LOO-PBRS（全量 Formal B11）**：[方法、训练与结果汇总](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/REPORT.zh.md) · [完整九榜与同题配对](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md) · [实际公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/METHOD.zh.md)。51步训练正常结束，8,296/8,296 真实 B11 UID；Shadow Commit Micro 53.13%、Macro 56.64%、4.950裁/题；标准 GRPO 53.87%、57.80%、4.248裁/题。


**2026-11-28 · 研究主线：When to Stop vs Continue。** [Oracle 2、6、3 的具体行为与实测结果](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/4573a6258a579dc01ba3e8fde3de72dcbde85e91/results/4b_history_20261128/LOOK_STOP_RESEARCH_FOCUS.zh.md)。96个同首裁前缀中13题仅 Commit 对、6题仅 Re-examine 对；最优前缀和多抽覆盖佐证存在潜在选路空间。下一阶段优先验证状态条件化行为决策；不把事后 Oracle 上限当作训练收益。

**2026-11-28 · Oracle 1–8 全部完成：** [八项设计、配对诊断、实测结果与复现回执](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/f598f0602612995dd491d637cbe6116e69a8b851/results/4b_history_20261128/ORACLE_1_8.zh.md)。360 个不同题目、3,301 个冻结生成请求。文本去污染 +4.17pp；re_examine 相对 commit −7.29pp；Pass@1 46.67%→Pass@8 73.33%；事后任一前缀正确90/144（末端58/144）。与 B5/B11 榜单分开，不把事后 oracle 上限当实际部署成绩。

**2026-11-28 · Formal B11 严格全量九榜：** [十模型成绩、同 UID B5 配对、裁图与来源核验](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/063b6fc42053d4729455f24e2fdd5fc38bf03fc6/results/4b_history_20261128/FORMAL_B11.zh.md)。每模型8,296题，共82,960条真实 B11；4B 标准GRPO 53.87%、B4 v5 52.53%、CoordFull 54.28%、TreeOPO 52.60%、SFT 49.52%，Qwen8B GRPO51 56.23%。历史 B5、快速混合 B11 单独保留。

**2026-11-28 · 四组 4B 快速混合 B11：** [九榜结果与混合来源/裁图分布](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d4eb75e4e53c081e3cac42bf7ebb26ee6a177bbe/results/4b_history_20261128/QUICK_MIXED_B11.zh.md)。标准GRPO 54.04%、B4 v5 53.33%、CoordFull 54.46%、TreeOPO 52.75%；各8,296题。CoordFull +0.42pp、平均多裁约26%；混合评测不等于 Formal B11。

**2026-11-28 · B4/B1 联合行为诊断（含答对对照）：** [CrossBench-140 与行为样本库](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b50e8908675e1cb75caf0bea43656b2b10d58fbe/results/4b_history_20261128/B4_B1_BEHAVIOR_REGISTRY.zh.md)。保留原100道全错题，新增40个至少有一个模型答对的跨九榜对照（25混合、15全对），题型切片并集887题（314全错、364混合、209全对）。B4 实际观察覆盖、B1 用证、参照系/状态操作、属性绑定及其他辅助切片均单独统计。

**2026-11-28 · 新发现的待验证 Gap：** [CrossBench-100：分散视觉证据搜集与整合](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/0a336450501661efb6cdda13bb353d8cf88e44db/results/4b_history_20261128/CROSSBENCH_GAP.zh.md)。横跨九项基准的100道同题五模型全错诊断样本，覆盖分散计数、跨图区算术、多对象比较与顺序搜索；94题主集，59题计数/算术。四个RL模型有53%–67%的困难轨迹达到B5五裁上限，机制仍需区分。

**2026-11-28 · 4B 主线全历史数值归档**：从服务器抽取 447 个日志来源（361 个有数值记录），统一整理 SFT、13K ZwZ2、标准 GRPO、B4 各版、TreeOPO、DTPO 等旧线，逐文件记录原始日志 SHA、曲线和设计标签。 [全部曲线与日志](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/REPORT.zh.md) · [各具体设计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/DESIGNS.zh.md) · [设计索引 CSV](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/design_index.csv) · [冻结视觉训练主图](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/frozen_13k_training.png)。


**主线方法与行为表（新增）：** [方法谱系、重叠和 Recover](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/METHODS_AND_RECOVERY.zh.md) · [B5 五模型关键词和裁图表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/B5_BEHAVIOR.zh.md)。TreeOPO 全九项 B5：52.48% / 3.657 裁；快速混合 B11 已单列；[Formal B11 已完成](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/063b6fc42053d4729455f24e2fdd5fc38bf03fc6/results/4b_history_20261128/FORMAL_B11.zh.md)。

Qwen3-VL-4B 学习“先写简短证据 Caption，再按需裁图”的视觉推理：SFT 教会这个行为，RL 再优化准确率与观测成本之间的权衡。

**状态（2026-10-24）：Probe 阶段，方法还没有定型。** 实验计划以导师要求的全量逐条对账为准（导师原话逐行、逐条对照、训练配置与任务缺口），之前的全部文档与记录已归档。

## 现在读

**11-06 进入更新拆解（GRPO 底座，advantage 不动）：**R（回放补满，rollout 1×）E1 1450/2208（65.67%），四 bench 不加权 55.66；P（混合题追加一组，1.56×）1438（65.13%）、55.44；GRPO 1411 / 53.92，DAPO 1465 / 56.50。R − GRPO 合并 +1.77 [−0.23, +3.81]，P − R −0.54 [−2.45, +1.40]。[三部分报告与图](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/4fdb355989dd4b8c59336cf640433bdf110aad84/results/entry_ab_20261106/REPORT.zh.md)

**11-06 E1 改为按 benchmark 分开、四个 bench 不加权平均（导师 11-05）：**每个方法只与自己的优化器底座比较。GRPO 53.92、DAPO 56.50（相对 GRPO +2.58pp，区间 [−0.33, +5.52]）；GRPO 底座中 A+B 55.95（+2.02，WorldBench +6.0、MMMU-Pro +2.6）、DTPO 55.48（+1.55）；其余 GRPO 底座方法在 ±1pp 内。旧的按题数加权合并分数只作参考，不再用于排序。[分 benchmark 表与图](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/12b5959e3e8ddd3863344c2811b2ca10925586e6/README.md#e1-按-benchmark-分开看2026-11-06)

**11-05 max2已补入：**最终step32 E1 **1404/2208（63.59%）**，GRPO1411、GRPO+A1421、A+B1429、DAPO1465、strat1399。首裁0.9986、后续裁图2.5417、处理token14726.9891/条。含max2的family图、六条件配对及两例逐图记录见[固定版本三部分报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/REPORT.zh.md)；[实验总览](docs/01_overview.md)和[已知缺项](docs/02_known_issues.md)同步。原训练退出码及逐rank更新事件仍缺；公开包不含题面、原图或机器路径。

**11-05 strat已补入：**固定step32 E1为1399/2208（63.36%），GRPO1411、GRPO+A1421、DAPO1465。含strat的family图、配对与成本、两例正反向逐图记录见[固定版本三部分报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/REPORT.zh.md)。公开包不含题面、原图或机器路径。

本轮 strat 与历史 DTPO 的定量结果、训练图和逐图核对见[实验总览](docs/01_overview.md)与[失败和限制](docs/02_known_issues.md)。每轮交付遵循[全阶段清单](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2c1f051db18ea629b3ad7f5c08fc1df432a54d09/protocol/EXPERIMENT_LIFECYCLE.zh.md)。

| 文件 | 内容 |
|---|---|
| **[docs/01 项目总览](docs/01_overview.md)** | 我们在做什么、设计、代码位置、实验矩阵、当前运行、接下来的实验思路 |
| [docs/02 实验细节与已知问题](docs/02_known_issues.md) | 一：docs/01 所列发现的条件、数据范围与完整计数；二：代码审查发现的问题、影响、修复状态 |

## 目录

| 目录 | 内容 | 状态 |
|---|---|---|
| `pipeline/` | 轨迹构造、SFT、GRPO、评测代码（路径已脱敏，见 `pipeline/SCRUB_NOTES.md`） | 在用；`pipeline/eval/baselines/` 是新的原模型评测 |
| `trajectories/` | 库 A（4,040）/ 库 B（3,983）SFT 轨迹，去题干与图像 | 在用（A 是 SFT 起点） |
| `logs/`、`media/` | 训练/评测日志与图 | 历史结果，保留可复算 |
| `data/`、`cases/`、`web/`、`scripts/`、`code/`、`prompts/` | V1–V2.2 轨迹发布、审核表、案例、网页目录、校验脚本 | 历史发布，CI 仍校验 |
| `docs/archive/` | 2026-10-24 之前的全部旧报告、变更记录与旧 README（合并索引在 `docs/archive/README.md`） | **只作记录**，不再作为依据 |

旧文档、旧变更记录与旧 README 的更新记录都在 [docs/archive/README.md](docs/archive/README.md)。

## 不能从本仓库得出的结论

- 历史 RL 结果来自小规模、`max_grad_norm=0.1` 的设置，并且 PPO clip 实际从未生效。这些结果只能作为探索记录，不能当作方法有效或无效的证据。
- 内部评测集 E1 是开发与比较用的集合，不是独立测试集。8k RL 题池和 A-SFT 都接触过部分官方 MMMU-Pro / V* 题，详见 [docs/02](docs/02_known_issues.md)。

校验：`python scripts/verify_snapshot.py`，以及 `.github/workflows/verify.yml` 中的其余脚本。
