# 实验细节与已知问题（2026-10-26 起）

**[8B TRACE 延迟信用的证据边界](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/README.md)**　0.750 来自 4B 选择题的一步引导排序。8B 自身动作和开放短答尚待验证。旧 RD+B0 同时改变了多项配置，无法据此归因于 B0。

**[一次额外前向估计证据互补 · MedPACT 双路径提案](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/FOUR_STATE.zh.md)** · [公式实现](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/four_state.py) · [算术检验](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/test_four_state.py)

即使最终读分落后，起点更低也可能产生正的反事实增益差。固定实际后刀无法测量前图改变选区的作用。

**[即时证据与延迟信用 · Fast Mask 和统一单框 TRACE](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/README.md)** · [复算脚本](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/verify.py) · [延迟读分](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/delay.csv)

单框 TRACE 在 4B 开发集的一步 Gold 标签上为 0.750，SFT 自然续裁为 0.533。前刀是否帮助选区仍需单独验证。

**[2026-12-25 · 视觉信用分配实验与 AUROC 总表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/README.md)**

低清似然差使用固定请求。独立提案重答、换图自然续裁、终局排序是三个不同标签。整段似然差在 49 个 SFT Gold 命中请求中有 48 个为正，单用正号几乎全部放行。按视觉依赖条件回拨的训练尚未执行。

[一句话、公式与判断](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/FINDINGS.zh.md) · [逐表索引](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/SOURCES.zh.md) · [实验目录](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/CATALOG.md) · [低清与 BBox 手算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/LOGP.zh.md) · [九榜 SFT](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/method/sft_latest_auc_20261225/REPORT.zh.md) · [历史协议对照](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/method/latest_auc_20261225/REPORT.zh.md) · [原始文档包](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/DOCUMENTS.zip) · [复核](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/72e7be931c90915af3d7b74b364dc56b66778edd/results/credit_auroc_20261225/verify.py)

**[2026-12-25 · B5 新九榜｜180 组正确率与裁图次数图解](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/REPORT.zh.md)**

BLINK 的多图题中有 19,035 / 22,160 条记录请求从不可裁剪的参考图取景。报告保留全部九榜原分，另列去掉 BLINK 后的八榜结果。四种条件从题图各自生成，干预前的两轮不保证相同。

[得分与裁数](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/summary.csv) · [分榜成绩](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/benchmarks.csv) · [配对差值](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/pairs.csv) · [敏感性分析](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/sensitivity.csv) · [复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/472dc9a53d414a9f225345a1942f0792dde750bc/results/b5_history_rl_full9_20261225/DATA.md)

**[2026-12-25 · B5 四组同题对照｜Qwen 与 InternVL 4B、8B SFT ＋ GLM-5.4](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/REPORT.zh.md)**

五个模型在同一批 128 题上完成 Full、Full 遮旧框、Latest、Latest 遮旧框，共 2,560 条后缀。原 16 题与补测 112 题分别列示。另附 Qwen 4B 和 8B 从原图开始的九榜 Full 记录，各 8,296 题。

[四组逐题表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/by_question.csv) · [分榜得分和裁数](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/scores.csv) · [4B Full 全量](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/qwen4b_full.csv) · [8B Full 全量](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/qwen8b_full.csv) · [复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/24420f9aa639e80fb9aa85992b76b9d1fdaddfff/results/b5_api_sft_history_20261225/DATA.md)

## 2026-12-25 · B5 九榜｜Full 与 Latest

Latest 仅更改评测时可见的回图。已隐藏的裁图仍可通过文字和坐标间接使用。两边前两刀一致且继续执行第三刀的 7,480 对中，第三刀落在第一刀独有区域的面积份额提高 3.11 个百分点。该回看变化不能单独证明重复探索或训练效果。

[对照报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/REPORT.zh.md) · [分榜热图](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/change.png) · [跑分与裁图次数](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/scores_crops.csv) · [45 组成绩](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/bench.csv) · [逐题数据与复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e3a845efeeef6e6ee62d132ff0801955d4b86196/results/latest_full_b5_20261225/REPORT.zh.md#verify)

## 2026-12-25 · Positive Delay 正式 B5 九榜

首刀共同未覆盖的 649 题中，A51 到 Positive Delay 后续覆盖从 115 到 121，覆盖且答对从 60 到 52。两边的首刀并不相同，不能当作相同历史的恢复因果效应。单次 B5 没有隔离回拨系数，也不能代替 B11。

[五组得分与正反例](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/REPORT.zh.md) · [配对差值](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/contrasts.csv) · [训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/training.png) · [逐题数据与复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c644c46391919e042d8199728b71769af0196c3d/results/positive_delay_b5_20261225/REPORT.zh.md#verify)

## 2026-12-24 · 回拨信用后，零裁题数明显变化

[实验日志与公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md) · [逐榜](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/benchmarks.png) · [训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/training.png) · [熵](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/entropy.png) · [本地指标](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md#local)

Delay 对 Immediate 的 Macro 差 −0.30 pp，配对 95% 区间 [−1.86, +1.22]。零裁题从 30 增至 706，其中以 answer 结束的从 16 增至 680。裁数是训练后行为，按它分组不能归因。152 个开发图族的首图替换实验只测 A51 和 B51，不能说明 Delay 的定位能力。

## 2026-12-19 · SG51 与 B0 的交互仍待检验

第 2–51 步中，B0 与逐刀信用同时非零的 28,363 刀里有 10,675 刀异号，633 刀的合成方向跟随 B0。全对组 1,783 道可比题中，1,442 道的短路径每刀平均 Gold 信用更高。两种统计分别描述局部抵消和共同偏向短路径，都不能代替去掉 B0 的训练对照。

单次训练、重复使用的九榜，每题一次解码。第 16 步固定历史 Pass@8 未通过非劣门槛，第 51 步没有重测。仅按既有流水线的严格结果与回图计数汇总，未作逐图视觉归因。[训练与评测详情](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ca626fff66c5541248c952f91822e9129b7adbcc/results/signed_gold_51_20261219/REPORT.zh.md) · [计量口径](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ca626fff66c5541248c952f91822e9129b7adbcc/results/signed_gold_51_20261219/REPRODUCE.zh.md)

## 2026-12-18 · Signed Gold 比较边界

- [公式与写入范围](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/METHOD.zh.md) 区分整轨终局项和逐刀过程项。FW 与 SG 同时改变符号限制、强度、标准化和适用轨迹。前者在本轨内中心化，后者按同题有效刀标准化。两版均无显式名次变换。SG 仍用历史峰值和双刀分享，未单独训练二阶差分项。
- FW 训练到第 10 步，固定千题只回评第 8 步。缺少同面板 FW@16 与 B0@8。训练为 G8/B5，千题评测为单次 B11。训练中采样 token 的 NLL 与裁图数分布熵均无法直接测量停续决策的条件熵。
- [固定首裁的 152 个恢复家族](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/data/k8.csv) 每个历史自然采样 8 次。SG@16 相对 B0@16 的五榜等权 Pass@8 差值区间为 −5.00 至 +6.25 个百分点，下界未达到预设的 −3。尚无法确认恢复覆盖非劣，也未证实退化。
- 案例只核对轨迹记录和严格终答，未独立逐图核验定位。公开包仅含脱敏计数、汇总与复算代码。[原始结果范围与复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/e525f6e7770f2cec10e2e51e444cd364c46a1960/results/signed_gold_20261218/REPRODUCE.zh.md) · [返回总览](01_overview.md)

## 2026-12-03 · 评测口径修订

**2026-12-03 · Conditional Continue 核心行为 Audit（现行口径）：** [构造、核心指标与同题模型实测](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/1064542c24feeb8fc1a15b40bfb44f5c5a4c93ca/results/core_behavior_testbed_20261203/REPORT.zh.md)。冻结 O3Bench 原子事实 12 家族 C/B/M/T 四态、B5、每态 n=8；以终答 pass@1/8、首轮继续请求、合法完成、零预算请求和成本计分。参考框仅构造状态。12-02 几何代理已归档，不再作为能力指标；历史原始记录不删除。API 与原生 Caption 分开协议解释。[九模型追加实测](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/1064542c24feeb8fc1a15b40bfb44f5c5a4c93ca/results/core_behavior_testbed_20261203/EXTRA_MODELS.zh.md)，终答与完成率独立。 12家族不足以得出细粒度能力因果结论；续看增益 K6 暂 NA，参考框覆盖不是充分证据。

## 2026-12-02 · 条件取证能力评测边界（历史归档）

[五组指标与完整报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a04450828ff870f1ea1e757125b0fbbeb66e00de/results/conditional_continue_metrics_20261202/REPORT.zh.md) · [严格表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a04450828ff870f1ea1e757125b0fbbeb66e00de/results/conditional_continue_metrics_20261202/table_gap_strict.csv) · [兼容表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a04450828ff870f1ea1e757125b0fbbeb66e00de/results/conditional_continue_metrics_20261202/table_gap_compat.csv)。严格整数接口与兼容结果分开；CER是参考呈现密度代理，不等于语义证据；CSR只在两态均裁图时计算，CRS全30题分母。同题自然路线响应非随机化同状态价值比较，不能据此宣布最优路线反转。

## 2026-12-01 · 当前4×2与信念构造的边界

[完整方法说明](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/214be817c5f7e6268a094c9ee5e07c20778277c1/personal-derivations/BELIEF_CONDITIONED_CONTINUE_20261201.zh.md)。实际4×2有4独立根、名义8叶槽，293个异奖根；233两臂实际第二裁异奖对中清晰度赢枝较大50、输枝较大55、平128。物理采样率不作奖励，目标信念由模型隐式更新，信念接口和局部信用待独立验证。

## 2026-12-01 · 严格工具协议与物理分叉

[Gate8 与本地 Table A 最终报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/82a2f6d673d98a8b91eb0fb49e1566e5934fa5c6/results/physical_route_gate8_table_a_20261201/REPORT.zh.md)。API要求0–1000整数，训练模型输出0–1浮点；严格主表不覆盖，兼容独立报告。102个原拒绝请求合法复放，29救回正确；Shadow另有10个invalid_json。Gate8 974合格/336非零中物理L/R 102/35，前6步649个非物理中373同类、276涉及M、17阈值边缘。训练结束；grid别名为历史账本污染，ledger-only修复备选见设计仓，未改原训练。

## 2026-11-30 · 个人推导揭示的接口限制

[个人推导统一正文：发现、定理、公式与设计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/CORE_DERIVATIONS.zh.md) · [原始资料索引](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/INDEX.zh.md) · [Condition Continue 门控/执行设计复盘](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d8caf7a6d78a96047369c88b390044ff9c609c79/personal-derivations/CONDITION_CONTINUE_RETROSPECTIVE_20261130.zh.md)。实验1在整轮传播局部差值；LOO不是单独的因果归因。VP-Hard的局部图源使用50/104→30/104，但严格几何嵌套细看56/104→58/104，不能由图源变化断言选框精度下降。实验2首批36个有胜负配对中20个两臂都是original_image，只有16个物理图源分叉；改写3,805/869,436策略token（0.44%），均非gate8或正式B11结果。仅门/图源改信用、保留执行GRPO是待验证候选；共享参数下不能保证选框性能不变。

## 2026-11-30 · 双实验及 Testbed 边界

[完整LOO复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/condition_continue_two_experiments_20261130/LOO_AUDIT.zh.md)固定实际自然账本仅改变中心均值；有方向转变的正负优势不是LOO单独造成，尚无可归因的训练消融。实验2首步LR=0，新公式只改自然第二轮，不增量覆盖首/末轮；未完成非零LR和固定B11评价。

[Testbed v5](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b8d1c82e3c33997daa39d3f326f903a32f7b1ac2/results/behavior_testbeds_20261130/REPORT.zh.md)尚未冻结；v4中SFT参考合格4家族GLM/DS的SEU均4/4（饱和），v5部分参考资格22但非正式集。完成、严格正确、几何覆盖代理与实测语义区分；不公布原图、样例UID或逐题记录。


## 2026-11-30 · Shadow Commit LOO-PBRS 结果与适用边界

[实际公式及 source fingerprint](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/METHOD.zh.md) · [原文训练回执](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/TRAINING.zh.md) · [独立复算 B11](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a0a8f93f5c1ae7452c6bdd7da7ca90a7fbd5549a/results/shadow_commit_loo_b11_20261130/FORMAL_B11.zh.md)。旧记录中的“Formal B11 尚未核验”是历史快照；本轮候选与历史正式 B11 均已核对真实同题完整结果。

- 实际执行 Full-delta LOO（Y−S），首轮 S=0 也产生 LOO 尺度变化，不等于最初设计的首轮不变；未单独消融该尺度项。
- 训练第16步完整状态恢复，最终51步完成；Shadow 探针为 K=1 greedy 立即提交，后续随机性与观测效用未严格分离。额外 probe 输出约为自然训练输出的39.32%；不宣称等训练算力优势。
- 固定 B11 候选无技术 error；终态含 invalid 158、round_limit 13、truncated 25，均未剔除（合计分母8296）。本轮未执行新增逐图人审，不得把配对改正/改错解释为某具体观察行为造成；未公开样例、逐题原始记录、权重；仅发布聚合。


**混合 B11 与 Formal B11 必须分开：** [四组快速混合补评](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d4eb75e4e53c081e3cac42bf7ebb26ee6a177bbe/results/4b_history_20261128/QUICK_MIXED_B11.zh.md)已核对服务器汇总；标准 GRPO TreeBench 混合49.88%、全量严格46.67%，相差3.21pp，大于 CoordFull 混合 Micro 的0.42pp领先。逐题正式、同口径结果未核验，不用 B5 诊断结果外推。

**待验证的具体行为 Gap：** [B4/B1 取证及用证对照](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b50e8908675e1cb75caf0bea43656b2b10d58fbe/results/4b_history_20261128/B4_B1_BEHAVIOR_REGISTRY.zh.md)。视角转换、条件与操作、属性绑定应优先分离观察覆盖不足和后续用证错误；不把多裁、协议词或共同0分当作因果机制。证据不足仍答作为辅助，评分/标签歧义单独审计。该诊断样本未做逐题 Formal B11/受控续写；四组总体混合 B11 已单列。

**Potential gap：多区证据搜集与整合。** [CrossBench-100 报告及去标识统计](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/0a336450501661efb6cdda13bb353d8cf88e44db/results/4b_history_20261128/CROSSBENCH_GAP.zh.md)显示共同失败覆盖多处计数、取数运算、比较、空间关系与顺序搜索。大量轨迹用满预算，但未证明是证据覆盖、跨轮保留/使用还是感知、计算或协议失误；该诊断集逐题 B11 待测，四组总体混合 B11 已单列。原题、图片与逐题轨迹留内部。

## 2026-11-28 · 历史日志归档限制

[来源清单](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/source_inventory.csv)覆盖读取到的 447 个 4B 历史日志来源；361 个提取到数值，86 个缺数值或格式不匹配。历史别名与完成状态不是自动证明；未冻结和冻结视觉 GRPO 区分，B4 恢复/停止片段独立。TreeOPO 名义叶质量和物理 rollout 分母不同，不能直接将 Runner reward 当固定评测准确率；最新回读确认 TreeOPO 九项 B5 已完成（52.48%）；名义叶量与实际轨迹分开。混合 B11 独立追加，Formal B11 尚未核验。只公开数值及源 SHA，不发布服务器原文、题面、图像、轨迹标识或权重。详见[设计与状态索引](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/DESIGNS.zh.md)。


## max2 · 本轮验收与限制（2026-11-05）

- 原训练独立退出码、逐rank有限optimizer事件缺失；Step32、tracker32、七恢复文件非空不替代这些缺项。合并与E1各自独立exit0，2208唯一键、六条件GT/source与指定header字段核对通过；tokenizer regex警告保留，未改冻结评测。
- update原all_correct/all_wrong/mixed按复合reward>0分类，不是任务Y对错。训练任务正确率从rollout.correct复算，未混用原组类别。
- 分析初版遗漏Step0 dev并误标step计时不含验证/保存；均已修，1项回归测试通过；记录秒数不变。日志entropy为采样surprisal而非全词表熵，dev不是E1。
- 两例为同题不同采样；max2答对例的引用视图不支持目标描述，答案与依据分开记。全18个方法视图已看，本地caption_env与远端hash不同；只核几何回执，不声称远端逐像素相同。重放私有文件旧前缀strat仅为本次max2技术别名，未混入strat条件轨迹。
- max2使用L1索引3077可判题，GRPO+A使用L2索引3014题；同时变公式和索引。E1 error0、截断3、零裁3、缺答案28，各项可重叠。单训练seed，按题区间不覆盖训练seed不确定性。

[固定版本完整记录与指纹](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/127ee50190cc1fef767bf29d1686d48514e35425/results/sgv2_max2_20261105/REPORT.zh.md)

## strat · 本轮验收与限制（2026-11-05）

- 原训练独立退出码、每rank128个有限optimizer事件未取得；Runner32、tracker32及7个恢复文件非空，不能替代上述缺项。合并exit0；首次编排合并后遇旧Python缺少hashlib.file_digest，改用流式SHA，未重复合并。E1 exit0，tokenizer regex警告保留，未改冻结配置。
- E1零裁15、截断3、error0、无答案32条，均保留2208分母；计数可重叠。日志actor/entropy_loss是T=.7采样token surprisal，不是全词表熵；ppo_kl记录0.0不等于精确KL为0。
- 两个定向V*配对已审2/2对，双方12个turn、8/8张实际crop。case1 strat最终选项正确，但crop对象绑定与目标矛盾；case2 GRPO终答关系受支持，但此前亦有错误引用。答案和依据分别记录，不估计总体发生率。
- 本地重建的8个crop绝对框与记录匹配；本地caption环境哈希与远端header不同，未重建处理器最终图像张量，不声称远端逐像素重放。公开匿名配对/聚合验收不等于私有原始响应或训练梯度重放。

[固定版本完整记录](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/REPORT.zh.md) · [两例逐图记录](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc/results/sgv3_20261105/CASE_REVIEW.zh.md)

## DTPO · 观察证据与发布校正

- 在 V* 的新增、失去两层各固定一题，核对两方法共四条完整轨迹。一题中 DTPO 首裁同时包含人物和推车，另一次误裁树林后回到包含双方的视图；DAPO 的紧裁排除了参照人物，最终关系答错。另一题中 DTPO 第七裁已包含红白环，第八裁移到水面，最后弃答。DAPO 按选项计对，但其所引裁图只见橙色浮标。这两题不估计总体错误率。[样例与同键分母](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2c1f051db18ea629b3ad7f5c08fc1df432a54d09/results/dtpo_e1_20261103/RESULTS.zh.md)
- 同池 V* 实为 DTPO 387/448、DAPO 391/448，旧报告中“DTPO 最高”的表述已更正。DTPO 未记录策略分布熵；发布的 diff 使用实际 old/new log-prob 差。远端日志写出全部 2,208 条并落盘，结尾有 NCCL 退出警告；本次未取得独立 E1 进程退出码回执。已核本地与远端输出 SHA，原评分器复算一致。[流程及发布检查](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/2c1f051db18ea629b3ad7f5c08fc1df432a54d09/protocol/EXPERIMENT_LIFECYCLE.zh.md)

## SAPO-VLM（2026-11-02）

SAPO 同题观察中出现相邻行误读、正确选项伴随错误电路描述，以及从地铁站柱裁图声称读出电话的情况。审查涵盖四来源各一题、两组共八条轨迹。 [分源数据、曲线与逐图核对](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/main/results/sapo_vlm_20261102/REPORT.md)。

## PO最终验收与剩余证据边界（2026-10-31）

此前Ray内存中断已通过完整step20恢复完成两组32步，保留失败/恢复成本；科学参数不变。两组最终E1均exit0、2208唯一键/552题×4，header/输入代码hash/远端输出SHA已核。NCCL退出警告保留；tokenizer regex警告与旧运行相同，未据此声称影响为零。

新增24条E1定向逐图记录完成；[记录与限制](../logs/po_final32_20261031/audit_findings.jsonl)。SP手表题正确终答引用象皮视图、CA教堂题引用无可读年份的视图声称1855、SP薯片题为匹配选项替换数值均已核原句与实际crop。另有SP教堂题UNCLEAR按既定规则计错；拒答、解析、图像语义、终答正确分开。专业病理和小目标未判定项不填原因。

训练CSV只合并formal1 1–20与resume21–32，CA原21–23未保存分支单列。局部处理token不含共享前缀推理，嵌套时间不相加；最终验证/保存独立时间缺测不填0。现无参考标签支持precision/recall。下方10-30中断描述是历史快照。

本页分两部分：
- **一、实验细节**：[docs/01](01_overview.md) §1.3 所列发现背后的条件、数据范围和完整计数。
- **二、已知代码问题与修复台账**：原 2026-10-24 的台账，内容不变。

所有数字都是计数，没有因果结论。不含题目原文。

## 一、实验细节

### 1.1 题集与条件

题集是 obsbench 主池 935 题：V* 191、TreeBench 399、O3Bench 345。有分的为 934 题，Astra 有 1 题协议失败。

强模型 Astra（gpt-6-astra）在同一批题上跑了四个条件：

| 条件 | 做法 | 采样 |
|---|---|---|
| 正常 | caption v5.1 协议，裁图预算 8，temperature 0.7 | 1 次 |
| 禁止裁图 | 同上，裁图预算 0 | 1 次 |
| 换整图 | 原图换成同数据集另一题的图，题面不变 | 1 次 |
| 只给文字 | 只给题面与选项，要求给出最可能的选项 | 3 次 |

- 弱模型：Qwen3-VL-4B 的各个检查点，与 Astra“正常”条件用同一协议，只换生成模型（§1.2）。
- MME-RealWorld 子类准确率：来自漏斗池的全量运行。GLM-5.3-flash（effort high）、GPT-5.6-Sol（effort low）、GPT-6-Luna（effort low）各约 16,170 条。
- 以下统计只读已有结果文件，没有调用模型。

### 1.2 4B 各检查点的 caption 协议轨迹

设置：
- 题集：V* 191、TreeBench 399、O3Bench 345。
- 协议与强模型 Astra 的同题运行相同：caption v5.1、裁图预算 8、temperature 0.7、top_p 0.9、每轮 max_tokens 4096、格式重试 2 次。只换生成模型。
- 4B 检查点用 vLLM 0.11.0 在云端服务，每个模型一张卡。图像按 sha256 与 Astra 运行的输入逐张核对：935 / 935 一致。
- 技术失败：0。
- Astra 一列是对已有运行用同一统计脚本重算的。

| | Astra | SFT | 无 SFT | 无 SFT + GRPO |
|---|---:|---:|---:|---:|
| 答对 / 有分 | 807 / 934 | 412 / 931 | 4 / 37 | 5 / 40 |
| V* | 187 / 191 | 165 / 191 | 0 / 16 | 1 / 22 |
| TreeBench | 300 / 399 | 171 / 399 | 3 / 7 | 2 / 8 |
| O3Bench | 320 / 344 | 76 / 341 | 1 / 14 | 2 / 10 |
| 终止：answer / abstain | 928 / 6 | 921 / 10 | 9 / 28 | 15 / 25 |
| 终止：protocol_violation / truncated | 1 / 0 | 0 / 4 | 893 / 5 | 893 / 2 |
| 不裁图直接作答 / 其中答对 | 756 / 655 | 454 / 156 | 0 / 0 | 0 / 0 |
| 含 invalid_bbox 的轨迹 | 0 | 0 | 768 | 785 |

- “有分”包括 answer 和 abstain，abstain 记 0；protocol_violation 和 truncated 不计分。
- 无 SFT 的 768 条 invalid_bbox 轨迹中，首个无效框的坐标都大于 1；其中 756 条四个坐标有序、落在 0–1000 范围内。无 SFT + GRPO 对应为 785 条，其中 763 条。
- SFT 答对的 412 题在无 SFT 下的情况：395 题无分，16 题答错，1 题答对。
- 裁图次数分布（题数）：

  | 裁图次数 | 0 | 1 | 2 | 3 | 4 | 5–8 |
  |---|---:|---:|---:|---:|---:|---:|
  | Astra | 758 | 108 | 32 | 27 | 7 | 3 |
  | SFT | 460 | 269 | 133 | 42 | 11 | 20 |
  | 无 SFT | 892 | 0 | 1 | 1 | 3 | 38 |
  | 无 SFT + GRPO | 885 | 0 | 2 | 3 | 1 | 44 |
第二批（同一协议、同一 935 题，技术失败 0）：

| 条件 | 答对 / 有分 | V* | TreeBench | O3Bench | 终止 |
|---|---:|---:|---:|---:|---|
| SFT + GRPO（第 36 步） | 454 / 930 | 170 / 191 | 176 / 399 | 108 / 340 | answer 921、abstain 9、truncated 4、protocol_violation 1 |
| SFT + GRPO（第 47 步） | 450 / 933 | 169 / 191 | 177 / 399 | 104 / 343 | answer 930、abstain 3、truncated 2 |
| 无 SFT + GRPO（无工具，第 47 步） | 3 / 11 | 0 / 5 | 1 / 2 | 2 / 4 | protocol_violation 924、abstain 6、answer 5 |
| 答案式 SFT + GRPO（第 47 步） | 0 / 0 | — | — | — | protocol_violation 935 |
| 答案式 SFT + GRPO（旧，第 160 步） | 0 / 0 | — | — | — | protocol_violation 935 |

- **SFT + GRPO 第 36 步**是训练中间的 checkpoint；第 47 步是训练结束时的 checkpoint（10-27 运行，技术失败 0）。
  - 第 47 步裁图次数（题数）：0 次 1、1 次 135、2 次 348、3 次 250、4 次 109、5–8 次 92；违规 0。换区域重裁后答对（action_recovery）111 条；第 36 步 72 条。
  - 裁图次数（题数）：1 次 128、2 次 397、3 次 234、4 次 97、5–8 次 79；0 次没有。
- **两个答案式模型**：每条轨迹都只有 1 步，输出形如 `<think>\n\n</think>\n\n<answer>B</answer>`。caption 为空、没有步骤头，按 v5.1 记为 protocol_violation，不计分；最后一步含 `<answer>` 的 935 / 935。
- **无 SFT + GRPO（无工具）**：含 invalid_bbox 的轨迹 777 条。

### 1.3 答对是否来自看图（Astra，主池）

| 量 | 结果 |
|---|---|
| 换整图后仍作答的 222 题中，终答等于原 gold | 52 / 222（23.4%），其中 22 题只给文字也三次全对 |
| 换整图后弃权 | 713 / 935（76.3%） |
| 正常条件下不裁图就答对的 655 题中，只给文字三次全对 | 263 / 655（40.2%） |
| 同上，只给文字三次全错 | 315 / 655（48.1%） |
| 只给文字三次全对 | 335 / 934（36%） |

逐题按三个条件交叉（934 题有分）：

| 只给文字 3/3 | 禁止裁图 | 正常 | 题数 |
|---|---|---|---:|
| 对 | 对 | 对 | 301 |
| 错 | 对 | 对 | 449 |
| 错 | 错 | 对 | 46 |
| 对 | 错 | 对 | 11 |
| 错 | 错 | 错 | 92 |
| 对 | 错 | 错 | 23 |
| 错 | 对 | 错 | 12 |

### 1.4 什么时候需要裁图（Astra，正常 vs 禁止裁图）

| benchmark | 正常 | 禁止裁图 | 仅正常对 | 仅禁止裁图对 | 都错 | 正常条件下未裁图 |
|---|---|---|---:|---:|---:|---|
| V* | 187/191（97.9%） | 178/191（93.2%） | 9 | 0 | 4 | 161/191 |
| TreeBench | 300/399（75.2%） | 294/399（73.7%） | 14 | 8 | 91 | 351/399 |
| O3Bench | 320/344（93.0%） | 290/344（84.3%） | 34 | 4 | 20 | 245/344 |
| 合计 | 807/934（86.4%） | 762/934（81.6%） | 57 | 12 | 115 | 757/934 |

按原图长边分层：

| 原图长边 px | 题数 | 正常答对 | 禁止裁图答对 | 正常条件下未裁图 |
|---|---:|---:|---:|---:|
| 1024–2048 | 132 | 113（86%） | 112（85%） | 122 |
| 2048–4096 | 604 | 512（85%） | 496（82%） | 529 |
| 4096–8192 | 170 | 155（91%） | 133（78%） | 97 |
| ≥8192 | 28 | 27（96%） | 21（75%） | 9 |

另外两种分层，正常与禁止裁图的准确率差都没有单调趋势：
- 按 GT 框面积占比分层；
- 按 GT 在缩略图中的短边像素分层。缩略图中短边 <16 px 的只有 39 题。

### 1.5 输入尺度

- 原图长边：中位数 2,250 px，最大 13,285 px。
- 送入模型的整图长边集中在 1,596–1,736 px，其中 1,708 px 的有 425 题。
- 送入尺寸与原图的比例：中位数 0.759，最小 0.164。
- Astra 共裁图 297 次：296 次裁自原图，1 次裁自已有的裁图。
- 各模型实际使用的视觉 token 数未测，结果文件里只有像素尺寸。

### 1.6 多步与回看（Astra vs SFT）

| 裁图次数 | Astra 答对 | SFT 答对 |
|---|---|---|
| 0 | 655/757（86.5%） | 156/458（34.1%） |
| 1 | 92/108（85.2%） | 176/268（65.7%） |
| 2 | 27/32 | 53/133（39.8%） |
| 3 | 24/27 | 20/42 |
| ≥4 | 9/10 | 7/30（23.3%） |

- 裁图 ≥2 次的轨迹中，有某一步引用了更早的裁图（不是最新那张）的条数：
  - Astra：64 / 69，其中答对 56；
  - SFT：89 / 205，其中答对 31。SFT 的全部多步轨迹答对 80 / 205。
- 行为标签与答对（只是标签计数，不代表真的回看了）：
  - Astra：fallback 5 / 8，re_examine 40 / 52；
  - SFT：fallback 14 / 33，re_examine 72 / 180。

### 1.7 题型与场景

主池按题型（答对数）：

| 题型 | Astra 正常 | Astra 禁止裁图 | 只给文字 3/3 | SFT |
|---|---|---|---:|---|
| V* direct_attributes | 113/115 | 105/115 | 27 | 102/115 |
| V* relative_position | 74/76 | 73/76 | 34 | 63/76 |
| O3Bench chart | 153/163 | 134/163 | 43 | 34/160 |
| O3Bench map | 167/182 | 157/182 | 83 | 42/181 |
| TreeBench OCR | 59/65 | 58/65 | 33 | 41/65 |
| TreeBench Perspective Transform | 61/85 | 57/85 | 9 | 15/85 |
| TreeBench Comparison | 24/44 | 26/44 | 14 | 15/44 |
| TreeBench Ordering | 40/57 | 40/57 | 15 | 13/57 |
| TreeBench Contact and Occlusion | 29/41 | 27/41 | 19 | 20/41 |
| TreeBench 其余 5 类 | 87/107 | 86/107 | 58 | 67/107 |

MME-RealWorld 子类准确率（漏斗池全量）：

| 子类 | GLM high | Sol low | Luna low |
|---|---|---|---|
| Perception / OCR with Complex Context | 95% | 94% | 88% |
| Perception / Diagram and Table | 94% | 93% | 88% |
| Perception / Remote Sensing | 78% | 77% | 57% |
| Perception / Monitoring | 57% | 49% | 33% |
| Perception / Autonomous Driving | 51% | 48% | 29% |
| Reasoning / OCR | 85% | 85% | 70% |
| Reasoning / Diagram and Table | 89% | 89% | 85% |
| Reasoning / Monitoring | 58% | 53% | 26% |
| Reasoning / Autonomous Driving | 50% | 44% | 29% |

### 1.8 无 SFT → SFT，同题配对

| 无 SFT \ SFT | 对 | 错 | 无分 |
|---|---:|---:|---:|
| 对 | 1 | 3 | 0 |
| 错 | 16 | 16 | 1 |
| 无分（协议失败 / 截断） | 395 | 500 | 3 |

- 无 SFT 有分的 37 题中，无 SFT 答对 4 题，SFT 答对 17 题。
- 其余 898 题在无 SFT 下无分。

### 1.9 还没算的

以下几项需要逐图复核或新的运行：
- 断言属实率；
- 过程错误 × 终答的列联表；
- 步数上限曲线；
- VisualProbe、HR-Bench；
- Mini-o3 对照；
- 修正坐标约定后的无 SFT。

### 1.10 强 / 教师模型失败卡（定向审查，2026-10-26）

**范围**
- 本轮新审 362 条轨迹，逐图审查：
  - gpt-6-astra 200 条（effort 未标 188、high 12）；
  - gemini-4-argon-high 12 条；
  - gemini-3.8-flash-high（effort low）150 条，来自原暂停队列。
- 弱模型没有新增逐图审查，只复用已有的 36 条记录。
- 另复用教师模型的既有审查 1,254 条（按 SHA 去重）。其中提取出事件 448 个；还有 779 个旧错误原子没有编码，不能当作“没有发生”。
- 样本是按错误与行为信号挑出来的，下面的比例不能当作模型错误率。
- 视觉判断由模型审查，再由主审抽核，不是人工 gold。

**新审结果**

| 模型 | 新审 | 有确认事件 | 无确认事件 | 无法判定 |
|---|---:|---:|---:|---:|
| gemini-3.8-flash-high | 150 | 58 | 58 | 34 |
| gemini-4-argon-high | 12 | 8 | 2 | 2 |
| gpt-6-astra | 200 | 21 | 102 | 77 |
| 合计 | 362 | 87 | 162 | 113 |

- 87 条有确认事件的轨迹中：
  - 32 条只有工具 / 执行层（L0）事件；
  - 55 条涉及取景、读取、绑定或推导（L1–L4）。
- 新事件共 98 个：L0 43、L1 14、L2 12、L3 12、L4 17。
- 有确认事件、且终答得分为 1 的轨迹有 20 条。

**分层**

| 层 | 内容 |
|---|---|
| L0 | 协议 / 工具执行：坐标约定、x/y 写反、非法框、格式、中断 |
| L1 | 取景 / 搜索：裁到别处、重复同框 |
| L2 | 读取：字、数、颜色、数量读错 |
| L3 | 绑定：读数挂到错误的行、列、对象 |
| L4 | 推导 / 一致性：结论与已读事实不符、前后冲突、所引视图不含所称内容 |
| L5 | 终答映射：推导正确但选错字母 |
| L6 | 停止 / 成本：证据已足仍继续裁 |

**24 张失败卡**（命中轨迹数分两列：旧审提取 / 本轮新审）

| 卡 | 现象 | 旧审 | 新审 | 证据状态 |
|---|---|---:|---:|---|
| FC-L0-01 | 请求中的 x/y 轴顺序互换 | 1 | 17 | 教师有；弱侧未建立分母 |
| FC-L0-02 | 坐标值不符合接口尺度 | 22 | 0 | 两侧均有 |
| FC-L0-03 | 调用或轨迹中断、没有终答 | 52 | 20 | 两侧均有 |
| FC-L0-04 | 动作格式不满足执行协议 | 2 | 1 | 两侧均有 |
| FC-L0-05 | 框端点次序不合法 | 5 | 5 | 教师有；弱侧未建立分母 |
| FC-L1-06 | 请求的取景目标与返回区域不符 | 165 | 14 | 教师有；弱侧未建立分母 |
| FC-L1-07 | 重复返回相同视图 | 3 | 0 | 弱有；教师侧未建立分母 |
| FC-L2-08 | 可区分对象数量读错 | 8 | 4 | 教师有；弱侧未建立分母 |
| FC-L2-09 | 明确视觉读数与复核读数不符 | 10 | 6 | 两侧均有 |
| FC-L2-10 | 否认输入图中可见的对象 | 0 | 2 | 教师有；弱侧未建立分母 |
| FC-L3-11 | 读数或对象挂到错误目标 | 21 | 12 | 两侧均有 |
| FC-L3-12 | 同一实例被重复计数 | 5 | 0 | 教师有；弱侧未建立分母 |
| FC-L4-13 | 引用未提供的标注作为依据 | 32 | 0 | 教师有；弱侧未建立分母 |
| FC-L4-14 | 未决约数被写成精确总数 | 10 | 1 | 教师有；弱侧未建立分母 |
| FC-L4-15 | 算式与所得数值不一致 | 8 | 0 | 教师有；弱侧未建立分母 |
| FC-L4-16 | 后续断言与已记事实冲突 | 25 | 1 | 两侧均有 |
| FC-L4-17 | 结论不随已读取的关系或数值成立 | 0 | 13 | 教师有；弱侧未建立分母 |
| FC-L4-18 | 局部未见被写成全图不存在 | 3 | 0 | 两侧均有 |
| FC-L4-19 | 静态线索被写成确定运动状态（旧审证据不足以判断） | 49 | 0 | 教师有；弱侧未建立分母 |
| FC-L4-20 | 没有题意依据却选择最近选项 | 2 | 0 | 两侧均有 |
| FC-L4-21 | 终答偏离自己已确认的证据 | 1 | 0 | 教师有；弱侧未建立分母 |
| FC-L4-22 | 所引视图不包含声称的内容 | 10 | 2 | 两侧均有 |
| FC-L5-23 | 正确读取与推导后选错选项 | 1 | 0 | 教师有；弱侧未建立分母 |
| FC-L6-24 | 证据已足或已声明足够后仍继续裁图 | 3 | 0 | 两侧均有 |

“未建立分母”的意思是这一侧没有做过该卡的阴性核对，不等于这一侧没有这种失败。

**8 个同题强弱对照**（Astra 与 4B 检查点做同一道题）

结构分母（全部 935 题）：

| | Astra | 无 SFT | 无 SFT + GRPO | SFT |
|---|---:|---:|---:|---:|
| 含 invalid_bbox 的轨迹 | 0 / 935 | 768 / 935 | 785 / 935 | 0 / 935 |
| 首次实际裁图为整图 / 至少执行过一次裁图的轨迹 | 0 / 177 | 41 / 43 | 48 / 50 | 0 / 475 |

| 题号 | 弱侧记录 | Astra 记录 |
|---|---|---|
| o3bench_000 | SFT 第 2 轮把图例读数改对，终答未随之更新；无 SFT / 无 SFT + GRPO 也有误读，并协议失败 | 读数、位置核对一致，终答与所读内容一致 |
| o3bench_229 | SFT 把一个车型的数值挂到另一个车型，算出的值不在选项中，选了最接近的选项；无 SFT + GRPO 有局部修正，后续计算与引用不成立 | 数值、计算链与终答一致 |
| o3bench_114 | SFT 终答正确，所引视图不包含完整路线 | 原图上的起点、终点与路线均核对 |
| o3bench_319 | SFT 把 EBIT 行当 EBITDA 行，终答碰巧正确 | 表格行与数值核对一致 |
| treebench_253 | SFT 读对局部白牌，未核实目标就弃权；无 SFT / 无 SFT + GRPO 没有有效的局部返回 | 目标标志核对一致 |
| vs_075 | SFT 终答颜色正确，所引视图不足以确认目标背包；无 SFT 8 次裁回整图；无 SFT + GRPO 无有效动作 | 视图包含目标，结论有支持 |
| vs_000 | 无 SFT / 无 SFT + GRPO 第 1 轮的材质描述与图相符，但框坐标违反协议；SFT 裁到目标并答对 | 有依据 |
| treebench_373 | SFT 依据不足就判断远近；无 SFT 裁到别处仍称已确认；无 SFT + GRPO 说“无需再裁”后又裁 | 判为无法裁决：图中目标完整，但现有信息无法确定真实距离先后 |

- 这 12 道同题里，强、弱两侧都有的同卡实例，没有建立。
- “强有弱无”的实例没有：弱侧在提前协议失败的情况下，后续能力属于未观察。
- 不在这 12 题里的 Astra o3bench_005：先把 75 读成 175，补看后改正，终答正确。

**可补充片段入口（未入库）**
- 只列了 4 条来源：
  - Argon mme_realworld_07597：x/y 互换后精确改正，读数正确，终答选错；
  - Gemini mme_realworld_12090：12→13 的改正有新图支持，末轮引用了不存在的标注；
  - Sol mme_realworld_13362：新图显示骑行，模型修订类别并更新总数；同图已在 A 库；
  - Astra o3bench_005：属于评测池，只作诊断，不进 SFT。
- SFT 新增 0 条，gold 修改 0 处，没有新的训练或评测。

**停止与剩余**
- 分三批补审（PC1–PC3）：PC1 新卡 0、有 2 个 case 升级为卡（x/y 互换、非法动作）；PC2、PC3 都是新卡 0、升级 0。
- 连续两批没有新增，按规则停止。这只说明在当前选样和分类定义下没有新增。
- 原暂停队列 1,177 条，本轮补审 150 条，剩 1,027 条。
- 弱模型剩 2,769 条没有逐图审查。

## 二、已知代码问题与修复台账（2026-10-24）

来源：2026-10-23 的全链路代码审查。审查覆盖训练、评测、数据、Mini-o3，以及其他 baseline 的源码；只读，没有改动任何运行。

这些都是我们自己实现或配置上的问题，由我们负责修复。每修好一项，就在这里记下修复方式和验证结果；**新结果只能来自已经修复的代码**。

旧结果全部保留，不覆盖。审查**没有**发现“所有历史结果都无效”：E1 与 8k 题池之间没有 UID 或首图路径的直接重合；V* 112 题留出集也和下面 I5 的 67 题不重合。

状态：`open` 未修 · `fixed` 已修并验证 · `noted` 不改代码，只在报告里写明口径。

### 评测（无 SFT 的三个基线）

| ID | 问题 | 影响 | 修复方式 | 状态 |
|---|---|---|---|---|
| I1 | `eval_base.py` 在一轮里遇到多个 `tool_call` 时只执行第一个。120 条轨迹、130 轮受影响 | 无 SFT（原生 zoom）低估 | 按顺序执行该轮全部调用，并计入总预算；重跑 无 SFT（原生 zoom） | fixed（代码）；无 SFT（原生 zoom） 待重跑 |
| I2 | caption zero-shot 遇到越界 bbox 时，仍裁出角落区域继续执行。1,047 条轨迹、3,451 轮越界 | 无 SFT 的 .033 混入了评测器错误 | 拒绝非法调用，返回可恢复的错误信息；任务准确率与协议有效率分开报告 | fixed：`caption_env.valid_bbox`，训练与评测共用 |
| I3 | 三条基线预算不同：无 SFT（无工具）/ 无 SFT（原生 zoom） 每轮 2,048 token、上下文 32,768；无 SFT 每轮 640、上下文 11,264。无 SFT（无工具） 有 199/2,208 条被截断 | 三个点不是同等条件下的比较 | 统一可比的预算档位，记录实际消耗和截断；图上标出预算 | fixed：统一为 32k 上下文 / 8,192 累计生成 |

| I13 | （Codex 复审发现）无 SFT（无工具） / 无 SFT（原生 zoom） / 无 SFT + GRPO（无工具） 的题面取自 `extra_info.question`，这是截到 200 字的摘要：无 SFT + GRPO（无工具） 训练集 2,599/8,000 题被截短，其中 971 题缺少正确选项；E1 中 165/552 题受影响 | 旧 无 SFT（无工具）/ 无 SFT（原生 zoom） 分数不能代表完整题面条件 | 从 `env_head` 恢复完整题面（`full_question.py`）；8,552 条全部校验通过 | fixed；无 SFT（无工具）/ 无 SFT（原生 zoom）待重跑 |

修复代码：`pipeline/grpo/v51fix/`（训练）、`pipeline/eval/baselines/`（评测），以及 `pipeline/grpo/scripts/grpo_v51fix*.sh`。

### 数据与划分

| ID | 问题 | 影响 | 修复方式 | 状态 |
|---|---|---|---|---|
| I4 | SFT 验证集是先按轮展开、再随机切分的：140 条验证行中，有 92 条的同题其他轮在训练集里 | SFT 验证 loss 不能证明泛化 | 先按原图族 / 题目分组，再展开切分；现有 checkpoint 只用独立评测来评价 | open |
| I5 | 8k RL 题池含 700 道 MMMU-Pro 官方 test 来源题；SFT 已见过官方 V*（191 题）中的 67 题 | 不能把完整的官方 MMMU-Pro / V* 称为未见测试集 | 冻结题目和图像族的划分，正式表只用排除后的独立测试集 | open |
| I14 | obsbench 题目 treebench_330：题面有 A–D 四个选项（其中 B 选项写成行内的 “B.”），gold 为 D，但解析出的 `n_options` 为 3，评分器按 3 个选项把 D 判 0 | Astra 与 4B 各条件在该题上的分数都受影响（1 / 935 题） | 未改评分、gold 或已有结果；只记录（2026-10-26 失败卡审查发现） | noted |

### 训练（影响当前 SFT + GRPO）

| ID | 问题 | 影响 | 修复方式 | 状态 |
|---|---|---|---|---|
| I6 | 整条轨迹的 loss mask 被清零后，生成 token 按 `mask.sum()` 统计，记成了 0 | 训练成本被低估 | 生成账本与 loss mask 分开，累计每轮完整的 input + output | fixed：去掉 mask；每条轨迹记录 gen / proc token |
| I7 | `TRAIN_MAX_CROPS=6` 要在第 7 次裁图**执行之后**才终止；而且这个上限同时作用于验证 | 多做一次无用裁图；验证条件与旧 run 不同 | 在执行前检查上限；训练和验证的预算分开配置 | fixed：6 裁上限整体删除，回到原协议的 8 裁 |
| I8 | `save_model_only=true` 保存的 checkpoint 与 EasyR1 的完整 resume（需要优化器状态）不兼容 | 大规模训练中断后无法完整续训 | 至少保留最新一份完整 checkpoint | fixed：完整 checkpoint（续训的 GPU 验证进行中） |
| I9 | 一个 mini-batch 全部被 mask 时，loss 分母为 0，代码没有保护（尚未观察到触发） | 可能出现 NaN | 所有 rank 一致跳过空 mini-batch，并记录次数 | 不再适用：mask 已删除 |
| I10 | `grpo_m2g.sh` 的文件头注释仍写 256×16、100 步、4 卡 | 读者会误解实际规模 | 同步注释；以实际展开的配置为准 | fixed |

### 报告口径

| ID | 问题 | 修复方式 | 状态 |
|---|---|---|---|
| I11 | 旧 docs/39（已归档）原文写“训练算法和 Mini-o3 一样，只差四项”。不成立：Mini-o3 有动态组筛选（rejection sample）、每轮 8,192 token 预算（我们是 640）、不同的 loss 聚合，而且它的 6 个生成轮最多只成功裁图 5 次 | 旧 docs/39 已改正后归档 | fixed |
| I12 | 旧结论“RL 学不出”“只剩信用分配”“精度持平”等表述过强 | 已全部归档，不再作为依据 | noted |

### 外部 baseline 源码（接入前要处理）

- **Mini-o3**：工具解析对 bbox 文本直接调用 `eval()`；硬编码了 Qwen2.5 的 token ID。适配时改为字面量解析并做范围校验。
- **DeepEyes**：工具 schema 的 required 字段与 `bbox_2d` 不一致；不保存每轮的 token 用量。
- **Pixel-Reasoner**：取值含 1.0 的归一化 bbox 会被当成像素坐标；训练工具错误标志的跨组索引少了偏移量。
- **AdaptVision**：默认评测不开工具；`max_tokens` 被硬编码为 1600。
- **CounterCredit（本地适配）**：成本表把 GPU 数写死为 2，并且把日志行数当成更新次数。

完整证据（文件行号、版本、失败样例）在本地审查目录 `lark/full_audit_20261023/`，未公开。


## 10-29 补充：同题轨迹复核

[证据包](../data/review_k8_20261029/README.md)含旧12病例及新2病例，34次记录、去重30条轨迹，单一模型复核者、定向抽检。这里只列观察，不解释原因、不据此推导发生率。

| 题号 / 采样 | 条件 | 可核对的观察 |
|---|---|---|
| mme_10136 / 0 | 五个32步模型、DAPO/GSPO40 | 多组读取到实际值，但题目限定预算列；不是所有情况都属于数字识别失败。Base组另有缺失协议动作，未形成合法终答。 |
| mme_10136 / 0 | DAPO40 | 第一次框未包含所述列，下一轮却称裁图显示该列；再次扩大仍未包含预算列。 |
| vstar_82 / 0 | GRPO32 | 首裁已有目标，后续离开目标，最终答案正确，但所引末次视图没有该目标。 |
| vstar_82 / 0 | DAPO40 | 首裁落空后恢复，之后又偏离，最终回引早期包含目标的视图答对。不能概括成“8次都没看见”。 |
| vstar_82 / 0 | GiGPO32 | 颜色判断错误，同时把该颜色映射到不对应的选项，两项错误分别有证据。 |
| vstar_82 / 0 | Base+GRPO32 | 非法框未执行，加上缺失think块；只记录baseline结果，不单独改变其协议或奖励。 |

完整逐轮文字、执行框、图像SHA与复核范围均在证据包；公开不附benchmark图片，需在本地重建。所有评测轨迹仅作评测和审查，不进入SFT。分数正确并不能自动覆盖这类过程错误。


## 10-29 晚间：协议与审查口径

- **外部原生接口不等于官方配置复现**：固定版本DeepEyes `eval_vstar.py`（11d20c6）为temperature0、每轮10240 token；旧E1为temperature.7、累计8192、上下文32768，同轮tool+answer/无tool无answer/length终止分支也有差异。Mini-o3（2c5a0de）README示例Avg@32，旧E1为Avg@4。提示常量逐字相同，不足以确认整套协议相同。保留旧分数，未静默改协议重跑。固定原文：[DeepEyes](https://github.com/Visual-Agent/DeepEyes/blob/11d20c6be32b2cf62c914e0c73a06db2f9a7e3a1/eval/eval_vstar.py)、[Mini-o3](https://github.com/Mini-o3/Mini-o3/blob/2c5a0dedb5279eff2c0e6049aac05de97bf7a2b3/README.md)。
- **数字答案与选项字母**：worldbench_362/sample2/decision原文先算14−12=2、最终输出数字6；既定字母提取器返回None，而6是GT选项B的内容。分别记计算矛盾与格式，未将该条自动改为正确；协议check_errors为空也不代表评分器能抽取字母。
- **review摘要截短与实际输入**：test_Manage_234的review.question是摘要；本次从env_head恢复完整题面，不能将摘要截短直接报告成模型输入缺失。审查证据不等于重新捕获了运行时prompt。
- **可视回放范围**：按执行框与各runner的PIL处理重建原图/实际crop，记录图像SHA；未重放processor张量。文字工具请求不等于实际执行，不能把全图仍可见的情况写成只看到了crop。
- **协议标记与得分**：v53 decision至少一轮标记17.66%，control0.50%；训练v5.2i、E1 v5.1。未据此判定掉分原因，也未为某组放宽规则。外部caption标记不适用，不填0。

[96条同题审查](../data/joint_review_20261029/README.md)包含答对但引用不支持过程、轴/对象绑定与符号读取、计算矛盾、重复裁图及截断实例。定向病例不代表总体率，音乐理论等未判定项保留。没有新的算法归因或奖励设计。

## PO正式运行的中断与当前测量边界（2026-10-30）

- 两组正式run均exit1；Ray日志明确记录主机内存阈值触发worker终止。SP20完整步、CA23完整步；双方step20双rank恢复文件保留。内核OOM计数为0不否定Ray主动终止事件。未盲目重启、未改损失/奖励/主数据。
- `po_aux_grad_norm`在正式运行关闭独立梯度差测量后为空；实际局部loss、主/合并梯度记录有限，不把空NaN列当成训练数值异常。
- rollout日志step是生成调用号，updates是准备批次；完整步骤以Runner更新结束日志为准。tracker best字段沿用step0验证，不能当step20新验证。
- 新增6条训练局部续写视觉审查与原96条E1审查独立计数；同图重建非processor张量回放。报告和缺测项见[PO阶段审查](../logs/po_review_20261030/REPORT.md)。
