# 变更记录

**2026-12-30**　补充[8B Fast Mask 与 TRACE 延迟信用方案](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/README.md)及[回拨份额复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/ab027da1bba0f8389cebd6b26cf1bc175eb29f98/results/trace_share_20261230/EVIDENCE.zh.md)。未新增训练或轨迹。

**2026-12-30**　新增[四状态证据互补构造与算术检验](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/239b0bee908b087eadcc2a727f82ce01fcfafc35/results/immediate_delay_20261230/FOUR_STATE.zh.md)，未新增模型测量。

**2026-12-30**　同步 [Fast Mask 与单框延迟增益的构造和复算](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/7424ade1d7122e089785beb75e662ff2011c89ac/results/immediate_delay_20261230/README.md)。保留此前训练与 AUROC 记录。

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

## 2026-12-24 · 同步 51 步评测日志

[实验日志与公式](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md) · [逐榜](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/benchmarks.png) · [训练曲线](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/training.png) · [熵](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/figures/entropy.png) · [本地指标](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d67830ccb7fb340daf4e4fee8872535495fe6a2d/results/pair_credit_51_20261224/REPORT.zh.md#local)

补入两臂 B11 配对结果、训练曲线、熵、逐刀公式和本地首图诊断的固定版本入口。快照与评分器保持原样。

## 2026-12-03 · 核心行为 Audit

**2026-12-03 · Conditional Continue 核心行为 Audit（现行口径）：** [构造、核心指标与同题模型实测](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/8c6acb4c130e1bcdc55a3a3aace77d3ba31c511d/results/core_behavior_testbed_20261203/REPORT.zh.md)。冻结 O3Bench 原子事实 12 家族 C/B/M/T 四态、B5、每态 n=8；以终答 pass@1/8、首轮继续请求、合法完成、零预算请求和成本计分。参考框仅构造状态。12-02 几何代理已归档，不再作为能力指标；历史原始记录不删除。API 与原生 Caption 分开协议解释。

追加： [九模型同题复测及自然九榜](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/1064542c24feeb8fc1a15b40bfb44f5c5a4c93ca/results/core_behavior_testbed_20261203/EXTRA_MODELS.zh.md)。六个额外模型-接口条件2376槽全部完成，分数独立复算；原生 Qwen Caption 协议失败另列，JSON 对照不混同。

## 2026-12-02 · Conditional Continue 最终指标与七模型 Gap

[五组指标与完整报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a04450828ff870f1ea1e757125b0fbbeb66e00de/results/conditional_continue_metrics_20261202/REPORT.zh.md) · [严格表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a04450828ff870f1ea1e757125b0fbbeb66e00de/results/conditional_continue_metrics_20261202/table_gap_strict.csv) · [兼容表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/a04450828ff870f1ea1e757125b0fbbeb66e00de/results/conditional_continue_metrics_20261202/table_gap_compat.csv)。固定45家族及独立30同题配对，七模型全部完成。Standard GRPO 的 CCD 63.16%，CER-blur 18.88%、CER-miss 0.42%；同题 CRS 6.67%、CSR +10.30 pp（双裁27/30），W错误事实修正2/7。仅发布聚合与纯CPU实现，未新增训练或API；原始轨迹和图像留存私有。

## 2026-11-28 · LOOK/STOP 汇报格式整理

[简化版三项 Oracle 说明](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/4573a6258a579dc01ba3e8fde3de72dcbde85e91/results/4b_history_20261128/LOOK_STOP_RESEARCH_FOCUS.zh.md)：删除容易出现渲染问题的公式与扩展设计讨论，保留具体的模型行为、对照和实测结果；原始数据与校验附件不变。

## 2026-11-28 · LOOK/STOP 研究主线汇报

[设计仓报告与三项 Oracle 交叉复核](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/92a79b608651feabc0be8c1e17cd680e3b2a4aed/results/4b_history_20261128/LOOK_STOP_RESEARCH_FOCUS.zh.md)（固定 commit `92a79b608651feabc0be8c1e17cd680e3b2a4aed`）。以匹配首裁 Commit/Re-examine 对照为主证据，最佳前缀及独立八抽覆盖为补充；新增四格转移、开放题分层、行为遵从及样本重叠统计。未新增推理或训练，候选主线效果尚待独立验证。

## 2026-11-28 · Oracle 1–8 全部完成

[设计仓完整报告及聚合数据](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/f598f0602612995dd491d637cbe6116e69a8b851/results/4b_history_20261128/ORACLE_1_8.zh.md)（固定 commit `f598f0602612995dd491d637cbe6116e69a8b851`）。360 个去重题目，3,301 个完整 oracle×UID×arm×draw 请求，四卡分片与冻结清单一致；涵盖文本去污染、行为头、采样覆盖、8B 读栈、参考窗、最优前缀、剪枝与空间锚定。只发布聚合、设计和校验回执，逐题轨迹与图片留在私有服务器。

## 2026-11-28 · Formal B11 严格全量十模型

[设计仓完整报告、聚合表及来源证据](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/063b6fc42053d4729455f24e2fdd5fc38bf03fc6/results/4b_history_20261128/FORMAL_B11.zh.md)（固定 commit `063b6fc42053d4729455f24e2fdd5fc38bf03fc6`）。10个模型各8,296题；核对82,960个唯一 model×UID、110项聚合行、1,800项裁图分布以及同UID B5变化。正式结果全部使用真实 B11 推理；旧 B5 和快速混合快照不覆盖。仅索引聚合，原题、逐题轨迹、原图与机器路径不发布。

## 2026-11-28 · 快速混合 B11 四组补评

[设计仓独立报告与数值表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/d4eb75e4e53c081e3cac42bf7ebb26ee6a177bbe/results/4b_history_20261128/QUICK_MIXED_B11.zh.md)（固定 commit d4eb75e4e53c081e3cac42bf7ebb26ee6a177bbe）。四组每组8,296题，服务器原聚合字段、混合选择构成及0–11裁分布已归档；B5 不变，Formal B11 不混入。本次不启动或干预评测。

## 2026-11-28 · B4/B1 行为样本库

[设计仓固定报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/b50e8908675e1cb75caf0bea43656b2b10d58fbe/results/4b_history_20261128/B4_B1_BEHAVIOR_REGISTRY.zh.md)（commit b50e8908675e1cb75caf0bea43656b2b10d58fbe）。旧CrossBench-100补40正例/混合对照；题型切片并集887个唯一UID，保留完整正确与错误统计、实际框覆盖及协议行为。没有新推理或修改 gold。

## 2026-11-28 · CrossBench 共同失败诊断

[报告与聚合表](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/0a336450501661efb6cdda13bb353d8cf88e44db/results/4b_history_20261128/CROSSBENCH_GAP.zh.md)：设计库固定 commit `0a336450501661efb6cdda13bb353d8cf88e44db`。对既有九项B5五模型严格评分反查，筛得100道不同原图的共同失败诊断题（94题主集，59题计数/算术）。没有新评测，机制未验证。

## 2026-11-28 · Recover、协议关键词和完整 B5

设计仓固定 commit `c0512d31215dd43af1631d864eb8f1b66089db07`：[当前方法谱系](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/METHODS_AND_RECOVERY.zh.md)（明确几何、分段信用和采样等机制的重叠，及历史 STOP/Recover 的零训练诊断）；[逐题聚合 B5](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/c0512d31215dd43af1631d864eb8f1b66089db07/results/4b_history_20261128/B5_BEHAVIOR.zh.md)（41,480 条轨迹，关键词、裁图、成本、分榜与配对）。TreeOPO B5 终点已经核实；B11 待评。

## 2026-11-28 · 4B 历史曲线与各设计标签

README、docs/01、docs/02 同步设计库固定 commit `9049f4f6022ec1165b61ff7baec65791e9cebedb`：[报告](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/9049f4f6022ec1165b61ff7baec65791e9cebedb/results/4b_history_20261128/REPORT.zh.md)、[方法标识](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/9049f4f6022ec1165b61ff7baec65791e9cebedb/results/4b_history_20261128/DESIGNS.zh.md)、[日志清单](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/9049f4f6022ec1165b61ff7baec65791e9cebedb/results/4b_history_20261128/source_inventory.csv)、[曲线总图](https://github.com/CrepuscularIRIS/vlm-rl-signal-design/blob/9049f4f6022ec1165b61ff7baec65791e9cebedb/results/4b_history_20261128/frozen_13k_training.png)。只使用现存服务器结果，未重新训练或评测。


## 2026-11-06 · 进入更新拆解 R / P

README 入口链接设计仓 `4fdb355989dd4b8c59336cf640433bdf110aad84` 的 results/entry_ab_20261106：GRPO 底座只改进入更新的组（R 回放补满、P 混合题追加一组），E1 两种口径、配对区间、训练曲线与成本。

## 2026-11-06 · E1 按 benchmark、不加权平均

README 入口加入设计仓 `12b5959e3e8ddd3863344c2811b2ca10925586e6` 的分 benchmark 结果：四个来源各自的准确率与不加权平均，每个方法相对自己的优化器底座（GRPO 或 DAPO）的配对差，来源内按题重采样区间。按导师 11-05“算平均分可以不用加权”“超过所用的 optimizer 即可”。旧的按题数加权合并分数保留为参考列。

## 2026-11-05 · 设计仓图片修复

README、docs/01、docs/02改引设计仓 `127ee50190cc1fef767bf29d1686d48514e35425`：修复设计仓README中一张未展开占位符的差距图链接；family训练图纵轴改由5个直接对照决定，背景条件的离群点（如DTPO梯度范数614）不再压扁主曲线，并在图内列出；新增六条件分源图（与其他图同配色、每源标best）。

## 2026-11-05 · max2并入设计仓全表、GRPO差距拆分与图表修订

README、docs/01、docs/02改引设计仓固定commit `617cba2e2e4ded6e3bb852cf86ad40862c99b052`：设计仓README §1.4/§2.1–2.4/§三补入max2（公式、psi参考实现、总表/分源/配对/案例/训练log），表格粗体统一为该列最优；新增max2与GRPO同键差距拆分（按裁图数×来源）及图；全部图改为每条件唯一配色（此前A+B与GRPO同为蓝、strat与GSPO同为紫）；公开代码`sg/v2/reward_sg.py`替换为实际运行版本（含`CAPTION_SG_PSI=max`分支，此前快照缺该分支）。

## 2026-11-05 · max2固定终点、六条件配对与图表

更新README、docs/01、docs/02，引用设计仓固定commit `f81f739ff9a256e32cde4d9d6e080a1fd93c3e0f`：max2 E1 1404/2208（63.59%），六条件统一评分、分源四格、按题区间、首裁/后续裁/token与训练成本、同题不同采样的两例审查、含max2的family及诊断图。公开包32文件，匿名聚合与SHA验证通过；旧run快照保留。明确训练退出码/逐rank事件缺失、索引差异、本地重放版本差异及两项分析标签修正。

## 2026-11-05 · strat固定终点与全family图

更新README、docs/01、docs/02，链接设计仓固定commit `fb94bf8c3b7e5a941fd0d84a1229f7a0ca4e60fc`：strat E1 1399/2208（63.36%），三对配对四格/按题区间、分源与成本、两例逐图记录、含strat的family图及公开聚合验收。明确采样surprisal不等于全词表熵、训练退出码/逐rank事件缺口及本地重建边界；旧快照不覆盖。

## 2026-11-02 · DTPO 与实验交付规范

补入最终 32 步结果、同池 V* 排名修正、两题四条轨迹审查和九组训练曲线；[结果入口](docs/01_overview.md)链接固定版本的跨仓发布包。

2026-10-24 之前的全部记录已归档到 [docs/archive/README.md](docs/archive/README.md)，不再作为依据。

## 2026-10-24 — RL 题池改为 6k，与 SFT 不重合

- 题池 6,016 题（47 × 128，一遍 47 步），去掉与 A-SFT 题面、题面加选项或原图哈希相同的题；脚本 `pipeline/grpo/scripts/pool6k.py`、`sft_overlap.py`。
- 8k 题池的 B4/B6 在 17:57 停止，17:58 用 6k 题池重新启动。docs/01 §2.3、§2.4、§4、§5.2 已更新。

## 2026-10-24 — docs/01 改为实验报告

- 只写配置、正在进行的实验和统计结果；不写结论和原因解释；没弄清的写成问题。已填入 B2、B3 的 E1 结果。

## 2026-10-24 — 重新整理文档

- 当前文档从 01 重新编号：[docs/01 项目总览](docs/01_overview.md)（在做什么、设计、代码、实验矩阵、当前运行、后续实验思路）和 [docs/02 已知问题与修复台账](docs/02_known_issues.md)。
- 之前的全部文档、变更记录、旧 README 更新记录都合并到 `docs/archive/README.md`。
