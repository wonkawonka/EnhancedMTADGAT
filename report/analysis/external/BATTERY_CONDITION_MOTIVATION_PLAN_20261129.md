# 电池异常检测研究动机补充诊断实施方案

2026-11-29 · `battery-condition-motivation-v1` · 正式模型确定后的研究动机补充诊断

**资产核查已完成。** 三个正式冻结数据包已定位，27/27 组正式分数、评价对象映射和 P95 阈值核查通过。实验二可直接使用本地分数。实验一和三所需的 27 个权重包均已在正式归档索引中定位，现有正式结果缓存未包含这批权重包。本轮只核查资产和源码，全部诊断数值待执行。

协议逐单元绑定了正式任务、`scriptVersionId`、模型配置、权重、分数及其哈希。初始资产核查结论保留在下文，执行配置按用户确认更新为 `approved_for_diagnosis`。[执行协议](../../../configs/internal/battery-condition-motivation-v1.json)

## 资产与历史诊断

| 核查项 | 结果 | 执行前核对 |
| --- | --- | --- |
| 冻结输入 | LFP、NCM、Brand1 共 2.02 GiB，数据包 manifest 哈希与 27 组正式记录相符。核对了本地 NPY 头、长度、标签、映射、特征顺序、scaler 哈希和实体隔离 | 复用准备回执，核验实际挂载路径及输入文件哈希。本轮原值数组的全量哈希和逐点有限性沿用历史准备证据 |
| 正式分数 | 27/27 组 `metrics.json`、`validation_scores.npz`、`test_scores.npz` 与完成回执哈希一致。逐条匹配片段/实体映射，复算 Brand1 实体 Top5% 聚合，并用对象分数复算与核对原 P95 及总体正常 FPR | 诊断入口读取三文件和冻结映射，复用验证阈值和正常测试对象得分。通过总体 FPR 复核后再做分组 |
| 所选权重 | 正式索引中 27 个 `weights` 包合计 242.64 MiB。已匹配每个 `selected.pt` 的预期 SHA-256、任务及归档版本。本地正式单元和对应归档路径中，权重文件与权重包均为 0/27 | 按目标账号认证，核对精确版本的 Output 顶层及 `protocol_manifest.json`，显式分页至末页。定向拉取目标 `artifacts/` 权重包和必要 manifest，校验归档哈希、CRC、成员大小及 `selected.pt` 哈希。远端当前可取性待执行阶段核验 |
| 代码来源 | 27 组记录的正式提交均为 `17de2869a398071378a00c02b5f2c9abc3871b75`。当前 `reference_models.py`、`battery_data.py` 与正式记录哈希一致，三个参考快照逐文件通过哈希核查。正式 runner 原文件哈希可在该提交验证，当前版本的变动集中于 smoke 调用和 RCR 验证搜索，所核查的正式评分和聚合函数未变 | 将正式来源和新诊断代码分别记入运行回执。真实权重加载、首批输出与本次残差数值核验待做 |

资产依据为[冻结数据准备回执](../../../runs/external/battery_formal_preparation_20261113_v1/bundle_verification.json)、[正式三种子索引](../../../runs/kaggle_downloads/battery_multiseed_20261115/verified_results.csv)、[正式归档核验](../../../runs/kaggle_downloads/battery_multiseed_20261115/result_audit.json)和[参考快照版本](../../../external_baselines/reference_snapshots/provenance.json)。

历史冻结瓶颈诊断用旧 LFP、seed 3407、MTAD 32 点窗口和项目旧 TranAD 路径，包含故障检出与分数校准。充放电条件残差工作使用旧残差关系评分。六组冻结残差探针采用充放电与电流动态分层、步长 4 的抽样端点及训练 P95。复用这些工作的电流动态定义、按 VIN 归档思路和绘图布局；本方案三项核心诊断按下面的正式权重、正常数据和预定工况执行。实验二可避开重复推理。[冻结瓶颈诊断](../ch_frozen_bottlenecks_v2/README.md) · [充放电条件残差](../ch_condition_residuals/README.md) · [六组冻结残差探针](../rcr/RESIDUAL_ROUTER_PROBE_DETAILS_ZH.md)

## 实验协议

| 项目 | 本次取值或规则 | 为什么 | 依据 | 与既有正式实验的差别 |
| --- | --- | --- | --- | --- |
| 数据与标签 | CH-BatteryGen LFP/NCM 片段级标签，Brand1 车辆级标签。三个实验只纳入标签 0 的对象/片段。每个残差保留总压、电流、SOC、单体最高/最低电压、最高/最低温度七个变量 | 对齐正常运行分布和误报单位 | 用户指定、正式数据包 | 诊断对象限定正常，残差保留逐变量 |
| 划分与实体隔离 | 原冻结正常实体 70/10/20 划分，LFP/NCM 划分种子 3407，Brand1 划分种子 0。训练、验证、测试车辆交集为空 | 防止同车辆泄漏，对齐既有权重和分数 | 项目正式协议、当前映射核查 | 划分索引沿用，实验二只报告正常测试 |
| 清洗和归一化 | 原始采样顺序及冻结清洗值。模型按正式训练 MinMax 输入，scaler 由保留的正常训练真实点拟合，每点一次。残差以模型归一化尺度报告；工况特征从同一冻结值在原始尺度计算 | 保留模型输入与工况的物理含义 | 正式准备协议；工况特征取原始尺度为本方案约定 | 新增工况特征尺度及 OLS 训练标准化 |
| 诊断覆盖 | 全部正常片段按各自模型跨度确定性取窗，三个划分同规则，无额外窗口数量上限。以片段首点为起点，步长等于跨度，尾部不足一窗时留空。每窗一个真实末点 | 满足非重叠优先，控制相邻窗口重复 | 用户指定；尾部和起点为本方案约定 | 正式分数沿用原正式步长和末尾补窗；新取窗仅用于实验一、三 |
| 实现与种子 | ML4ITS MTAD-GAT、作者发布 TranAD、作者 Anomaly Transformer，冻结 `selected.pt`，3407、42、2026 | 将分析绑定到已定的正式权重 | 用户指定、正式源码和归档 | 新增诊断提取；沿用三种子与精度 |
| 轮数、早停及优化 | 本次模型训练 0 次。继承的训练参数、历史选权重规则见下表，诊断推理 batch 为 256 / 128 / 32，精度为 FP32 / FP64 / FP32，保持正式 TF32 关闭 | 复现实验输入和数值路径 | 项目正式配置，模型设置来源见正式协议 | 本次仅前向和正常训练窗上的 OLS 等统计拟合 |
| 评价 | 实验一、三使用末点有符号残差；实验二直接读正式对象得分，按正式 `score >= P95` 标记异常 | 分别回答正常重构偏差和正式评分误报问题 | 用户指定、正式评分代码及验证阈值 | 新增工况分组与两种加权统计 |
| 预算 | 27 组，23,466,420 个残差输入窗，单 GPU 顺序执行。参照历史 T4 原生评分吞吐折算约 37 分钟，另计统计和 I/O | 保留全部预定单元和样本 | 冻结长度索引、正式作业计时、当前工程预算 | 增加精确的诊断资源核算和每单元产物 |

正常可用样本数如下。Brand1 的正式阈值只有 16 辆正常验证车，诊断中单独报告测试各组的实际车辆数和误报数。

| 数据集 | 正常片段 训练 / 验证 / 测试 | 正常车辆 训练 / 验证 / 测试 |
| --- | ---: | ---: |
| LFP | 5,561 / 793 / 1,585 | 280 / 40 / 80 |
| NCM | 5,297 / 771 / 1,508 | 280 / 40 / 80 |
| Brand1 | 322,490 / 42,994 / 94,224 | 117 / 16 / 35 |

| 历史正式模型 | 窗口 / 跨度；训练步长 LFP / NCM / Brand1；正式验证及推理步长 | 训练设置 | 所选权重依据 |
| --- | --- | --- | --- |
| MTAD-GAT（ML4ITS） | 100 / 101；5 / 1 / 5；1 | Adam，batch 256，LR 0.001，weight decay 0，固定 LR，固定 30 轮 | 全量正常验证的批次预测 RMSE 与重构 RMSE 之和，按样本数加权后最小，同分最早 |
| TranAD（作者发布版） | 10 / 10；1 / 1 / 5；1 | AdamW，batch 128，LR 0.0001，weight decay 0.00001，StepLR(5, 0.9)，固定 5 轮 | 第 5 轮。使用作者发布版随轮次切换权重的两阶段训练损失 |
| Anomaly Transformer | 100 / 100；100 / 100 / 100；100 | Adam，batch 32，LR 0.0001，weight decay 0，轮末设为 `base_lr * 0.5**(n-1)`，最多 10 轮，patience 3 | 正常验证双目标均不比保存值差时更新，保留作者比较与停止规则 |

上表是用于所选权重的有效历史配置。作者与第三方实现的出处、计算预算适配和正式共同评价规则见[正式协议](BATTERY_REFERENCE_PROTOCOL_20261111.md)。

## 残差和工况提取

在每个片段取跨度为 `span` 的 `x`，从局部起点 `0, span, 2*span, …` 收集完整窗，目标索引为 `start + span - 1`。每个七维残差为该时点的真实归一化值减去对齐的重构值。工况特征使用实际传给重构分支的时间段。

| 模型 | 正式源码中的对齐方式 | 诊断提取 |
| --- | --- | --- |
| MTAD-GAT | 正式评分的预测使用 `x[:, :100]`，重构通过 `x[:, 1:101]`，二者均与 `x[:, 100]` 比较。ML4ITS 的 `prediction.py` 同样先拼入真实目标，再取 `window_recon[:, -1]` | 输入跨度 101，重构输入及工况范围为位置 1–100。取 `x[:, 100] - rec[:, -1]`，只取重构误差 |
| TranAD | 正式代码与作者发布评估均把 `seq[-1:]` 作为目标，并取第二阶段 `z[1]`。该输出形状为 `[1,B,7]` | 输入跨度 10，使用 `seq[-1] - second[0]` |
| Anomaly Transformer | 作者模型首个输出是投影后的 `[B,100,7]` 原始重构，关联权重在评分时与逐点重构损失相乘 | 输入跨度 100，使用 `x[:, -1] - rec[:, -1]`。原生关联加权分数仅用于实验二 |

源码见[正式参考模型](../../../src/experiments/reference_models.py#L121)、[ML4ITS 评估](../../../external_baselines/reference_snapshots/mtad/prediction.py#L49)、[TranAD 作者评估](../../../external_baselines/reference_snapshots/tranad/main.py#L275)、[Anomaly Transformer 前向](../../../external_baselines/reference_snapshots/at/model/AnomalyTransformer.py#L82)和[正式评分与聚合](../../../src/runners/run_battery_formal.py#L237)。

诊断窗口数由冻结长度索引计算。三个模型均覆盖上述全部正常片段。末尾不足一个跨度的点数按数据集、模型及划分列于协议 JSON。Brand1 每段 128 点，MTAD 和 Anomaly Transformer 每段各取一个窗，末点分别为局部索引 100、99；TranAD 每段取 12 窗，最后取局部索引 119。因此窗口统计描述各模型原生时间尺度上的正常残差，跨模型方向可对照，分布数值保留各自采样口径。

| 数据集 | MTAD-GAT | TranAD | Anomaly Transformer |
| --- | ---: | ---: | ---: |
| LFP | 59,996 / 8,822 / 17,067 | 631,187 / 92,519 / 179,605 | 60,645 / 8,908 / 17,250 |
| NCM | 15,025 / 2,201 / 4,463 | 184,476 / 27,079 / 54,596 | 15,474 / 2,294 / 4,621 |
| Brand1 | 322,490 / 42,994 / 94,224 | 3,869,880 / 515,928 / 1,130,688 | 322,490 / 42,994 / 94,224 |

表中为每个种子的训练 / 验证 / 测试正常诊断窗数。

## 三项分析

1. **工况相关正常残差。** 分别按电流均值、平均绝对相邻电流差、SOC 均值独立分组。按数据集和模型，从全部正常训练诊断窗取 20/40/60/80% 线性分位点，三个种子共用边界。验证、测试逐变量输出均值、总体标准差、RMS、P05/P25/P50/P75/P95，以及两组均值之差除以同变量正常训练总体标准差；另对三个工况特征分别计算与有符号残差、绝对残差的 Spearman 相关。图为残差箱线图、分组均值和标准差图及相关热力图。箱线图的四分位和须端由同一统计表给出。
2. **原生分数与误报。** 使用同三个工况特征，分别进行分组。LFP/NCM 从正常训练完整片段取五组边界，每片段一票；Brand1 先聚合正常训练车辆的全部片段，再按车辆特征中位数取两组，每车一票。车辆电流/SOC 均值以点数加权，电流绝对相邻差以片段内相邻对数加权。工况使用对象完整输入，电流差不跨片段边界。LFP/NCM 的正式分数取片段原生分数最高 5% 的均值。Brand1 在此基础上再取车辆内片段分数最高 5% 的均值。两步均向上取整。每个模型、数据集和种子保留已有正常验证对象 P95 阈值，按正常测试组给出原始分数中位数、IQR、P95、误报整数、FPR 以及有效组最大与最小 FPR 之差。分布图用 `score / threshold`，阈值线为 1；FPR 图标注分母和车辆数。
3. **条件残差中心估计。** 电流用均值、总体标准差、极差、绝对相邻差均值；SOC 用均值、总体标准差、极差及末值减首值。仅用同模型、数据集和种子的正常训练窗等权拟合工况标准化、逐变量全局残差均值及带截距 OLS。零方差训练特征系数固定为 0；其余特征使用 float64，采用固定 `rcond=1e-12` 的最小范数解并记录设计矩阵秩和奇异值。验证、测试分别报告 Zero、Global Mean、Conditional Mean 校正误差的 MAE、RMSE 和相对 Global Mean 的 `1 - MSE_method / MSE_GlobalMean`。补充每个原始、全局中心校正、条件中心校正残差的有符号及绝对值，与八维工况的 Spearman 相关。保存标准化参数、截距、系数，绘制逐变量 MSE 改善率热力图。

## 统计、边界与可复现性

- 同时给出窗口/对象等权、车辆等权两套结果。车辆等权时，参与某统计的同一车辆窗口或片段分摊该车一票，例如组内每窗权重为 `1/n_vehicle_in_group`。Brand1 实验二每车一个对象，故两种加权的计数和 FPR 相同。边界及 OLS 在两套结果中共用。等权分位数使用线性法，车辆加权分位数取加权经验分布逆，Brand1 的两套分位数可能因插值规则不同而有差异。车辆加权 Spearman 使用加权并列中秩和加权 Pearson。
- 每个有效单元保留种子结果，三种子汇总给等权均值及样本标准差 `ddof=1`，并列出有效种子和车辆数量。跨种子的组箱线图用分种子面板或带标注的逐种子统计，避免把同一对象的三个模型结果当成独立样本。
- 每个数据集在对应验证/测试划分按车辆聚类做 2,000 次 percentile Bootstrap，固定 bootstrap 种子 3407。每次重抽保留同车全部贡献，并在三个模型种子间共享同一车辆抽样。对每次重抽中的三种子均值取 95% 区间，和三种子样本标准差并列报告。主要区间用于最高与最低工况组标准化残差均值差、分组 FPR 和最大最小组 FPR 差、以及条件中心 MSE 改善率。训练边界、拟合参数及正式验证阈值固定，区间反映评价车辆重抽样变动。重抽导致组缺失时，相关重复记无效并报告有效次数。
- 分组使用左闭右开区间，边界相等值进入右侧。保存所有名义组、重复边界、实际覆盖、空组及有效组数。FPR 极差要求至少两个有效组。零相关方差、零基准 MSE、缺组导致无法计算的量填 `NA` 并写理由。数据、重构或分数遇非有限值，停止受影响单元并保存定位。正式测试用于正常对象选择及最终统计，特征、边界规则或 OLS 方式不随结果改动。
- 结果用于说明工况与残差中心、分布和误报的统计关联，结合已观察过的固定测试划分解释。对电流和 SOC 残差，解释时注明同一变量参与输入和工况摘要。保留七个变量的全量结果，论文叙述可重点讨论其余五个响应变量。

## 执行顺序、资源及产物

1. 先从精确版本取回 LFP、seed 3407 的 MTAD-GAT 与 TranAD `selected.pt`。小流程在各划分按 ID 顺序取最多 16 辆正常车，每车按冻结顺序取至多 32 个诊断窗，另用确定的合成输入核验目标索引、残差符号、七变量顺序、跨片段边界、OLS 解和统计边界。MTAD-GAT 先完成覆盖三项分析的小流程，分别核对预测头与移位重构头以及对应特征时间范围。随后用 TranAD 验证第二阶段输出与 `mean_features(r²)` 同正式原生分数组件一致。再用同一 LFP 种子的 Anomaly Transformer 验证原始重构分支、设备路径及覆盖。小流程产物单独标记，批次尚未通过的项记录为未检查或失败。
2. 各项通过后展开 27 单元。模型工厂复用正式 `reference_models.build`，用校验后的 `selected.pt` 严格加载，关闭梯度及 AMP。保存正式配置与实际数据/模型解析的对照。实验一、三共用一次残差流，实验二独立读取正式打包的对象分数。Anomaly Transformer 快照含直接调用 `.cuda()` 的张量，启动核验需绑定当前 CUDA 设备。长任务在沙箱外后台单 GPU 顺序执行。
3. Brand1 逐片段排窗、逐 batch 前向，读取冻结 memmap。按数据集和模型跨度共享八维工况列，每个种子仅保存七个末点残差。以片段行号、前缀偏移和确定性的局部起点规则重建窗口与车辆/片段的映射；无需逐窗重复写字符串 ID。回归以分块 float64 QR/SVD 求解，评估和 Bootstrap 从车辆级计数及误差和计算；精确分位和秩相关按单列读入，限制峰值内存。按单元写完成回执，恢复时只复用身份及哈希一致的产物。

**资源预算。** RTX 3060 Laptop GPU，显存 6 GiB，`nvidia-smi` 查询空闲约 5.30 GiB。本地 PyTorch 2.5.1+cu118 在沙箱外报告 CUDA 可用，建立上下文后剩余约 4.50 GiB。历史 T4 正式评分阶段峰值约 434 MiB allocated、1.13 GiB reserved，实际以本机 pilot 为准。23,466,420 个窗中 Brand1 占 82.3%。以 27 个单元各自历史验证/测试评分吞吐的中位数折算约 37 分钟。MTAD 残差前向只需一次重构路径，Brand1 特征、写盘、精确统计及本机 FP64 吞吐需另计。权重到齐后暂按本地单 GPU 约 1–2 小时规划，执行预算暂定 4 小时，试运行后用实际吞吐和内存更新。每模型/种子只跑一次完整诊断，留出分阶段续跑的独立目录。

紧凑缓存用 float64 八维工况列，残差沿用正式 dtype，合计约 1.60 GiB，另需约 243 MiB 权重压缩包、解压副本和统计作业临时空间。计划预留至少 4 GiB 空闲盘、约 2–4 GiB 运行内存；当前盘约 770 GiB 可用，系统约 5.8 GiB 可用 RAM。统计全量数据，不使用预算截断。

归档目录为 `runs/internal/battery-condition-motivation-v1/`。

- `protocol.json`、`asset_receipts.json`、各单元 `preflight.json` 和 `complete.json`，记录正式任务、权重及归档哈希、数据版本、拟合范围、源码和环境。
- `coverage.csv`、`residual_groups.csv`、`residual_correlations.csv`、`native_score_regimes.csv`、`conditional_center_metrics.csv`、`conditional_center_coefficients.csv`、`bootstrap_intervals.csv`、`seed_summary.csv`，附规范化尺度、划分、粒度、分组边界、样本数和车辆数。
- `figures/` 输出 PDF 和 PNG，`REPORT.md` 附每个结论对应的 CSV、图和核验回执。研究登记和最终论文四表继续指向各自独立产物。

### 执行入口

从项目目录使用 .venv。权重下载按账号分别调用，CUDA 小流程及全量运行在沙箱外执行。小流程通过后，全量入口核对同一协议和源码哈希的三份完成回执。

```bash
PLAN=configs/internal/battery-condition-motivation-v1.json
.venv/bin/python -m src.runners.fetch_battery_motivation_weights --plan "$PLAN" --account daisychen2 --pilot
.venv/bin/python -m src.runners.run_battery_motivation --plan "$PLAN" --mode check
.venv/bin/python -m src.runners.run_battery_motivation --plan "$PLAN" --mode pilot --device cuda:0
.venv/bin/python -m src.runners.fetch_battery_motivation_weights --plan "$PLAN" --account daisychen2
.venv/bin/python -m src.runners.fetch_battery_motivation_weights --plan "$PLAN" --account chenmjdaisy
.venv/bin/python -m src.runners.run_battery_motivation --plan "$PLAN" --mode full --device cuda:0
.venv/bin/python -m src.runners.run_battery_motivation --plan "$PLAN" --mode report
```
