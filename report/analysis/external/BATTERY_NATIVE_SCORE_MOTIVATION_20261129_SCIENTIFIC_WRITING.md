# 3.2 研究动机

## 3.2.1 电池运行数据特征分析

电池管理系统记录的总电压、电流、荷电状态（SOC）、最高与最低单体电压、最高与最低温度共同描述电池的运行状态。图 1 从 LFP 和 NCM 的正常训练集中各选取同一辆车的两个片段，分别展示低动态充电和高动态放电。[片段选取](../../../runs/internal/battery-load-motivation-v1/trace_examples.csv)

![七变量时间序列。LFP 和 NCM 的充电片段电流相对平稳，放电片段的电流与多路电压频繁波动。](../../../runs/internal/battery-load-motivation-v1/figures/figure1_battery_signals.png)

*图 1 同车正常运行片段的七变量曲线。四列依次为 LFP 低动态、LFP 高动态、NCM 低动态、NCM 高动态。横轴为片段内的采样点序号，纵轴采用各变量的原始物理单位。每个数据集内，同一变量共用纵轴范围。* [论文用 PDF](../../../runs/internal/battery-load-motivation-v1/figures/figure1_battery_signals.pdf)

两个充电片段的电流相对平稳，SOC、总电压及最高与最低单体电压随采样点序号上升。两个高动态放电片段中，总电压和单体电压在电流频繁变化的时段也出现波动。图中温度在各片段内变化较缓。这些同车示例表明，正常运行的多变量序列可以呈现不同的时间形态。下文据此检验正常样本的异常分数是否也随负载动态变化。[测量数据](../../../runs/internal/battery-load-motivation-v1/trace_samples.csv)

## 3.2.2 电池负载工况及其量化描述

电池运行工况可以涉及负载、荷电状态和环境温度。本文关注电流所表征的负载工况，用窗口内的平均电流和电流变化描述负载。设窗口内有 $N\geq 2$ 个电流采样点 $I_1,\ldots,I_N$，表 1 给出按原始电流值计算的四项特征，单位均为 A。

*表 1 电池负载工况的四项电流特征。*

| 特征 | 计算公式 | 物理含义 |
| --- | --- | --- |
| 电流均值 $\bar I$ | $\frac{1}{N}\sum_{t=1}^{N}I_t$ | 带符号的平均电流，描述平均负载水平与方向 |
| 电流标准差 $\sigma_I$ | $\sqrt{\frac{1}{N}\sum_{t=1}^{N}(I_t-\bar I)^2}$ | 窗口内电流围绕均值的波动程度 |
| 电流极差 $R_I$ | $\max_{1\le t\le N}I_t-\min_{1\le t\le N}I_t$ | 窗口内电流变化的范围 |
| 平均相邻电流绝对差 $D_I$ | $\frac{1}{N-1}\sum_{t=2}^{N}\lvert I_t-I_{t-1}\rvert$ | 相邻采样点间电流变化的平均幅度 |

负载工况向量记为 $q=[\bar I,\sigma_I,R_I,D_I]^\top$。拟合条件 P95 参照时，采用正常训练拟合样本的逐维均值和总体标准差对 $q$ 标准化，同一变换用于验证和测试。A0 骨干使用包括 SOC 在内的七个监测变量进行重构，J3 的条件参照使用 $q$。[工况特征与评分配置](../../../configs/internal/battery-load-motivation-v1.json)

## 3.2.3 不同负载工况下的异常分数分布

为考察正常与故障样本的原生分数分布是否随负载动态变化，选取 MTAD-GAT（ML4ITS 实现）、TranAD（作者发布版）和 Anomaly Transformer（AT）的正式归档分数，按 $D_I$ 对测试对象分组。LFP 和 NCM 以片段为单位，使用各自正常训练片段 $D_I$ 的第 20、40、60 和 80 百分位划分五组。Brand1 以车辆为单位，按有效相邻点对数对车内各片段的 $D_I$ 加权，再以正常训练车辆的中位数划分两组。

记测试对象的原生异常分数为 $A$，对应模型、数据集及种子的正常验证集第 95 百分位为 $T_{\mathrm{val}}$。图 2 使用 $z=\log_{10}[(A+\epsilon)/(T_{\mathrm{val}}+\epsilon)]$，其中 $\epsilon=10^{-12}$。每个测试对象以三个种子的 $z$ 中位数进入箱线图，$z=0$ 对应报警阈值。[正常训练分组边界](../../../runs/internal/battery-load-motivation-v1/current_dynamic_boundaries.csv) · [逐对象分数](../../../runs/internal/battery-load-motivation-v1/native_distribution_scores.csv)

![九个箱线图面板比较正常与故障原生分数。LFP 与 NCM 的 MTAD-GAT 在高动态组的正常分数更接近阈值。](../../../runs/internal/battery-load-motivation-v1/figures/figure2_native_distributions.png)

*图 2 不同负载动态组的原生异常分数。行对应数据集，列对应模型。每组左箱为正常，右箱为故障。箱体和箱内线分别表示四分位区间和中位数，须线止于第 5 至第 95 百分位范围内最远的观测值。横轴为 $D_I$ 区间（A），水平虚线为正常验证 P95 阈值。LFP 含 1,585 个正常和 1,984 个故障片段，NCM 含 1,508 个正常和 1,877 个故障片段，Brand1 含 35 辆正常车辆和 30 辆故障车辆。* [论文用 PDF](../../../runs/internal/battery-load-motivation-v1/figures/figure2_native_distributions.pdf)

LFP 上，MTAD-GAT 正常片段的 $z$ 中位数由最低动态组的 −0.895 上移至最高动态组的 −0.115。在 Brand1 上，三个模型的高动态组正常车辆中位数也更接近报警阈值。NCM 上，TranAD 在最高动态组的正常分数中位数低于最低动态组。图中正常与故障分布仍有重叠，其分布位置随模型和负载组而异。下一节检验引入正常负载参照能否改善故障样本相对于正常样本的排序。[分组统计（逐种子）](../../../runs/internal/battery-load-motivation-v1/native_distribution_stats.csv)

## 3.2.4 工况信息辅助异常评分的可行性分析

在三个模型的权重和原生评分计算保持固定的条件下，比较原生评分与四维电流条件 P95 评分。三个数据集分别使用种子 3407、42 和 2026。每个组合从正常训练数据中均匀无放回抽取 20,000 个评分单位，基于标准化四维特征拟合 $\log(a+\epsilon)$ 的线性条件第 95 百分位。其中 $a$ 是单个窗口或采样点的原生分数，$\widehat \ell_{0.95}(q)$ 是拟合的对数参照。条件分数为

$$
S(a,q)=\log(a+\epsilon)-\max\{\widehat \ell_{0.95}(q),\log\epsilon\},
\qquad \epsilon=10^{-12}.
$$

第二项等于 $\log[T(q)+\epsilon]$，其中 $T(q)=\max\{\exp[\widehat \ell_{0.95}(q)]-\epsilon,0\}$。MTAD-GAT 与 TranAD 使用原生窗口分数。AT 使用正式回填后的点分数，点工况取覆盖该点的输入窗口特征均值。在条件评分后，按照原有 Top 5% 均值规则重新选取并聚合高分单位。Brand1 再用相同规则聚合车内片段。对全部正常和故障测试对象计算 AUROC，并用 2,000 次按标签分层的配对车辆自助抽样估计三种子平均差值的 95% 区间。[评分实现](../../../src/runners/run_battery_load_motivation.py#L234) · [实验记录](../../../runs/internal/battery-load-motivation-v1/REPORT.md)

![三组 AUROC 柱状图。MTAD-GAT 在 LFP 和 NCM 中上升，AT 在这两个数据集中下降，Brand1 的变化较小。](../../../runs/internal/battery-load-motivation-v1/figures/figure3_auroc.png)

*图 3 原生评分与四维电流条件 P95 评分的测试 AUROC。面板从左到右为 LFP、NCM 和 Brand1。每对柱中左侧为原生评分，右侧为四维条件评分。柱高和误差线分别表示三个种子的均值与样本标准差。* [论文用 PDF](../../../runs/internal/battery-load-motivation-v1/figures/figure3_auroc.pdf)

四维条件评分使 MTAD-GAT 的平均 AUROC 在 LFP 上由 0.6422 升至 0.7427，差值为 0.1005（95% 区间 [0.0792, 0.1204]）。在 NCM 上由 0.7208 升至 0.8224，差值为 0.1016（95% 区间 [0.0851, 0.1195]）。TranAD 在 LFP 上增加 0.0155，在 NCM 上下降 0.0075。AT 在 LFP 和 NCM 上分别下降 0.1437 和 0.1180。Brand1 三个模型的差值区间均跨零，当前车辆样本对效果方向的证据不足。[三种子 AUROC 汇总](../../../runs/internal/battery-load-motivation-v1/auroc_summary.csv) · [配对差值](../../../runs/internal/battery-load-motivation-v1/paired_auroc.csv)

AT 的正常训练点分数集中在零附近，跨三个数据集的九次拟合中，有七次的条件参照近似常数。相对分数变换与后续 Top 5% 聚合都可能改变测试对象的排序。图 3 给出了两者共同作用下的结果。[逐单元拟合诊断](../../../runs/internal/battery-load-motivation-v1/fit_diagnostics.csv)

这组探索性结果表明，四维负载参照可以改善部分模型的异常判别，其效果随模型和数据集而异。下一节将同一四维电流描述用于 A0 的重构误差，给出 J3 的评分方法和实验结果。

写作辅助参考文献。Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. [DOI](https://doi.org/10.48550/arXiv.2609.00065)
