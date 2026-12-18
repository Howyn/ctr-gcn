# 单尺度运动差分 Mamba 的补充实验

## 研究问题

V4 在 NTU60 X-Sub 训练集内部的验证样本上筛选了单尺度方案。种子 2026 的三档高斯噪声均值由仅特征校正的 72.504% 提升至 74.715%。本轮检验换一组噪声后能否复现该差异，以及去掉特征校正后运动差分能否独立发挥作用。选择单尺度发生在观察验证结果之后，原始差异属于探索性发现。

沿用 64 帧 XYZ、原始开发集和验证集、训练种子 1、干净训练、AdamW、8 轮逐轮学习率及 V1 的批量大小。保留原来的训练裁剪和随机旋转。训练不加入验证用合成噪声。单尺度指每层均在当前时间分辨率使用相邻时间步，包含未来时间步，适用于离线分类。

| 输出列 | 特征校正 | 运动差分 | 权重 |
|---|---|---|---|
| baseline | 关 | 关 | V1 standard.pt |
| feature_only | 开 | 关 | V3 features.pt |
| motion_only | 关 | 单尺度 | 本次从零训练 motion_only.pt |
| combined | 开 | 单尺度 | V4 single.pt |
| multiscale | 开 | 多尺度 | V4 full.pt |

另外用 V1 标准权重重测中值滤波 median 和坐标校正 xyz。V4 历史 predictions.npz 的 single_trained 对应此处 combined。历史列 single 是在多尺度权重上更改时间间隔的推理干预，不参与本轮比较。

## 启动与保存

在 AutoDL 项目根目录运行 `bash tools/start_joint_asu_evidence.sh`。希望校验后关机时追加 `--shutdown`。失败不会请求关机。运行时查看 `tail -F logs/joint_asu_single_evidence8.log`。脚本使用 screen 和排他锁，同一配置下再次启动可加载已完整保存的 motion_only.pt。若中断在该权重写入之前，会重新训练这一组。

保留 work_dir/ntu60/xsub 下的 joint_asu_pilot8、joint_asu_v3_pilot8 和 joint_asu_v4_pilot8 三个目录。脚本检查数据和权重指纹、版本、划分及标签。结果单独写入 joint_asu_single_evidence8，需连同设置、权重、逐样本预测、状态诊断样本编号、统计表和 verified.json 一并保存。

## 如何解读

1. archived_paired.csv 在训练前直接读取 V4 的 2026 预测。后续再重放 2026，逐条件逐模型记录预测变化数，超过 1% 终止。若有少量变化，用原始表解释历史数字，用重放表进行本轮成组比较，披露差异。
2. primary.csv 对每个噪声种子报告三档高斯噪声准确率均值，排除干净数据。summary.csv 展开所有条件。优先检查 new_seeds_mean，先对 2027、2028 同一条样本上的表现取平均，再计算样本均值。2026 只作历史对照。
3. paired.csv 报告百分点差和按样本配对重采样 2,000 次的 95% 百分位区间。相同样本的各模型、扰动强度和新增种子在抽样中保持配对。区间仅描述这批验证样本上的不确定性，不能覆盖训练随机性或跨受试者泛化。逐项结果未作多重比较校正。
4. state_drift.csv 在原有抽取的 128 条样本上，针对有效人物计算第一层隐藏状态受扰动前后差值的 L2 范数与干净状态 L2 范数之比，按人物平均。不同网络的状态分布可能不同。若识别提高而偏移未降低，不能宣称模型抑制了隐藏状态偏移。

| paired.csv 中的 contrast | 定义 |
|---|---|
| motion_after_feature | combined − feature_only，主要比较 |
| gain_adjusted_for_clean | 上述差异减去干净条件下的对应差异，正值表示受扰动时准确率损失更小 |
| motion_vs_base | motion_only − baseline，检验运动差分单独加入的效果 |
| feature_after_motion | combined − motion_only |
| feature_vs_base | feature_only − baseline |
| interaction | motion_after_feature − motion_vs_base，检验两模块在准确率尺度上的交互 |
| combined_vs_base | combined − baseline |
| combined_vs_xyz | combined − xyz |
| single_vs_multi | combined − multiscale |

只有当新增种子上的主要差异稳定为正时，才有理由进一步验证条件增益。如果 motion_vs_base 不支持正向结论，将主张限定为特征校正之后的增量。两个模块都提高准确率也不能直接推导协同增益。新增噪声种子共用原验证集，正式性能仍需独立评估。
