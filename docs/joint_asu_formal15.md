# 关节噪声鲁棒性正式实验 · 15 轮单种子方案

在 AutoDL 项目根目录执行 `bash tools/start_joint_asu_formal.sh --shutdown`。后台依次完成 NTU60 X-Sub、NTU120 X-Set。查看进度用 `tail -F logs/joint_asu_formal15.log`。如需只做检查，用虚拟环境内的 Python 运行 `python tools/run_joint_asu_formal.py --smoke-only`，不关机。正常启动已包含检查。

## 数据与训练

| 数据集 | 训练样本 | 测试样本 | 文件 |
|---|---:|---:|---|
| NTU60 X-Sub | 40091 | 16487 | data/ntu/NTU60_CS.npz |
| NTU120 X-Set | 54468 | 59477 | data/ntu120/NTU120_CSub_frame300.npz |

NTU120 在原归档两个分区上按样本名与设置编号重新索引。偶数设置训练，奇数设置测试。两套数据分别训练、分别评估。原归档包含 300 帧存储空间，本实验只读取 XYZ，按有效时长裁剪后重采样到 64 帧。NTU120 不执行旧版 9 通道预处理。

每套数据有四次从零开始的训练。标准模型包含 CTR-GC 和逐关节 Mamba。特征校正模型加入时空一致性校正。运动差分模型只改变 Mamba 状态输入与选择参数的生成。完整模型同时使用两项改动，每层的运动差分均使用前后相邻时间步，适用于离线识别。多尺度模型保留在开发阶段对照中。

| 输出列 | 权重 | 用途 |
|---|---|---|
| baseline | standard.pt | 标准模型 |
| feature_only | features.pt | 仅特征校正 |
| motion_only | motion_only.pt | 仅单尺度运动差分 |
| combined | single.pt | 完整模型 |
| median | standard.pt | 三帧中值滤波对照 |
| xyz | standard.pt | 几何先验坐标校正对照 |

每组 15 轮，使用最后一轮；训练种子 1，批量 32，AdamW，权重衰减 0.01，梯度裁剪 5，BF16 混合精度。学习率前两轮 0.0005、0.001，此后余弦下降到 0.00001。开发阶段的 8 轮权重不参与正式测试。训练沿用随机时间裁剪和旋转增强，不注入验证用噪声。测试使用中心裁剪参数 0.95。测试分区不用于选择轮次。

## 评估

噪声种子固定 2026。先重采样，再按样本编号生成扰动。每个条件下六种方法共享同一批扰动输入。条件包括干净数据、三档高斯噪声（相对躯干尺度 0.02、0.05、0.10）、三档局部偏移（8 帧、3 个关节，幅度 0.2、0.4、0.6）、速度相关噪声和手臂旋转异常。主要指标 gauss_mean 是三档高斯噪声 Top-1 的算术平均，排除干净数据。

结果放在 work_dir/ntu60/xsub/joint_asu_formal15 和 work_dir/ntu120/xset/joint_asu_formal15，保留全部文件。

- primary.csv 汇总干净、高强度噪声及高斯噪声均值。summary.csv 展开各档。motion_after_feature_pp 等于 combined 减 feature_only，单位为百分点。
- paired.csv 记录配对差值与 95% 区间。按测试样本重采样 2000 次，同一样本的各档扰动与各模型保持配对。区间只反映当前训练权重与当前噪声实现下的样本不确定性。不能据此推断跨训练种子或跨噪声种子的稳定性。
- state_drift.csv 对固定 128 条测试样本的有效人物，统计第一层状态受扰动前后差值的 L2 范数与干净状态范数之比。不同权重的状态空间不完全可比，不能把识别改善直接归因于状态偏移降低。
- efficiency.csv 给出训练参数量、存储参数量、主要乘加量和 GPU 推理速度。major_macs 按单条样本计入空间卷积、图聚合、线性映射、因果卷积、步长投影和状态读出。另列 state_elements 描述扫描规模。逐元素运算、选择扫描内部递推、几何计算及滤波成本未完全纳入 MAC，不能当作完整 FLOPs。速度包含模型与对应设备端滤波，排除 I/O、噪声生成及主机传输。批量 32，预热 10 次，取 5 组各 10 次的平均批耗时的中位数。
- predictions.npz 保留测试样本编号、标签及逐样本预测。内部键 feature_trained 和 single_trained 分别对应表中 feature_only 与 combined。settings.json、environment.json 和 verified.json 保存配置、环境及校验信息。

## 中断恢复和关机

每轮写入该训练组的恢复点，包含模型、优化器和历史记录。意外中断后保持代码与数据不变，重新执行启动命令即可。已完成训练复用末轮权重，未完成的测试会重新计算。两套结果校验成功后写入 work_dir/joint_asu_formal15_both.json。仅在显式指定 --shutdown 且两套均通过校验时请求关机。失败后需检查日志和实例计费。
