# 连续缺帧 30 轮模型补实验

在 AutoDL 仓库中运行 `bash tools/start_frame300_paper_controls.sh --shutdown`。使用 screen 和第 0 张 GPU。省略 --shutdown 可只运行实验。查看 `tail -F logs/frame300_paper_controls.log`。若进程异常退出，先看日志，在同一代码版本和原始数据下重复启动即可复用已校验的结果。不要手动编辑产物。完整任务已结束时，重复运行不会再次关机。

读取 `work_dir/{ntu60/xsub,ntu120/xset}/frame300_parallel30/` 的 suite.json、最终骨干与分支权重、窗口和结果表，并核对数据、权重、样本顺序及表格校验值。两个划分均先试跑 GPU 推理，再逐个划分训练和评估。旧目录只读，输出为同级 `frame300_paper_controls/`。历史零填充结果仍查旧表。

## 对照设计

- ctrgcn_li 和 parallel_li 是原始纯 CTR-GCN 与并联 Mamba 骨干，均用相同线性插值。gfc 为双向补偿，full 再加入 VSM。上述四项在旧窗口全测试集与存档复算偏差任一超过 0.10 个百分点即报错，保留日志并停止关机。阈值只用于发现复算异常。
- finetune 从同一并联权重开始，去掉两个新增分支。全网进入训练模式，批量 32，AdamW 学习率 0.0001，权重衰减 0.01，训练 4 轮且第 3 轮重建优化器。两阶段分别按原采样逻辑使用种子 1 的第 1、2 轮窗口，后两轮仅对 VSM 会启用的样本计算交叉熵。所有样本均参与前向和批归一化更新。只匹配窗口、样本筛选和轮数，不匹配算力、配对特征监督或更新参数量。每轮落盘，取第 4 轮。
- forward 从同一并联权重复制分支，用 2 轮旧 GFC 训练流程，第二个投影槽改用归一化输入，保留投影维度。与 gfc 在 VSM 之前比较。若训练半途中断，从该分支开头重做。
- only_unfillable 仅在仍有观测且全部缺失位置无法插值时启用 VSM。any_unfilled 对有观测且有未补位置的样本统一取权重 1。两者只在部分可补组与原比例规则不同，均用原 VSM 权重。

## 表格读法

- summary.csv 中 aligned 是旧协议全部样本。aligned_matched 和 original 在每个 d 档都只计算 L>d 的同一批序列。前者沿用旧起点，后者在原序列 [0,L−d] 均匀抽取起点，不跨界，种子由 2026 和 d 决定。两种协议都同步遮挡全部副本。0 帧均取全测试集，均值只含 10 至 50 帧。比较协议时请对齐后两组。
- by_frame.csv 是分档样本量与准确率。paired.csv 是逐档配对结果，paired_mean.csv 是按测试序列重采样 2000 次得到的五档平均增益与 95% 区间。各档分母单独计算，同一次重采样共用相同序列权重。此区间不代表独立训练方差。
- groups.csv 按全可补、部分可补、不可补但可见和全不可见分组。partial 行的 weight0_top1、actual_top1、weight1_top1 是融合权重 0、0.5、1 的结果。positions.csv 按全覆盖、跨界、前缀、后缀和内部窗口统计。空组不填准确率。
- 各档 npz 按原始测试顺序保存标签、长度、起点、分组、融合系数、主路径得分、增量及预测。original 的 start=-1 表示该样本被排除，group 的 0 至 3 顺序同上。样本名查旧 windows.npz。replay.csv 核对旧结果，finetune.csv 记录训练步数与耗时。
- 两个划分写出 verified.json 且逐项校验通过后，汇总到 `work_dir/frame300_paper_controls_both.json`，再按参数请求关机。测试运行不触发真实关机。
