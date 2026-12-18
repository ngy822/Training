# AC、AF 和 BD 三驱动轴的摩擦逆动力学

工程实现 Hu、Shen、Zhuang 的 Fig. 1、第三节式（7）至（28）和算法 1。袁文博论文第 2 章确定机构坐标和驱动力定义。基座固定，AC 和 AF 均相对基座转动，BD 为两销中心距，伸长为正。一次辨识对应同一装配分支、载荷及工具状态。采集自由运动轨迹时应记录载荷，外部接触产生的力也会体现在驱动反馈中。[IEEE 论文 DOI](https://doi.org/10.1109/TIE.2024.3476977)

| 工程通道顺序 | 广义坐标 | 共轭驱动力 |
|---|---|---|
| AC | AC 相对机架的绝对角，rad | 输出侧力矩，N·m |
| AF | AF 相对机架的绝对角，rad | 输出侧力矩，N·m |
| BD | 两销中心距，m | 电缸轴向推力，N |

袁文博论文动力学段落使用 `[AC, BD, AF]`。若参考数据按论文顺序导出，同时交换位置、速度、加速度和广义驱动力的第 2、3 列。两侧功率应满足 `P = T_AC*v_AC + T_AF*v_AF + F_BD*v_BD`。闭环求解得到的 CE 方向角和电缸倾角随主机构运动，从动铰点的影响包含在三维惯性矩阵和重力项里。底盘回转在实验期间保持固定。

## 本机运行

已在 Windows Anaconda Python 3.10.21、PyTorch 2.14.0 CPU、NumPy 2.2.5、SciPy 1.15.3 下验证。PowerShell 中运行：

~~~powershell
Set-Location 'G:\Project_File\Training'
$py = 'F:\conda_envs\Python310\python.exe'
& $py verify.py
~~~

自检在临时目录生成合成轨迹，核对欧拉–拉格朗日方程、式（18）、TCN 因果性，并短训全部阶段，重新加载权重并核对保存的指标。合成权重随临时目录释放。Windows 的命令行入口默认在本进程选用顺序 MKL，以兼容此环境中 NumPy 与 PyTorch 的 OpenMP 运行库。

## 准备实验数据

每条轨迹保存在独立 CSV 中。训练时传入预处理根目录或其中的 `full_rate` 目录。每个文件包含时间、九个 SI 状态以及三个带符号的广义驱动力。

~~~csv
time_s,q_AC_rad,q_AF_rad,L_BD_m,v_AC_rad_s,v_AF_rad_s,v_BD_m_s,a_AC_rad_s2,a_AF_rad_s2,a_BD_m_s2,T_AC_Nm,T_AF_Nm,F_BD_N
~~~

标签在预处理时已按 AC、AF、BD 依次乘以 `[-1,-1,+1]`。训练和重构直接读取这三列。基础训练从 1000 Hz 文件每五点取一点，结果与已导出的 `base_200Hz` 一致。TCN 使用同一轨迹的 1000 Hz 数据。

## 训练与验证

~~~powershell
& $py train.py --data .\preprocessed_20261211 --config .\config.json --out .\runs\experiment01
~~~

输出目录使用新目录或空目录。可通过 `--device cuda` 指定另一个已具备 CUDA 的 PyTorch 环境。基础模型和 TCN 都使用 Adam，默认学习率 0.0005、批量 50。预处理、求导和评估都是离线步骤。

1. 读取预处理后的 SI 数据，核对表头、有限值、时间间隔及 BD 销轴间距。
2. 刚体网络从位置输入经 3 层 128 节点 ReLU，输出三角因子的 3 个对角项、3 个下三角项和 3 个重力分量。按正文式（8）取 `M = L @ L.T`，对角 ReLU 加 0.0001 形成正对角线。Fig. 1 的矩阵乘积次序与正文有出入，工程采用正文。自动微分计算每个位置对 L 的偏导，组合得到 `u_rigid = M*a + Mdot*v - grad_q(v.T*M*v)/2 + G`。
3. 各轴学习 `vs, ds, a, fs, fc, fv`，共 18 个参数。式（18）为 `sign(v)*(fc + (fs-fc)*exp(-(|v|/vs)^ds) + fv*|v|^a)`。实现约束 `fs >= fc > 0`，其余参数取正，在精确零速处按原式返回零。两旋转轴速度使用 rad/s，电缸使用 m/s，对应摩擦量为 N·m 和 N。静止时可变的维持摩擦，以及闭链被动铰链独立的摩擦参数，需要其他观测或假设。
4. 以三轴等权 SMAPE 联合训练刚体与摩擦，再冻结摩擦单独训练刚体；按配置重复后，最终再进行一次冻结摩擦的刚体训练。验证集用于选择各阶段权重。保存的分支和 18 个摩擦参数对应广义驱动力监督下的一种分解，刚体与摩擦分量的物理准确性仍需独立校核。
5. 在原采样率上计算残差 `e = u_measured - u_base`。按式（24）构造 `low = lowpass(e)` 和 `high = e-low`。两支同构 TCN 分别学习低、高频残差。输入是截至当前时刻的 12 通道窗口 `[q, v, a, u_measured]`。四层组的膨胀率为 1、2、4、8，双卷积核分别为 (3,5)、(5,5)、(5,5)、(5,5)，各隐藏层 25 通道，左侧补零。输出是两支末时刻残差之和，加回基础输出即式（28）。
6. 每条轨迹独立滤波、切窗。以完整轨迹为单位随机划分约 60% / 20% / 20%，每组至少一条；12 条默认划为 7 / 2 / 3。划分清单和随机种子可追溯。TCN 输入和分频目标的逐通道标准化统计只取自训练集，推断时反变换后相加。

**论文未唯一给定的设置。** 默认基础模型每 5 点取 1 点，TCN 保留原采样率。残差分频点 `residual_cut_hz=1.0` 是初始值，应根据训练轨迹的运动频谱确认，它与原始信号低通的 50 Hz 用途不同。窗口 119 点覆盖上述卷积层的完整感受野。交替训练 3 轮，每阶段最多 100 个 epoch，TCN 最多 60 个；验证损失连续 10 个 epoch 未改善超过 0.00001 时提前停止。报告记录各阶段的停止原因。TCN 采用标准化低/高频六分量 MSE，SMAPE 分母设数值下限。这些属于可复现的实现选择。

为使两个力矩通道和推力通道在起步时各有合适的量级，重力输出层偏置以各轴训练集驱动力中位数初始化。之后该分支正常参与学习。单个阶段若验证损失始终未优于阶段初值，则保留进入该阶段的参数。

## 输出与新轨迹推断

- `base.pt` 保存独立逆动力学模型。输入给定轨迹的位置、速度、加速度，适合规划轨迹驱动力预测。
- `combined.pt` 保存基础模型、两支 TCN、标准化统计和本次配置，供已获取驱动力反馈的实验轨迹重构。
- `report.json` 保存划分、各阶段验证损失、18 个摩擦参数和独立测试轨迹的逐轴 RMSE、SMAPE（%）。AC/AF 的 RMSE 单位是 N·m，BD 是 N。比较两种模型时可用相同窗口端点的 `base_same_endpoints` 与 `tcn_reconstruction_with_measured_effort`，同时标明后者使用当前实测驱动力。

基础预测使用已知运动学状态的 SI 轨迹 CSV：

~~~csv
time_s,q_AC_rad,q_AF_rad,L_BD_m,v_AC_rad_s,v_AF_rad_s,v_BD_m_s,a_AC_rad_s2,a_AF_rad_s2,a_BD_m_s2
~~~

~~~powershell
& $py predict.py base --checkpoint .\runs\experiment01\base.pt --csv .\planned.csv --out .\base_prediction.csv
& $py predict.py reconstruct --checkpoint .\runs\experiment01\combined.pt --csv .\preprocessed_20261211\full_rate\trial_01_134414582217490000.csv --out .\reconstructed.csv
~~~

基础预测导出每个时刻的刚体、摩擦和总驱动力。重构使用包含同一坐标定义和力矩符号的 1000 Hz 物理量轨迹 CSV，输出完整窗口端点的时间、测量值、基础分项、低/高频残差和最终值。默认窗口下第一行对应第 119 个样本。式（25）让 TCN 看到当前实测驱动力，因此请用基础模型指标衡量仅凭规划轨迹的预测性能。

**与纸笔动力学对照。** 在同一规划轨迹中追加 `ref_T_AC_Nm,ref_T_AF_Nm,ref_F_BD_N` 三列，由纸笔模型在同一载荷、装配分支及坐标正向下计算，只填刚体项。下列命令输出每轴刚体差值和误差指标。解析参考列只用于校核。机构几何、质量、质心及惯量确认后即可进行此项比较。

~~~powershell
& $py predict.py base --checkpoint .\runs\experiment01\base.pt --csv .\planned_with_reference.csv --reference --out .\rigid_comparison.csv
~~~

## 使用现有轨迹比较基础 PINN

训练命令可加上以下独立选项。默认参数可复现 torque_01 的结构。

- `--scaled-friction` 从训练轨迹估计每轴摩擦幅值和速度尺度。用常数、三轴位置和本轴速度符号回归该轴驱动力，取速度方向系数的绝对值作为幅值尺度，取非零速度绝对值中位数作为速度尺度。这些是优化尺度，物理系数仍由训练更新。符号沿用处理后的标签。
- `--softplus-diagonal` 使 Cholesky 对角使用 Softplus 加正下限。
- `--huber-epochs 5` 先按训练集每轴驱动力标准差归一化误差，进行最多五个 epoch 的 Huber 预训练，再进入 SMAPE 联合和冻结摩擦训练。
- `--base-only` 输出基础权重和验证报告。逐轨迹、逐轴验证指标使用基础训练的采样率，异号比例为预测和标签乘积小于零的样本比例。

建议先比较仅启用摩擦尺度的版本，随后依次加入 Softplus 和 Huber。每次使用独立输出目录。示例命令在本机运行部分设置的目录内执行。

~~~powershell
& $py train.py --data .\preprocessed_20261211 --out .\runs\torque_B --scaled-friction --base-only
~~~

确定方案后，保留选定的结构和损失选项，去掉 `--base-only` 并使用新输出目录即可训练完整 PINN 和 TCN。预测入口从检查点恢复结构和学习到的尺度。
