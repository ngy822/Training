# 绝缘箱带载逆动力学

打开 report.html 查看验收、测试曲线与适用范围。所有脚本均为离线程序。推理使用本文件夹 best_model 中的配套代码，旧空载项目的 models.py 不支持带载网络。不要用本模型替换原来的空载称重基准，带载模型已包含箱体贡献。这里的 70 kg 是工况假设。

## 独立预测

~~~powershell
Set-Location 'G:\Project_File\Training\Training_Load'
$py='F:\conda_envs\Python310\python.exe'
$csv=(Get-ChildItem .\processed\full_rate\trial_02_*.csv).FullName
& $py -B .\best_model\predict.py base --checkpoint .\best_model\base.pt --csv $csv --out .\example_base.csv
& $py -B .\best_model\predict.py reconstruct --checkpoint .\best_model\combined.pt --csv $csv --out .\example_tcn.csv
~~~

输出文件需使用未占用的名字。base 仅读 time_s 和三轴位置、速度、加速度列，输出的 base 三列为总广义力，rigid 已包含附加重力。reconstruct 还需三个实测力矩或推力列，输出时间从第 119 点开始。坐标为 (111.5−AC)°、(−1−AF)° 转弧度、(1010+BD)/1000 m。力矩已在预处理时换向，不要再次换向。

## 复现

在 Training_Load 下另建空目录，复制本层的 *.py、config.json、split.json、raw、unloaded，切换到该空目录，用上面的 $py 运行。环境为 Python 3.10、PyTorch 2.14.0 CPU、NumPy 2.2.5、SciPy 1.15.3。seed 42，CPU 双线程训练。使用 experiment.py 和 residual.py 作为训练入口，train.py 仅提供公共函数。

~~~powershell
& $py -B preprocess_torque.py --input raw --output processed
& $py -B experiment.py V4
& $py -B residual.py T2 3 V4
& $py -B experiment.py V5
& $py -B residual.py T3 3 V5
& $py -B residual.py T4 3 V5 10
& $py -B evaluate.py V5 T4 val test train
New-Item -ItemType Directory best_model
Copy-Item -LiteralPath 'V5\base.pt','T4\combined.pt','models.py','train.py','predict.py','signals.py','T4\evaluation_test\scores.json' -Destination best_model
& $py -B verify_loaded.py
& $py -B make_report.py
~~~

raw 为原始副本，processed/summary.json 含 SHA-256，processed 下有 1000 Hz 和 200 Hz 文件。unloaded 是迁移所用的原空载快照。legacy_scripts 仅保留旧工程辅助脚本，不用于本轮。V4、V5 及 T2、T3、T4 分别保存各轮最优权重、超参数和各轮损失，T4/evaluation_* 下含分组评分和全部逐点预测。checks 中保存按独立窗口接口复算的测试结果。完整权重及输入文件校验值见 sha256.txt。脚本使用旧式 torch.jit.script 会出现弃用提示。

V5 的刚体分支从空载权重初始化并联合更新。payload 按 70×9.81 乘以高度导数计算，AF 采用两个学习系数合成等效力臂。参数与网络残差可互相补偿，不可解释为实测重心。V5 仅适合已覆盖的闭链构型，不能把空载与带载预测差全部解释为摩擦。模型以 R²、极差归一化误差及同端点比较验收，没有接触标签或独立力传感器评价。
