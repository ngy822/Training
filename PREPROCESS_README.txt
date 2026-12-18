实测数据预处理说明

本次处理12条轨迹，末端组件和额外负载保持一致，全程自由空间运动。
固定末端组件及负载应作为建模系统的一部分。自由空间数据不包含接触外力项。

坐标顺序为AC、AF、BD。
q_AC = (111.5 - pos_AC) * pi/180，单位rad。
q_AF = (-1 - pos_AF) * pi/180，单位rad。AF杆水平为零，编码器-91度时为pi/2。
L_BD = (1010 + pos_BD)/1000，单位m，沿用现有机构运动学中的销轴间距偏置。

驱动力顺序为T_AC、T_AF、F_BD，单位Nm、Nm、N。
当前采用-T_AC_equiv、-T_AF_equiv、+F_BD_equiv。
符号转换以驱动反馈的正方向与编码器增加方向一致为前提。机构角方向反转时，
其共轭力矩也同步反转。额外负载和自由空间条件的确认不能单独证明驱动反馈符号。
传动效率按1换算，保留传动摩擦及其他驱动作用，不能解释为实测净输出力。

每条轨迹独立处理，1000Hz，五阶50Hz Butterworth，sosfiltfilt双向滤波。
对滤波位置用二阶中心差分计算速度，再计算加速度。
位置、速度、加速度和滤波驱动力统一删除首尾各100点，保留9800点。
时间戳保留原始时间，即0.100至9.899秒。
首尾裁剪是本项目的处理选择，不是论文规定。没有周期拼接，没有额外平滑加速度。
没有移动力矩时间轴，没有逐点删除异常值，没有归一化。

preprocessed_20261211/full_rate包含12个1000Hz文件，每个9800点。
preprocessed_20261211/base_200Hz包含每隔5点抽取的12个200Hz文件，每个1960点。
两个文件夹只可分别使用，不能合并造成重复样本。
plots包含每条轨迹的位置、速度、加速度、驱动力，以及加速度功率谱图。
summary.json记录处理参数、每组数据统计和原始文件SHA256。

输出列按顺序为time_s，三轴位置，三轴速度，三轴加速度，三轴广义驱动力。
训练接口按列名直接读取状态和已处理的驱动力。正式训练可传入预处理根目录。
基础PINN使用200Hz数据，TCN使用1000Hz数据，TCN残差需基础PINN训练后生成。
119点TCN窗口在每条保留轨迹内可生成9682个样本，不能跨轨迹构造窗口。
数据集必须按整条轨迹划分。归一化参数只能由训练集估计。
尚未进行正式模型训练或根据模型残差估计时间延迟。

运行环境使用现有F:/anaconda/setup/python.exe，其中已有numpy、scipy和matplotlib。
在PowerShell运行以下命令，output必须是尚不存在的新文件夹。
& 'F:/anaconda/setup/python.exe' 'G:/Project_File/Training/preprocess_torque.py' --input 'G:/Project_File/LNG/model/Train_data/recordings/torque_raw' --output 'G:/Project_File/Training/preprocessed_new'

验证程序
& 'F:/anaconda/setup/python.exe' 'G:/Project_File/Training/verify_preprocess.py'
