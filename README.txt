G1 cane V6 / model_20000 独立部署包

整个 deploy_g1 目录可直接复制到目标电脑使用，也可克隆包含本版本的
deploy_g1 仓库。本目录即独立仓库根目录，不需要外层 unitree_sdk2_python。
同步目标：https://github.com/WWWWYYYYAAAA/deploy_g1.git
官方上游 unitree_sdk2_python 暂不包含本次部署代码；仅克隆官方原仓库不会
自动得到这些文件。以下 clone 命令适用于已同步本版本的目标仓库。

运行所需权重、配置和 SDK 源码均包含在本目录，不依赖原训练工程或其目录
层级。控制程序全部使用 Python，直接调用目录内的 vendor SDK；无需单独
安装 SDK。提供可选 Python 一键安装程序 install.py；控制程序不会自动
触发安装，安装程序也不会启动机器人。所有入口均为 Python，不含 .sh。

  models/policy_model_20000.onnx       默认 CPU 推理模型
  models/policy_model_20000.pt         对应有状态 TorchScript，供可选一致性检查
  policy_contract.json                精确默认角、PD、action scale、关节映射和哈希
  config/training_env.yaml            原训练环境配置副本，供审计
  config/training_agent.yaml          原训练算法配置副本，供审计
  vendor/                            随包本地 Unitree SDK2 Python 源码
  install.py                         可选一键安装，默认创建本目录 .venv
  TRAINING_CONTRACT.txt               训练观测、缓存、关节、PD 和来源核对报告

直接启动

克隆包含本版本的独立仓库并进入目录；已复制整个目录时直接进入即可：

  git clone https://github.com/WWWWYYYYAAAA/deploy_g1.git
  cd deploy_g1

使用已有 Python 运行即可（本次验证为 Python 3.10）。程序仍依赖 NumPy、
ONNX Runtime、CycloneDDS 等已安装运行库，版本清单见 requirements.txt。
部署不需要 Torch、MuJoCo 或训练环境，默认依赖中不安装 Torch。

需要一键安装时，在目标机器显式运行下面命令。安装程序默认创建本目录
.venv 并安装运行依赖；环境目录只保留在本机，不随仓库上传：

  python3 install.py
  .venv/bin/python g1_cane_controller.py --dry-run --duration 8
  .venv/bin/python g1_cane_controller.py enp3s0

已有依赖时跳过 install.py，直接使用现有 Python：

  # 离线演练：真实 ONNX，模拟状态，不创建 DDS，不给机器人发命令
  python3 g1_cane_controller.py --dry-run --duration 8

  # 实机：网卡名直接放在脚本后，将 enp3s0 替换成实际网卡名（ip -br addr 查看）
  python3 g1_cane_controller.py enp3s0

程序按自身所在目录定位模型、配置和 vendor SDK，也可从任意工作目录调用：
  python3 /path/to/deploy_g1/g1_cane_controller.py --dry-run
无需设置训练目录的 PYTHONPATH。
下文示例中的 python3 指已安装运行依赖的解释器；若使用一键安装的环境，
替换为 .venv/bin/python 即可，不需要再次安装或激活环境。

实际控制面向 29DOF、腰部未机械锁死的 G1（mode_machine=5，PR）。模型训练资产
右腕装有外露长 0.99m 的手杖，默认右臂姿态也为持杖姿态。首次实机验证应在
吊架/可靠支撑下进行。没有在本次配置过程中连接或驱动真实机器人。

手柄及模式

  启动：读取有效 LowState、确认/释放高层运动服务后，持续发送阻尼。
  L2+上：第一次进入默认姿态；3 秒内从进入时实测角插值到训练默认角。
         默认阶段 Kp、Kd 均为 policy 标称值的 3 倍。
  松开再按 L2+上：插值完成且最大关节误差 <=0.25rad 后进入 policy。
         提前按不会排队，需完成后重新按。长按只触发一次。
  L2+下：任何阶段立即切换阻尼，优先于上键；由 1000Hz 发送侧直接处理。
  左摇杆前后：vx；左右：vy；右摇杆左右：骨盆 yaw rate。
  waist_yaw_target 始终为 0；三个腰电机继续执行模型输出。
  Ctrl+C / SIGTERM：发送 0.5 秒阻尼后退出。

阻尼参数为 Kp=0、Kd=3、dq=0、tau=0（可用 --damping-kd 修改）。阻尼不维持站姿。
policy 下发送 q=default+scale*action、训练 PD、dq=0、tau=0，由电机端完成 PD。
训练只对腰 yaw 最终目标裁剪到 ±2.40856rad，其余目标沿用训练行为。

调度

主进程负责 SDK LowCmd，周期 1ms；独立 spawn 子进程每 20ms 推理一次。
CPU ONNX Runtime intra_op=4，inter_op=1，sequential，关闭闲置 spinning。
主进程共享内存读写使用非阻塞锁；不等待模型执行或 cache 文件写入。
同一份 q/PD 在两个推理步之间持续发送；历史/cache 每个推理步仅更新一次。
LowState 或 policy 结果超过 100ms、worker 故障、NaN/Inf 均切回阻尼。
重新进入 policy 使用新的 epoch，旧推理结果不能覆盖新模式。
这是普通 Linux/Python 的定时目标，运行日志报告实际 Hz 和 missed_send_slots，
不能将离线主机测量视为 G1 部署电脑的硬实时保证。

输入命令默认范围 vx/vy 为 ±1m/s，yaw rate 为 ±1.25rad/s；摇杆死区 0.08。
可在首次实机调试时使用较低幅值，例如：
  python3 g1_cane_controller.py enp3s0 --max-vx 0.3 --max-vy 0.2 --max-wz 0.3
训练 simplified_mode 实际开放地形采样 vx=[-0.5,1.0]、vy=[-0.5,0.5]；
默认手柄幅值取配置的总范围，具体分布差异见训练报告。

缓存保留和提取

连续 policy 步把 cache_out、h_out、height_out 分别回传给下一步三个状态输入。
退出/重入 policy 清空三组状态和 last_action；首次观测复制填满 12 帧历史。
height_in 是上次预测的地形图，无需外接高度图输入。last_action 保存上一步
原始动作，不是最终位置目标。1000Hz 发送不推进 50Hz 的历史或网络状态。

启用诊断提取（退出 policy 时保存，文件写入在推理进程中）：
  python3 g1_cane_controller.py enp3s0 --cache-dir ./cache

npz 包含 cache[1,90,55]、h_in[1,1,350]、height_in[1,160]、
observation_history[12,97]、previous_action[29]、epoch、policy_steps 和模型 SHA256。
使用 np.load(path, allow_pickle=False) 读取。文件为诊断用途，不把旧 cache 恢复
到重启后的真实机器人，因为机器人状态与时间已变化。

检查与复现（在 deploy_g1 目录）

  python3 -E check_sdk.py
  python3 -E check_sdk.py --loopback

回归测试可选；若缺少 pytest，可手动安装 requirements-dev.txt 后运行：
  python3 -m pip install -r requirements-dev.txt
  python3 -E -m pytest -q test_controller.py test_portable.py

check_sdk --loopback 仅用 lo、domain 191、随机测试 topic。
benchmark_dds.py 使用 lo、domain 192、随机测试 topic，同时运行4线程50Hz推理：
  python3 -E benchmark_dds.py --seconds 5

随包 validation/dds_loopback.json 记录的一次5秒测量发送/接收999.39Hz，
无丢包或CRC错误；跳过3个1ms调度槽，最大发送间隔3.84ms，推理50Hz。
该测量不包含实机LowState解析和物理网络，应在实际部署电脑重复测量。
validation/onnx_pt_parity.json 记录 ONNX/PT连续120步比较结果，最大动作绝对
误差约1.91e-6，覆盖全部三份状态及 reset。
validation/joint_observation_audit.json 记录再次核对的29关节逐项映射、精确PD、
观测索引及12帧顺序；SDK状态到位置命令的编号贯通检查与46项回归测试均通过。

verify_policy.py 用真实模型验证120步 cache 和 reset：
  python3 -E verify_policy.py models/policy_model_20000.onnx

可选 TorchScript 比较，需要在具备 Torch 的 Python 环境执行：
  python3 -E verify_policy.py models/policy_model_20000.onnx \
    --torchscript models/policy_model_20000.pt

默认部署只调用 ONNX；.pt 作为对应验证资产保留。main 核对 ONNX SHA256，
避免其他模型误配当前 PD/关节配置。换模型必须同步重新核对契约。
policy_contract.json 的 sources 文件路径均相对 deploy_g1 仓库根目录；provenance 中的
历史训练路径仅供追溯，目标电脑不需要这些原始目录。

参考：
  https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/low_level/g1_low_level_example.py
  https://onnxruntime.ai/docs/performance/tune-performance/threading.html
