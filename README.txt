G1 独立部署包：Cane V6 / model_20000 与普通 Velocity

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
  g1_cane_controller.py               Cane V6 独立控制入口
  g1_velocity_controller.py           普通 Velocity 独立控制入口
  policy_contract_velocity.json       Velocity 专用观测、PD、步态和模型契约
  models/g1_velocity.onnx             Velocity 专用模型
  simulate_cane_g1.py                 Cane 专用 MuJoCo 仿真入口
  simulate_velocity_g1.py             Velocity 专用 MuJoCo 仿真入口
  requirements-sim.txt                可选 MuJoCo 与手柄依赖
  TRAINING_CONTRACT.txt               训练观测、缓存、关节、PD 和来源核对报告

直接启动

克隆包含本版本的独立仓库并进入目录；已复制整个目录时直接进入即可：

  git clone https://github.com/WWWWYYYYAAAA/deploy_g1.git
  cd deploy_g1

支持 Linux x86_64 电脑和 ARM64（aarch64）板载电脑，Python 3.8–3.12。
Python 3.8 自动选择 NumPy 1.24.4、ONNX Runtime 1.19.2；较新 Python 使用
requirements.txt 中对应版本。ONNX Runtime 的 Linux 包要求 glibc >=2.27。
程序仍依赖 NumPy、ONNX Runtime、CycloneDDS 等已安装运行库。
部署不需要 Torch、MuJoCo 或训练环境，默认依赖中不安装 Torch。

需要一键安装时，在目标机器显式运行下面命令。安装程序默认创建本目录
.venv 并安装运行依赖；环境目录只保留在本机，不随仓库上传：

  python3 install.py
  .venv/bin/python g1_cane_controller.py --dry-run --duration 8
  .venv/bin/python g1_cane_controller.py enp3s0

指定使用 Python 3.8 安装：
  python3.8 install.py
如果本目录已有其他 Python 版本的 .venv，安装器会提示版本不匹配；使用
python3.8 install.py --recreate 可备份旧环境后创建3.8环境，不会静默沿用3.10。

ARM64 缺少 CycloneDDS Python 预编译包时，安装器会准备本机原生 DDS 库并
编译 Python 绑定，安装位置仍在 .venv 内；不改系统库、不需要 sudo 安装 DDS。
已有可用的原生安装可通过 CYCLONEDDS_HOME 指定。首次源码构建需要 cmake、
C 编译器、make 和所选 Python 的头文件；缺少时安装器会明确报出系统依赖。
Ubuntu 上对应软件包为 build-essential、cmake、python3.8-dev（按实际Python版本替换）；
若 ensurepip 不可用还需对应的 python3.8-venv。源码构建与依赖下载需要联网。
日常启动无需手动设置 DDS 库路径，程序优先使用安装器为当前环境准备的库。
需要主动重新准备源码绑定时可使用 python3.8 install.py --build-dds。
当前已在 x86_64 上实测 Python 3.8/3.10、预编译包和源码构建两条路径；ARM64
自动选择逻辑已测试，但尚未在真实 G1 ARM64 板上测量推理/发送频率。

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
Cane 右腕装有外露长 0.99m 的手杖，默认右臂姿态也为持杖姿态；Velocity 使用
不带拐杖的普通 G1 模型和对应默认姿态。首次实机验证应在
吊架/可靠支撑下进行。没有在本次配置过程中连接或驱动真实机器人。

两套部署以不同入口启动，分别加载自己的模型和配置；没有 --policy 切换参数。
  python3 g1_cane_controller.py eth0
  python3 g1_velocity_controller.py eth0
实机每次只运行所选的一套控制器。两套复用底层通信/模式/日志实现，运行时
观测、模型、cache/phase 和默认姿态分别创建，不把一种策略的状态交给另一种。

本地 SDK2 物理仿真

在同一份 Python 部署代码上运行完整链路：50Hz 观测/推理/cache -> 500Hz
LowCmd(q/Kp/Kd) -> SDK2 DDS -> MuJoCo 物理 -> LowState -> 部署接收进程。
该模式与 --dry-run 不同：存在真实 DDS 通信和物理反馈，仍只连接本机。
默认物理积分及模拟电机 PD 为 1000Hz（--physics-dt 0.001），LowState 独立
以 500Hz 发布（--state-hz 500）；部署侧继续 500Hz 重发目标、50Hz 获取最新
状态并推理，ONNX 使用 4 个线程。调节物理步长不会改变部署的这两个周期。
--state-hz 必须整除物理频率；物理/发送/接收/推理的实测频率分别看各自日志。

可选安装（已装部署依赖的 .venv 会复用）：
  python3 install.py --sim
已有自选环境时先安装 requirements.txt，再安装 requirements-sim.txt。
模拟依赖固定为 MuJoCo 3.2.3、pygame 2.6.1，两者在 PyPI 均提供 Python3.8
及 Linux x86_64/aarch64 预编译包；较新的 MuJoCo 3.2.7 不支持 Python3.8，
因此没有按 Python 版本切换物理引擎版本。包可安装不等于 ARM 性能已验证。
普通 python3 install.py 不安装这些模拟依赖，真机运行不需要 MuJoCo。

先开模拟器，再在第二个终端启动对应控制器；两个终端都位于 deploy_g1：
  python3 simulate_cane_g1.py
  python3 g1_cane_controller.py --sim

普通 G1 Velocity 使用另一套独立入口：
  python3 simulate_velocity_g1.py
  python3 g1_velocity_controller.py --sim

Cane 保留拐杖模型、1164维输入和三份循环状态；Velocity 使用独立98维输入
（包含步态phase），没有Cane循环cache。两个控制入口固定各自模型类型，
不能用 --model 将两种策略权重相互替换。每次只运行相匹配的一套模拟器与
控制器；两套模拟器使用同一本地DDS域，不能同时启动来控制不同模型。

仿真通讯固定使用 lo 和 DDS domain195，不接受真实网卡或domain0。
--sim 不能同时提供网卡位置参数；真实模式仍执行 MotionSwitcher 接管检查。
模拟器没有机器人自带运动服务，仅 --sim 路径跳过该检查。
GUI 需要可用桌面/OpenGL；无桌面测试使用 --headless。

无手柄、自动站立场景示例（仍需两终端）：
  python3 simulate_cane_g1.py --headless --scenario stand --joystick none --duration 20 --output-dir /tmp/g1_sim_cane_stand
  python3 g1_cane_controller.py --sim --sim-duration 15
普通 Velocity 的对应命令：
  python3 simulate_velocity_g1.py --headless --scenario stand --joystick none --duration 20 --output-dir /tmp/g1_sim_velocity_stand
  python3 g1_velocity_controller.py --sim --sim-duration 15
将 stand 改为 walk 可测试预设的低速前进。每次使用新的输出目录，避免混淆
不同策略或条件的仿真结果。模拟器 --duration 从自身启动后计时，第二个终端
应及时启动控制器，或增加模拟器时长，保证自动场景有足够运行时间。
--sim-duration 仅限制模拟控制器的运行时长；--duration 仍是 --dry-run 的时长。
控制器的完整日志继续写入 logs/，其中记录模拟来源；模拟器物理轨迹与汇总
写入 --output-dir。模拟数据不应作为真实机器人事故数据标注或上传。

手动仿真使用 Xbox 手柄：LT+方向上依次进入 DEFAULT、POLICY，POLICY 中
再次按进入阻尼；LT+方向下随时阻尼。左摇杆平移，右摇杆左右转向。
仿真初始化的虚拟支撑只用于启动/默认姿态过程，行走分析必须区分支撑开启
和释放后的数据，不能将支撑下的站稳当作策略能够自行站稳。
默认在识别到 POLICY 的 PD 后 0.3 秒释放支撑；--keep-support 只用于诊断。
summary.json 分别记录计时/日志健康、支撑释放、无支撑策略时长和跌倒状态；
自动 stand 至少需要 2 秒、walk 至少需要 8 秒无支撑策略数据才可能通过。
有跌倒时退出码为 2，计时/日志异常或场景未完成时为 3，不能只凭程序有输出
或仍在支撑下就判定策略通过。

模型保留训练的关节、惯量、碰撞和对应附件，按关节名映射 SDK 编号。
模拟电机每个物理步计算一次 PD 后施加力矩，并施加模型力矩限幅；不会把
已算出的PD力矩再送入位置执行器做第二次PD。通信/反馈延迟和执行器响应
等可调参数见 simulate_cane_g1.py --help 或 simulate_velocity_g1.py --help；
它们是显式实验条件，不是实机标定值。
这能检查同一部署程序的闭环、缓存和目标下发；仍不复现宇树固件内部的
并联腰/踝传动、电气控制、摩擦和热保护，模拟稳定不能证明实机稳定。

参考官方 SDK2 仿真接口：
  https://github.com/unitreerobotics/unitree_mujoco
  https://github.com/unitreerobotics/unitree_mujoco/blob/main/simulate_python/unitree_sdk2py_bridge.py
当前运行链路使用 SDK2 DDS + MuJoCo，没有引入 unitree_ros2 运行时。
https://github.com/unitreerobotics/unitree_ros2 提供 ROS 2 消息/通信及控制示例；
该项目可用于 ROS 2 接入，但本包的 Python 部署和仿真不依赖 ROS 2。

2026-12-06 本机验证（x86_64，Python3.8/3.10）：
  Cane 与 Velocity 的独立 DDS 站立/行走场景均通过，释放支撑后持续7.6–12.6秒；
  前进指令序列为0/.13/.4/0 m/s。另测Cane命令/反馈各4ms延迟、5ms电机时间常数，
  本次也未触发跌倒判据；这些延迟是假设测试条件，尚未对应实机测量。
  5次场景日志完整，发送499.88–500.02Hz、策略约50Hz、物理实时比例0.9977–0.9996。
  其中Velocity站立漏过2个发送槽，其余场景为0；不会将设定频率当作实测频率。
  汇总：validation/mujoco_dds_closed_loop_20261206.json。
  Python3.8和3.10各225项回归通过，另将目录复制到其他位置运行两种策略验证独立性。
  缓存逐步检查见validation/cache_lifecycle_audit_20261206.json及worker对应报告。
  尚未进行真实Xbox、ARM板性能或实机运动测试，实机失控根因仍待现场日志。
依赖包版本及平台文件：
  https://pypi.org/project/mujoco/3.2.3/#files
  https://pypi.org/project/pygame/2.6.1/#files

手柄及模式

  启动：读取有效 LowState，使用 MotionSwitcher 释放原运动模式，确认模式名
        为空后开始持续发送阻尼；日志显示当前模式、释放请求和确认结果。
        查询或释放失败则报错退出，不进入策略；这是释放控制模式，不是永久
        停用机器人系统服务。该接管顺序已离线测试，仍需在实机检查确认日志。
  L2+上：第一次进入默认姿态；3 秒内从进入时实测角插值到训练默认角。
         默认阶段 Kp、Kd 均为 policy 标称值的 3 倍。
  松开再按 L2+上：插值完成且最大关节误差 <=0.25rad 后进入 policy。
         提前按不会排队，需完成后重新按。长按只触发一次。
  policy 中松开再按 L2+上：立即进入阻尼，由 500Hz 发送侧直接处理。
         进入 policy 时一直按住上键不会触发退出；退出后须重新松开按键，
         下一次上键从默认姿态流程开始，不能直接恢复旧策略目标或 cache。
  L2+下：任何阶段立即切换阻尼，优先于上键；由 500Hz 发送侧直接处理。
  左摇杆前后：vx；左右：vy；右摇杆左右：骨盆 yaw rate。
  Cane 的 waist_yaw_target 始终为 0；三个腰电机继续执行模型输出。
  Velocity 只有 vx/vy/wz 三个指令，没有额外 waist_yaw_target 通道。
  Ctrl+C / SIGTERM：发送 0.5 秒阻尼后退出。

阻尼参数为 Kp=0、Kd=3、dq=0、tau=0（可用 --damping-kd 修改）。阻尼不维持站姿。
policy 下发送 q=default+scale*action、训练 PD、dq=0、tau=0，由电机端完成 PD。
Cane 训练只对腰 yaw 最终目标裁剪到 ±2.40856rad，其余目标沿用训练行为。
Velocity 沿用它自己的训练动作处理，没有额外的腰 yaw 裁剪。

调度

主进程负责 SDK LowCmd，周期 2ms（500Hz）；独立 spawn 控制进程每20ms运行一次。
50Hz控制进程完成手柄命令、模式转换、初始化轨迹、观测、推理、动作转位置、
训练裁剪和有限值检查，发布最终q/Kp/Kd与命令序号。初始化仍在3秒内平滑到默认
姿态，但只按50Hz更新目标。policy相邻输出之间不插值、不平滑、不额外限速。
另一个独立进程负责 LowState 的 DDS 反序列化、CRC、状态和手柄解析，避免
高频状态接收回调与发送循环争用同一个 Python GIL。接收进程退出会切回阻尼。
CPU ONNX Runtime intra_op=4，inter_op=1，sequential，关闭闲置 spinning。
发送侧共享内存读取使用非阻塞锁；不等待模型执行、状态接收或cache文件写入。
发送侧只取标量状态（按键/时间/机器模式）和最新目标，检查阻尼与超时，按序号
重发SDK命令；不构建观测、不写推理输入、不计算轨迹或动作转位置。
同一份q/PD在两个控制步之间通常重发10次；历史/cache只随50Hz推理推进。
命令序号未变化时直接复用CRC和SDK原始序列化结果，不逐周期比较数组字节。
新命令到达立即替换，不补发中间点；每个2ms周期仍调用真正的SDK DDS Write。
CRC 使用同一SDK算法和字段打包，仅去除Python逐字节转换；未关闭校验。
LowState 或 policy 结果超过 100ms、worker 故障、NaN/Inf 均切回阻尼。
重新进入policy使用新的epoch；发送侧急停另递增阻尼请求代号，控制进程确认
后才能接受其后续目标，推理途中产生的旧命令不能在松开急停后恢复运动。
每秒显示一次实际循环频率，例如：
  mode=POLICY | 发送循环=500.0 Hz | 推理循环=50.0 Hz | 模型调用=50.0 Hz | infer_ms=0.900 | missed_send_slots=0
三个 Hz 都按最近约1秒的计数差/实际时间差计算：阻尼和初始化时推理进程仍
循环约50Hz，但模型调用为0Hz；模式切换当秒包含两个阶段，模型调用可能暂时
显示25Hz等中间值。infer_ms 是最近一次有效推理的耗时。
日志另外显示有效状态的接收Hz，以及各阶段微秒耗时的“平均/最大”：
  work_us：读取标量状态和已完成的目标、发送侧阻尼与超时检查。
  prepare_us：命令字段更新、CRC或缓存检查。
  write_us：SDK DDS Write（新命令第一次发送也包含序列化）。
  wake_late_us：实际唤醒时间超过计划发送时刻的延迟。
例如 write_us=8.0/60.0 表示最近一秒平均8微秒、最大60微秒。这些字段便于
区分DDS发送开销和操作系统调度延迟。周期日志在后台输出，慢终端不会阻塞
发送；只保留最新一条周期状态，模式/故障事件另外使用有界队列。
这是普通 Linux/Python 的定时目标，系统负载仍可能影响调度。missed_send_slots
累计跳过的2ms时间槽，频率和耗时测量不能视为硬实时保证。

如果 ARM 部署只达到约200Hz，更新代码后先测本机完整 DDS 路径：
  git pull --ff-only
  python3 benchmark_transport.py --duration 9 --output /tmp/g1_transport.json
测试固定使用 lo、domain 194 和随机非机器人话题，包含500Hz模拟LowState、
独立接收进程、真实4线程ONNX、阻尼/默认/policy三个阶段，并在订阅端统计
真正收到的命令Hz；不调用 MotionSwitcher，不给机器人发命令。
随后按原方式部署即可，无新增依赖：
  python3 g1_cane_controller.py eth0
若频率仍低，请保留包含 work_us/prepare_us/write_us/wake_late_us 的日志，
对照本机测试结果定位；不要把仅 --dry-run 达到500Hz当作真实DDS验证。

Cane 输入命令默认范围 vx/vy 为 ±1m/s，yaw rate 为 ±1.25rad/s；Velocity
默认 vx/vy 为 ±1m/s、yaw rate 为 ±1rad/s。两者摇杆死区均为 0.08。
可在首次实机调试时使用较低幅值，例如：
  python3 g1_cane_controller.py enp3s0 --max-vx 0.3 --max-vy 0.2 --max-wz 0.3
Cane 训练 simplified_mode 实际开放地形采样 vx=[-0.5,1.0]、vy=[-0.5,0.5]；
默认手柄幅值取配置的总范围，具体分布差异见训练报告。

只读输入诊断

先停止正在运行的部署控制器，并确认机器人已处于不会行走的状态，再推杆采样。
这不是复现跌倒：诊断脚本不接管或停止其他控制器，其他控制器仍可能响应手柄。
脚本只订阅 rt/lowstate，不创建 LowCmd 发布器、不调用 MotionSwitcher、不发命令、
不加载模型。可在只有本 deploy_g1 目录的目标机器上运行：

  python3 diagnose_inputs.py enp3s0 --duration 10 --output ./cache/inputs.npz

每秒显示原始 axes(lx,ly,rx)、映射 command(vx,vy,wz,waist)、重力方向、
最大关节速度、状态接收年龄；每20ms记录一次，Ctrl+C/SIGTERM 保存已采集部分。
产生 inputs.npz 和 inputs.json；NPZ 含 q、dq、quat(wxyz)、gyro、axes、keys、
command、gravity、tick、时间戳、state_age（秒）及 present/fresh/new_tick 标志。
没有状态的样本保留 NaN；重复tick不会刷新接收时间，逆序tick会被拒绝，
uint32正常回绕仍有效。只剩旧包时超过100ms标为STALE。机器人重启造成tick
明显回退时，应重启部署重新接管，不自动接受新的tick基线继续旧策略。
state_age 是本机接收后的时间，不代表硬件时间戳或完整网络延迟。
JSON 包含接收/拒收数量、输入范围、Python/架构、git版本和配置哈希；
加 --hash-model 可仅计算模型文件哈希，不进行推理。无git时版本记录为null。
若部署时设置了 --max-vx/--max-vy/--max-wz，诊断时传入相同参数以比较命令。
文件使用 np.load(path, allow_pickle=False) 读取。终端和JSON会指出没有有效状态，
包括CRC错误、非PR或非mode_machine=5的帧；请连同这两个文件保留用于排查。

完整运行日志（保存在本 deploy_g1 仓库）

默认启动即启用完整日志，原启动命令不变：
  python3 g1_cane_controller.py eth0

终端会打印本次目录 deploy_g1/logs/日期时间_唯一编号/。每次运行新建目录；
--log-dir 可指定其他父目录，--no-log 显式关闭。建议保留默认日志用于实机排查。
文件初始化失败会在接管运动模式之前报错；运行中的写盘错误/掉记录会显示
log_error/log_drop，并记录到摘要，不能把这种日志视为完整采集。

记录内容：
  state：每条接收到的 LowState，完整35电机字段（q/dq/ddq/tau_est/温度/电压/
         状态码等）、完整IMU、40字节手柄、tick、CRC和保留字段，以及接收时间、
         接受/重复/拒绝标志。保存的是SDK CRC打包布局，不是网络pcap或DDS CDR。
  send：每次500Hz发送尝试的目标q/dq/tau/Kp/Kd、完整LowCmd、命令序号、模式、
        epoch/generation、SDK Write是否成功、是否真正尝试Write、准备/发送耗时、
        状态年龄、调度迟到/漏槽。SDK Write成功不等于机器人已收到或执行。
  policy：每次50Hz控制/推理的完整观测、实测状态、手柄指令、上一原始action、
          本次action、最终q/PD、模式、按钮、时戳、命令序号和迟到结果丢弃标志。
          Cane 保存1164维观测、97维帧、cache/h/height推理前后全部内容及reset；
          Velocity 保存98维观测（含phase），没有伪造的Cane循环cache字段。
  event：模式切换、接管原控制器、故障、频率统计和退出过程。

三个生产进程只向有界共享内存缓冲区复制记录；独立日志进程写盘和gzip压缩。
缓冲区满时不等待，递增丢记录计数；不能承诺任意磁盘/CPU负载下零丢失。
正常Ctrl+C先执行原有阻尼退出，再排空日志。断电/强杀可能留下未完成末卷；
分析器会将缺少摘要、分卷损坏、序号缺口、掉记录或未写完标为不完整。

每次目录包含 manifest.json（版本、模型哈希、配置及格式）、summary.json
（写入/丢失/完整性统计）和 volume_*.g1log.gz 分卷。每卷未压缩数据最多16MiB，
压缩文件小于GitHub单文件限制；模型本体不重复写入每次日志。录制原始数据
不使用pickle，不需要安装额外库。只读分析需要Python 3.8及NumPy，不用SDK/ONNX：

  python3 analyze_log.py logs/运行目录名
  python3 analyze_log.py logs/运行目录名 --timeline

将“运行目录名”替换为终端打印的本次目录。分析产生 analysis.json；--timeline
另写50Hz的 timeline.csv，含命令、推理耗时、倾斜角、逐关节实测/目标和估算PD。
analysis.json 包含日志完整性、实际记录频率、各关节峰值、观测/cache非有限值、
命令变化和模式事件。发送Hz指本机SDK Write成功记录频率，不是机器人接收频率。
估算PD用同一控制快照计算，不是电机实测力矩；统计不能单独确定共振根因。

实机结束录制后，同步到当前同一个 WWWWYYYYAAAA/deploy_g1 仓库：
  git add -- logs/运行目录名/manifest.json logs/运行目录名/summary.json logs/运行目录名/*.g1log.gz
  git commit -m "Add G1 deployment log"
  git push origin main

如已分析，也可git add该次analysis.json后再提交。timeline.csv是可从原始分卷
重新生成的派生文件，可留在本机；同步原始分卷即可保留全部记录。
不要在运行尚未结束时提交正在写入的目录。logs/不会被默认忽略，不另建日志仓库。
测试生成的模拟日志不作为实机日志上传；manifest中的simulated字段说明来源。

开启完整日志后的本机验证（x86_64，未连接实机）：
  validation/flight_recording_loopback_python310.json：30秒真实本机DDS发送/
  接收15000包，499.999Hz，漏槽0，CRC抽检错误0；完整state/send/policy记录
  无丢失、无未写入，5个分卷可被分析器全部读回。
  validation/flight_recording_python38.json：Python3.8的8秒真实ONNX dry-run
  日志完整；模拟发送正确标为simulated，不计入实际SDK Write成功次数。
  此前日志版本的180项回归在Python3.8/3.10均通过。ARM和实机闭环仍需查看实际日志。
可在目标电脑离线测量开启日志后的频率（固定lo/domain194，不连接机器人）：
  python3 -E benchmark_transport.py --duration 9 --log-dir /tmp/g1_log_benchmark
每次请使用新的测试目录；日志初始化失败会在接管机器人前停止启动。

2026-12-07 公开部署代码对照与运行时修复

审查了unitree_rl_gym(3697 star)、rl_sar(1521)、unitree_rl_lab(1484)、
unitree_rl_mjlab(751)，以及LeggedLab(612)的独立部署库LeggedLabDeploy(100)。
数字为本次GitHub API查询快照；固定commit和逐项引用保存在
validation/github_deployment_review_20261207.json。

本轮修复了逆序状态刷新新鲜度、重复急停未撤销已恢复命令，以及短按急停被
最新状态覆盖的问题。接收端保留有效L2+下/上的累计按下次数；POLICY记录
进入时的上键计数，使进入按键与后续退出按键可区分。发送端只增加标量比较，
不增加插值、逐关节检查或推理。策略权重、训练PD、观测/缓存和频率均未修改。
这能处理已接收到的按键事件，不能恢复网络中未到达的数据包。

官方rl_gym的12动作策略固定腰/手臂，不能将其大PD直接用于本包29动作模型；
rl_lab的Isaac交错关节映射、缩放和5帧history也不能移植到本包权重。
新版mjlab的phase规则与本包旧velocity checkpoint存在版本差异，本包继续
遵循原训练配置。上述修复尚未被现场事故日志证实为实机推杆发散的根因。
修复后Python3.8/3.10各243项测试通过。Python3.8本机DDS测试9秒发送/接收
4500包，499.995Hz、漏槽0、CRC错误0；两套MuJoCo前推回归也通过。
验证见validation/github_review_transport_20261207.json和physics对应报告；
均为x86本机结果，不代表ARM板或实机测试。

Cane 缓存保留和提取

连续 policy 步把 cache_out、h_out、height_out 分别回传给下一步三个状态输入。
退出/重入 policy 清空三组状态和 last_action；首次观测复制填满 12 帧历史。
height_in 是上次预测的地形图，无需外接高度图输入。last_action 保存上一步
原始动作，不是最终位置目标。500Hz发送不推进50Hz的历史或网络状态。

启用诊断提取（退出 policy 时保存，文件写入在推理进程中）：
  python3 g1_cane_controller.py enp3s0 --cache-dir ./cache

npz 包含 cache[1,90,55]、h_in[1,1,350]、height_in[1,160]、
observation_history[12,97]、previous_action[29]、epoch、policy_steps 和模型 SHA256。
使用 np.load(path, allow_pickle=False) 读取。文件为诊断用途，不把旧 cache 恢复
到重启后的真实机器人，因为机器人状态与时间已变化。

Velocity 的 --cache-dir 保存的是诊断快照：当前98维观测、previous_action、
policy_steps、epoch、模型SHA和 recurrent_state_present=False；该策略没有
cache/h/height，也不拼接12帧历史。其步态计数每个50Hz策略步递增，进入新
POLICY时清零；摇杆回中时不重置步数，phase是否置零按训练的指令阈值计算。

检查与复现（在 deploy_g1 目录）

  python3 -E check_sdk.py
  python3 -E check_sdk.py --loopback

回归测试可选；若缺少 pytest，可手动安装 requirements-dev.txt 后运行：
  python3 -m pip install -r requirements-dev.txt
  python3 -E -m pytest -q

check_sdk --loopback 仅用 lo、domain 191、随机测试 topic。
benchmark_dds.py 使用 lo、domain 192、随机测试 topic，同时运行4线程50Hz推理；
它每包修改测试序号，会强制重建CRC/序列化，属于额外打包压力测试，完整部署
重发性能以benchmark_transport.py为准：
  python3 -E benchmark_dds.py --seconds 5

当前500Hz重发结构的本机验证（x86_64）：
  validation/resend_500hz_python310.json：Python3.10，30秒发送/接收15000包，
  平均499.999Hz，漏过2ms调度槽0个，CRC抽检错误0，控制/策略约50Hz。
  validation/resend_500hz_python38.json：Python3.8，9秒发送/接收4500包，
  平均499.995Hz，漏过调度槽0个，CRC抽检错误0。
上述500Hz版本的108项回归测试在Python3.8/3.10均通过，含按序号重发、目标阶跃、急停代号隔离、
初始化与policy cache/历史重置；ARM板和真实机器人网络仍需复测。

以下1000Hz报告保留其当时的历史实测结果，不代表当前500Hz配置：
随包 validation/dds_loopback.json 记录的一次5秒测量发送/接收999.39Hz，
无丢包或CRC错误；跳过3个1ms调度槽，最大发送间隔3.84ms，推理50Hz。
该测量不包含实机LowState解析和物理网络，应在实际部署电脑重复测量。
validation/transport_loopback_python310.json 和 transport_loopback_python38.json
记录独立状态接收、真实DDS及真实ONNX的完整本机测试：x86上9秒发送约
999.5/999.7Hz，接收命令频率基本一致，CRC错误0；尚未实测ARM板或机器人网络。
此轮80项回归测试在Python3.8和3.10均通过，覆盖CRC/线格式等价、命令缓存失效、
状态接收时间戳与非阻塞读取、手柄/超时阻尼，以及慢终端下的日志行为。
validation/onnx_pt_parity.json 记录 ONNX/PT连续120步比较结果，最大动作绝对
误差约1.91e-6，覆盖全部三份状态及 reset。
validation/joint_observation_audit.json 记录再次核对的29关节逐项映射、精确PD、
观测索引及12帧顺序；SDK状态到位置命令的编号贯通检查与46项回归测试均通过。
validation/python38_compatibility.json 记录Python版本、架构安装路径和兼容性验证；
validation/python38_model_parity.json 记录Python3.8/ORT1.19.2与原环境120步对比。

verify_policy.py 用真实模型验证120步 cache 和 reset：
  python3 -E verify_policy.py models/policy_model_20000.onnx

2026-12-06 实机失稳排查记录：
  validation/real_robot_alignment_audit_20261206.json
  从原始训练 checkpoint 直接加载 CaneActor 与部署模型逐步比较160步，ONNX
  最大动作误差1.91e-6。另在真实训练MuJoCo环境对比150步，单帧/历史观测最大
  差2.24e-8，动作转目标计算一致（物理仿真目标按训练随机encoder bias校正）。
  这些是离线对齐证据，不证明实机闭环稳定；推杆后的共振/跌倒原因尚未确定。
  明确差异：训练项目手柄play死区0.12、非零平移速度至少0.4m/s；当前部署死区
  0.08、不设置最低速度。自动平地训练也包含较小速度，因此不能据此认定失稳
  根因。本次没有修改PD或抬高最低速度；先用只读诊断确认实机输入及运行版本。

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
  https://github.com/eclipse-cyclonedds/cyclonedds/tree/0.10.5
  https://github.com/eclipse-cyclonedds/cyclonedds-python/tree/0.10.2
