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
右腕装有外露长 0.99m 的手杖，默认右臂姿态也为持杖姿态。首次实机验证应在
吊架/可靠支撑下进行。没有在本次配置过程中连接或驱动真实机器人。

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
  waist_yaw_target 始终为 0；三个腰电机继续执行模型输出。
  Ctrl+C / SIGTERM：发送 0.5 秒阻尼后退出。

阻尼参数为 Kp=0、Kd=3、dq=0、tau=0（可用 --damping-kd 修改）。阻尼不维持站姿。
policy 下发送 q=default+scale*action、训练 PD、dq=0、tau=0，由电机端完成 PD。
训练只对腰 yaw 最终目标裁剪到 ±2.40856rad，其余目标沿用训练行为。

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

输入命令默认范围 vx/vy 为 ±1m/s，yaw rate 为 ±1.25rad/s；摇杆死区 0.08。
可在首次实机调试时使用较低幅值，例如：
  python3 g1_cane_controller.py enp3s0 --max-vx 0.3 --max-vy 0.2 --max-wz 0.3
训练 simplified_mode 实际开放地形采样 vx=[-0.5,1.0]、vy=[-0.5,0.5]；
默认手柄幅值取配置的总范围，具体分布差异见训练报告。

只读输入诊断

先停止 g1_cane_controller.py，并确认机器人已处于不会行走的状态，再推杆采样。
这不是复现跌倒：诊断脚本不接管或停止其他控制器，其他控制器仍可能响应手柄。
脚本只订阅 rt/lowstate，不创建 LowCmd 发布器、不调用 MotionSwitcher、不发命令、
不加载模型。可在只有本 deploy_g1 目录的目标机器上运行：

  python3 diagnose_inputs.py enp3s0 --duration 10 --output ./cache/inputs.npz

每秒显示原始 axes(lx,ly,rx)、映射 command(vx,vy,wz,waist)、重力方向、
最大关节速度、状态接收年龄；每20ms记录一次，Ctrl+C/SIGTERM 保存已采集部分。
产生 inputs.npz 和 inputs.json；NPZ 含 q、dq、quat(wxyz)、gyro、axes、keys、
command、gravity、tick、时间戳、state_age（秒）及 present/fresh/new_tick 标志。
没有状态的样本保留 NaN；同一tick不会刷新接收时间，超过100ms标为STALE。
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
  policy：每次50Hz控制/推理的完整1164维观测、97维帧、实测状态、手柄指令、
          上一原始action、本次action、最终q/PD、cache/h/height推理前后全部内容，
          模式、按钮、时戳、命令序号，以及迟到结果是否被丢弃；另记录cache reset。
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
  当前180项回归在Python3.8/3.10均通过。ARM和实机闭环仍需查看实际日志。
可在目标电脑离线测量开启日志后的频率（固定lo/domain194，不连接机器人）：
  python3 -E benchmark_transport.py --duration 9 --log-dir /tmp/g1_log_benchmark
每次请使用新的测试目录；日志初始化失败会在接管机器人前停止启动。

缓存保留和提取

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
