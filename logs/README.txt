本目录存放 deploy_g1 每次运行的完整日志，同步目标仍是本仓库：
https://github.com/WWWWYYYYAAAA/deploy_g1

python3 g1_cane_controller.py eth0
默认生成 logs/日期时间_唯一编号/，终端会打印确切路径。
正常退出后目录内有 manifest.json、summary.json、volume_*.g1log.gz。
不要在写入尚未结束时提交目录。日志drop/error或断电会导致记录不完整，
分析器与summary.json会明确指出，不能把“有文件”当作完整采集。

离线分析（只需Python 3.8和NumPy）：
  python3 analyze_log.py logs/运行目录名
可加 --timeline 生成50Hz timeline.csv。analysis.json可随原始日志提交；
timeline.csv可由原始分卷重建，不必上传这个可能较大的派生文件。

在deploy_g1仓库根目录，将“运行目录名”替换为实际目录后执行：
  git add -- logs/运行目录名/manifest.json logs/运行目录名/summary.json logs/运行目录名/*.g1log.gz
  git commit -m "Add G1 deployment log"
  git push origin main

这些命令只上传选中的本次数据，不另建GitHub仓库。每个原始分卷未压缩上限16MiB，
gzip分卷不需要Git LFS。若日志被断电打断而没有summary.json，仍可提交现有
manifest和分卷，保留缺少正常退出证据的事实，不手工补造完整摘要。

记录涵盖LowState、LowCmd发送尝试、50Hz观测/动作/策略记忆、模式和时序。
不是摄像头/音频/网络pcap录制。具体字段及限制见上级README.txt。
