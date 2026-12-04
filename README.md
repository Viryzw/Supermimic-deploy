# SuperMimic → Unitree G1（29 DoF）

Python 以 50 Hz 运行 ONNX 策略，C++ Unitree SDK2 bridge 以 500 Hz 收发
`rt/lowstate` / `rt/lowcmd`，使用 PR 关节控制模式。

当前 `assets/policy.onnx` 为 **proprio actor**，H=1，输入为 733 维
（93 维本体观测 + 640 维动作目标）。只需 LowState 中的关节和骨盆 IMU 数据，
**不需要骨盆高度、线速度或估计器，也不要传入 odometry 参数**。
模型未内嵌参考动作，运行时必须指定 `--motion`。

以下命令均在本目录执行：

```bash
cd /home/unitree/code/Supermimic-Deploy-yzw
```

## 1. Conda 环境

首次创建环境（已有 `sm_deploy` 时跳过创建）：

```bash
conda create -n sm_deploy python=3.10 -y
conda activate sm_deploy
python -m pip install -r requirements.txt
python -c "import numpy, onnxruntime; print('依赖正常')"
```

后续每次打开终端，执行 `conda activate sm_deploy` 并进入本目录即可。
运行和离线校验仅需 NumPy、ONNX Runtime，无需 PyTorch、CUDA 或 Python SDK2。
站立和动作收尾也使用 ONNX 推理，随仓库提供 `assets/standing.onnx` 和
`assets/cooldown.onnx`；无需在部署环境安装 PyTorch。

## 2. C++ SDK2 构建

在实际部署的 Linux x86_64 / aarch64 机器上构建。Ubuntu/Debian 安装构建工具：

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git
bash setup_cpp.sh
```

脚本自动下载固定版本的 Unitree SDK2 到 `build/vendor/unitree_sdk2`，
编译生成 `build/g1_bridge`。首次下载需要网络，使用 SDK 自带的配套 DDS 库。

如已有支持 G1 HG 消息的 SDK2，可指定其目录后构建：

```bash
export UNITREE_SDK2_ROOT=/path/to/unitree_sdk2
bash setup_cpp.sh
```

当前目录已有 `build/g1_bridge`。更换机器、CPU 架构或修改 C++ 源码后应重新构建。
默认离线校验不需要此 bridge，DDS 回环和真机部署需要。

## 3. verify.py：离线校验

使用当前模型、参考动作和训练 XML，先校验 100 帧：

```bash
python verify.py \
  --policy assets/policy.onnx \
  --motion assets/dance1_subject1.npz \
  --xml assets/g1.xml \
  --steps 100
```

去掉 `--steps` 校验完整动作：

```bash
python verify.py \
  --policy assets/policy.onnx \
  --motion assets/dance1_subject1.npz \
  --xml assets/g1.xml
```

脚本显示进度条，检查观测拼接、策略输出、SDK 关节映射和 PD 目标，并报告耗时。
默认不启动 DDS，不连接机器人，不发送电机命令。
`assets/g1.xml` 应与训练时使用的模型一致。

构建 bridge 后，可额外测试真实 SDK2 DDS 回环：

```bash
python verify.py \
  --policy assets/policy.onnx \
  --motion assets/dance1_subject1.npz \
  --xml assets/g1.xml \
  --steps 100 --cpp --domain 81
```

回环固定使用 `lo` 和非零 DDS domain，不连接真机。
**verify 通过表示软件接口和计算一致，不代表物理仿真或实机稳定性已验证。**

## 4. deploy_g1.py：真机部署

部署前，让机器人按对应固件的官方流程进入允许 SDK 低层控制的调试／开发模式，
退出高层运动控制，并确保没有其他程序同时发送 `rt/lowcmd`。
本程序不会自动切换机器人控制模式。准备好动作所需场地和防跌保护，确认首帧姿态可达。
Start 的起立过渡要求机器人已处于直立、受支撑的姿态，不是倒地起身功能。

确认机器人网口（以下以 `eth0` 为例）：

```bash
ip -br addr show eth0
```

启动当前 proprio 策略：

```bash
python deploy_g1.py --net eth0 \
  --policy assets/policy.onnx \
  --motion assets/dance1_subject3.npz
```

常用参数：

| 参数 | 用途 |
| --- | --- |
| `--net eth0` | 机器人连接的实际网口，按本机修改 |
| `--policy assets/policy.onnx` | 部署的 ONNX 模型 |
| `--motion assets/dance1_subject1.npz` | 单段 50 Hz mjlab 参考动作 |
| `--domain 0` | 真机 DDS domain，默认 0 |
| `--stand-seconds 3` | Start 后站姿和增益渐变时间，默认 3 秒，至少 2 秒 |
| `--move-seconds 3` | A 后全身关节插值到动作首帧的时长，默认 3 秒，至少 2 秒 |
| `--start-pose-tolerance 0.15` | B 启动检查允许的最大单关节误差，单位 rad，必须大于 0 |
| `--cooldown-seconds 1` | 动作结束或按 A 后收回手臂的时间，默认 1 秒，至少 0.1 秒 |
| `--handoff-seconds 0.5` | 收尾增益交接及接入主动平衡 LocoMode 的时长，默认 0.5 秒，至少 0.1 秒；不用于 B 的动作接管 |
| `--standing-policy assets/standing.onnx` | reference 中 29 DoF 平衡站立策略的 ONNX 版本 |
| `--cooldown-policy assets/cooldown.onnx` | reference 中 15 DoF 下肢／腰部收尾策略的 ONNX 版本 |
| `--trace logs/run.npz` | 退出时保存最近 30 秒的状态、传感器及目标指令，默认自动生成日志路径 |

当前目录还提供 `assets/dance1_subject3.npz`、`assets/walk1_subject1.npz`。
更换动作时，将 verify 和 deploy 的 `--motion` 同时替换，并先重新校验。

遥控器操作：

| 阶段／按键 | 行为 |
| --- | --- |
| 启动 | 等待有效 LowState，随后保持零力矩，等待 Start |
| Start | 进入 FixedPose：平滑移动到默认站姿并保持位控，等待 A；不自动进入主动平衡 |
| A（FixedPose 完成后） | 进入 LocoMode 的首帧位控准备子状态，全身关节平滑移动到首帧并保持；此时不进行策略推理 |
| B（首帧保持时） | 检查实测首帧误差与运动状态；失败打印原因并继续保持；通过后从第 0 帧跟踪完整动作 |
| A（准备、保持或动作执行中） | 正常停止，经过 SkillCooldown 恢复，再返回主动平衡 LocoMode |
| 动作结束 | 自动经过 SkillCooldown 返回主动平衡 LocoMode，程序继续运行；再次执行须按 A 准备首帧，再按 B 检查启动 |
| A（主动平衡 LocoMode 中） | 重新准备并保持首帧，等待 B 检查；直接按 B 只提示需先按 A，保持主动平衡 |
| select | 紧急停止，C++ 回调立即锁存阻尼，随后退出；需重启部署恢复 |
| 第一次 Ctrl-C | 准备／首帧保持／动作中请求正常收尾，其余阶段保持当前流程；程序继续运行 |
| 第二次 Ctrl-C | 阻尼并退出，退出前先用吊架承重 |

**操作顺序：Start → 等待 FixedPose 完成 → A → 等待首帧位控插值完成 → B 检查并启动。**
Start/A/B 采用上升沿，提前按住 A/B 不会在状态就绪后自动触发，需要松开重按。
A 与 B 同时按下时，优先处理 A；select 优先于所有正常按键及策略推理。
B 检查未通过后需要松开重按，不会因误差后来减小而自动启动动作。

```mermaid
stateDiagram-v2
  待机 --> FixedPose: Start
  FixedPose --> 首帧位控准备: 位控插值完成后按 A
  首帧位控准备 --> 首帧位控保持: 全身插值完成
  首帧位控保持 --> 首帧位控保持: B / 检查不通过并记录日志
  首帧位控保持 --> Tracking: B / 实测检查通过
  首帧位控准备 --> SkillCooldown: A
  首帧位控保持 --> SkillCooldown: A
  Tracking --> SkillCooldown: 播放完成 / A
  SkillCooldown --> LocoMode: 恢复完成 / 平滑接入
  LocoMode --> 首帧位控准备: A
  待机 --> 阻尼急停: select
  FixedPose --> 阻尼急停: select
  首帧位控准备 --> 阻尼急停: select
  首帧位控保持 --> 阻尼急停: select
  LocoMode --> 阻尼急停: select
  Tracking --> 阻尼急停: select
  SkillCooldown --> 阻尼急停: select
```

FixedPose 只进行关节位控，不运行主动平衡，不能据此判断可以取下吊架。
**LocoMode 首帧准备／保持子状态也是全身 PD 位控，不运行 standing.onnx 或 policy.onnx。
它使用 LocoMode 的 PD 增益和动作首帧关节目标，不具备原 LocoMode 策略的主动平衡能力。**
A 后从上一条关节目标平滑插值到首帧，覆盖腿、腰和手臂全部 29 个关节；
使用经过映射的 `--motion` 首帧关节角，不修改平衡模型的默认姿态，也不冻结策略动作相位。
B 默认要求最大单关节位置误差不超过 0.15 rad（约 8.6°），可用 `--start-pose-tolerance` 修改。
此外要求最大关节速度不超过 0.5 rad/s、骨盆角速度模长不超过 0.5 rad/s，
实测重力方向与参考首帧的差不超过 0.35（不比较绝对航向）。
失败时打印最大误差关节、超限值与阈值等原因，继续保持同一首帧目标和 PD 增益。
每次重新按 B 均有日志，不会自动重试；插值期间按 B 不启动策略，也不打断插值。
这些检查不测量足底支撑、重心、骨盆高度或线速度，不能证明首帧可以静态站稳。
通过检查后，B 不再增加首帧插值或等待，直接交给动作策略。
接管当周期重置动作帧号、历史、上一动作和航向初始化状态，然后使用该周期的真实传感器
构造第 0 帧观测并输出动作模型自己的目标和 PD 增益，不插值或混合 LocoMode 输出。
历史按现有 MotionPolicy 约定由当前实测观测填充，上一动作置零；不是使用首帧参考姿态代替实测值。
**首帧关节误差通过仍可能因支撑条件、参考初速度、模型初始状态或 PD 增益差异产生跳变。
本流程不保证真机稳定保持或切入，首帧准备和保持期间必须保留吊架保护。**
SkillCooldown 运行 15 DoF 下肢／腰部策略，同时平滑收回手臂，随后交接到 29 DoF LocoMode。
恢复后的 LocoMode 使用 29 DoF 全身策略主动平衡，固定为零速度指令，不开放摇杆行走。
SkillCooldown 和恢复后的 LocoMode 均持续更新 LSTM 状态，不自动重新展开到动作首帧。
平衡与过渡指令按参考中的电机力矩上限约束 PD 力矩。

Start/A/B 只控制部署流程，不负责切换机器人调试模式。
状态或 Python 指令超过 100 ms 未更新、控制模式变化、姿态异常或严重控制超时等情况
仍会触发锁存阻尼；这类故障与 select 急停不会强行运行站立恢复策略。
站立／恢复阶段倾斜超过 60° 也停止控制。故障停止后先解决原因，再重启部署程序。
程序退出或进程失联后无法继续运行平衡策略，因此“回站立”会保持程序运行。

**更新此版本后须执行 `bash setup_cpp.sh`：C++ 按键语义和 IPC 版本已更新。**
当前验证包含模型数值对比、状态机测试和 DDS 回环；尚未验证真机动态稳定性，
首次起立、动作切换和收尾须保留吊架防跌保护。
默认在退出时将最近 30 秒的 `state_before/state_after`、`reason`（含检查失败原因）、`motion_frame`、`q/dq`、
`quat/gyro`、按键、状态时效及最后一条 Python `target_q/kp/kd` 保存到 `logs/*.npz`。
日志在内存中滚动记录，进入阻尼后才写盘；可用 `np.load(path, allow_pickle=False)` 读取。

## 5. 平衡模型来源与重新导出

两个 ONNX 模型由 `Supermimic_deploy_self/reference/loco_mode` 和
`skill_cooldown` 中的 TorchScript 模型及其 YAML 配置转换而来。关节顺序、观测缩放、
PD 增益及相位参数存储在 ONNX 元数据中；LSTM hidden/cell 是显式输入输出。
模型包含来源 SHA-256，可在具备 PyTorch、ONNX、ONNX Runtime 和 PyYAML 的环境重新导出：

```bash
python export_balance.py --reference Supermimic_deploy_self/reference --output assets
```

脚本只做本地转换，不连接 DDS；分别检查连续 20 步的动作和 LSTM 状态是否与原模型一致。
部署只依赖生成的 ONNX 文件，不依赖本地忽略的 reference 目录。
