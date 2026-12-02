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

确认机器人网口（以下以 `eth0` 为例）：

```bash
ip -br addr show eth0
```

启动当前 proprio 策略：

```bash
python deploy_g1.py --net eth0 \
  --policy assets/policy.onnx \
  --motion assets/dance1_subject1.npz
```

常用参数：

| 参数 | 用途 |
| --- | --- |
| `--net eth0` | 机器人连接的实际网口，按本机修改 |
| `--policy assets/policy.onnx` | 部署的 ONNX 模型 |
| `--motion assets/dance1_subject1.npz` | 单段 50 Hz mjlab 参考动作 |
| `--domain 0` | 真机 DDS domain，默认 0 |
| `--move-seconds 2` | 过渡到首帧的时间，默认 2 秒，必须大于 0 |

当前目录还提供 `assets/dance1_subject3.npz`、`assets/walk1_subject1.npz`。
更换动作时，将 verify 和 deploy 的 `--motion` 同时替换，并先重新校验。

遥控器操作：

| 阶段／按键 | 行为 |
| --- | --- |
| 启动 | 等待有效 LowState，随后保持零力矩等待 start |
| start | 从当前关节位置过渡到参考首帧 |
| A | 从保持首帧切换为策略跟踪 |
| 动作结束 | 继续推理并跟踪末帧，不自动退出 |
| select / B | 停止跟踪，进入锁存阻尼 |
| Ctrl-C | 请求阻尼并退出程序 |

start/A 只控制部署流程，不负责切换机器人调试模式。
状态或 Python 指令超过 100 ms 未更新、控制模式变化、姿态异常或严重控制超时等情况
会触发停止。停止后先解决原因，再重启部署程序。
