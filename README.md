# MuJoCo 机器人仿真与训练实验归档

本仓库从一个长期未使用但仍具参考价值的本地 MuJoCo 工作区整理而来，公开保留
可运行的基础 Demo、自有的训练与工具源码，以及许可清晰的官方 Unitree Go2
模型。这是一份**精选源码快照**：大型第三方/专有模型、训练权重、设计工程、
虚拟环境和运行日志仍保留在本地，没有上传。范围说明见 [ARCHIVE.md](ARCHIVE.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `demo.py`、`models/robot_arm.xml`、`models/scene.xml` | 六轴工业机械臂位置控制演示 |
| `go2_demo.py`、`models/unitree_go2/` | Unitree Go2 四足机器人步态与键盘控制演示 |
| `tools/` | MuJoCo / Unreal Engine 实验辅助脚本（历史源码，部分需自备 UE 环境） |
| `models/unified_training/` | 基于 Gymnasium + Stable-Baselines3 的统一训练中心源码、说明与测试 |
| `models/robot_project_tools/` | 将 Robot Lab 资产批量整理为独立项目的工具源码 |
| `models/robot_projects_index.json` | 统一训练中心使用的模型登记索引 |

## 快速开始

需要 Windows 和 Python 3；依赖只有 MuJoCo（见 `requirements.txt`）：

```powershell
.\setup.ps1
```

`setup.ps1` 会创建 `.venv`、安装 `requirements.txt` 并运行一次无窗口自检。
也可以手动执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

官方 Python 包已经包含 MuJoCo 动态库，无需另外安装原生 SDK。

### 六轴机械臂

```powershell
.\run_demo.bat
```

可视化窗口默认持续运行，直到手动关闭。交互快捷键：

- `A`：自动/手动控制切换；手动模式可拖动右侧 `Control` 面板中的执行器滑块。
- `Space`：暂停/继续。
- `1`–`6`：选择机械臂轴；`Up` / `Down` 调节目标角度。
- `Left` / `Right`：调节自动运动速度。
- `[` / `]`：调节自动运动幅度。
- `R`：复位；`H`：重新显示帮助。

限定运行时长的无窗口验收：

```powershell
.\run_demo.bat --duration 2 --headless
```

### Unitree Go2 四足机器人

模型来自 Google DeepMind MuJoCo Menagerie 的官方 `unitree_go2` 包，包含完整
MJCF、OBJ 网格与原始 BSD-3-Clause 许可证。

```powershell
.\run_go2.bat
```

键盘控制：`W/S` 前进/后退，`A/D` 左转/右转，`Q/E` 斜向前进，`T` 原地踏步，
`X` 停止站立，`Space` 暂停，`R` 复位，`C` 切换跟随相机。使用 `-`/`=` 调节
步频，使用 `[`/`]` 调节步幅。

无窗口运动验收（`--command` 还支持 `stand`、`backward`、`left`、`right`、`trot`）：

```powershell
.\run_go2.bat --headless --command forward --duration 8
```

`run_go2_ue.bat` 是历史 Unreal Engine 联动入口；其 UTF-8 逐帧姿态流（UDP
`127.0.0.1:15150`）仍保留在 `go2_demo.py` 中，但 UE 接收工程不在本仓库。

## 训练与工具源码

- [`models/unified_training/README.md`](models/unified_training/README.md)：统一训练中心。
  它把多个机器人注册到同一入口，以独立 PPO 策略训练站稳/移动等基础任务。
  公开仓库只保留源码、说明、测试与依赖清单；其中引用的多数厂商模型和训练
  产物未公开，因此不能仅凭本仓库直接复现全部训练。
- `models/robot_project_tools/`：`build_robot_projects.py`、
  `verify_robot_projects.py` 等脚本记录了从 Robot Lab 资产生成独立 MJCF/UE
  项目的流程。它依赖上游 Robot Lab 与相应模型，后者因许可原因未纳入。
- `tools/`：用于 Go2 网格转换、MuJoCo/UE 实验、地形运行器构建的脚本。
  这些文件保留了原始绝对路径假设，作为参考实现公开。

## 许可

- 项目作者编写的源码与文档采用 [MIT License](LICENSE)。
- `models/unitree_go2/` 为第三方模型，按 Unitree Robotics 的 BSD-3-Clause
  许可发布，其原始 `LICENSE` 随目录保留，不在 MIT 许可范围内。
- 详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

本仓库是已停止维护的实验归档，按现状提供，不保证训练脚本或 UE 工具可直接
复现原环境。
