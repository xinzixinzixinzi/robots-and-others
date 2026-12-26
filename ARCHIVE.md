# 归档范围与本地保留内容

本仓库是从本地 `D:\mujoco` 工作区整理出的**公开源码快照**，不是整个目录的
逐字节备份。原目录约 16.8 GB、86,000 个文件，其中大部分是虚拟环境、第三方
工程副本、厂商机器人资产、设计工程文件、训练权重和日志，不适合也不应直接
推送到 GitHub。

## 已纳入

| 路径 | 说明 |
| --- | --- |
| `demo.py`、`go2_demo.py`、`run_*.bat`、`setup.ps1` | 可直接运行的机械臂与 Go2 演示入口 |
| `models/robot_arm.xml`、`models/scene.xml` | 自建六轴机械臂 MJCF 与场景 |
| `models/unitree_go2/` | Menagerie 官方 Go2 模型，BSD-3-Clause，原样保留 |
| `tools/*.py` | MuJoCo / Unreal Engine 实验辅助脚本 |
| `models/robot_project_tools/*.py` | 将 Robot Lab 资产整理为独立 MuJoCo/UE 项目的工具源码 |
| `models/unified_training/` | 统一训练中心的源码、说明、测试和依赖清单 |
| `models/robot_projects_index.json` | 统一训练中心读取的机器人登记索引 |

## 仅保留在本地、未纳入 Git

以下内容仍原样保存在本地工作区；仓库的 `.gitignore` 采用白名单，默认不会
跟踪它们。

- **环境与缓存**：`.venv/`、`models/.venv-mujoco/`、其他嵌套虚拟环境、
  `__pycache__/`、各类日志和临时文件。
- **大型压缩包与日志**：`A820.zip`（约 6.5 GB，单文件超过 GitHub 的 100 MB
  硬限制）、`robot_lab-main.zip`、`MJMODEL.TXT`、`models/MUJOCO_LOG.TXT` 等。
- **第三方工程副本**：`robot_lab-main/`、`models/robot_lab-main/`、
  `models/27/orix-main/` 内的上游项目快照与虚拟环境；相关权利归各上游作者。
- **厂商/第三方机器人资产**：`models/17`–`22` 的 MuJoCo 与 UE 导出物、
  `models/UE_IMPORT/`、`models/25/UE_Project/` 中的 MuJoCo–UE 桥接插件与缓存。
  其中编号项目的 `SOURCE_AND_LICENSE.md` 明确注明未找到模型级独立许可，
  因此在确认再分发权之前不公开。
- **设计工程与生成资产**：`models/23`–`27` 中的 Thunder 训练包、权重、
  3ds Max / KeyShot / Blender / SolidWorks 工程、场地规划文件、Orix 对战工程等；`models/24/` 的模型；`blender_scenes/`；`generated/`；
  `mojoco_to_UE/`；`tmp/` 中的论文参考图片。
- **训练与验证产物**：`models/unified_training/` 下的 `runs/`、`shared_runs/`、
  `smoke_runs/`、`verification/`、`logs/`、`generated/`、`shared_scene/` 等
  运行结果和由第三方模型派生的场景；仓库只保留生成它们的源码与说明。

## 使用提示

- 根目录两个演示（六轴机械臂、Unitree Go2）在本仓库内是自包含的。
- `models/unified_training/` 是历史源码归档：它登记的多数机器人模型未公开，
  因此在干净克隆中不能直接启动完整训练；需按实际拥有的模型与依赖补齐。
- `tools/` 和 `models/robot_project_tools/` 保留了原始工作区假设和部分
  `D:\mujoco` 绝对路径，作为可复用的参考实现公开，并非开箱即用的独立包。
- `run_go2_ue.bat` 的 Unreal 接收端不在此仓库中，公开版本的 Go2 演示不依赖它。
