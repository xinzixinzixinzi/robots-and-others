# MuJoCo 统一训练中心

默认入口已改为**所有机器人在同一个 MuJoCo 场景中展示和训练**。在 `D:\mujoco\models` 双击 **启动所有机器人同场景.bat** 或 **启动统一训练中心.bat**。完整操作见 [同场景说明](SHARED_SCENE.md)。

下面保留的是先前的独立训练模式说明。该模式需要手动运行 `dashboard.py`，不再是 BAT 的默认入口。

该工程把不同机器人的训练组织到同一个入口。每个型号使用独立环境和独立 PPO 策略；“训练全部可用”按队列依次训练。“环境副本数”表示同一机器人的并行采样副本，不是不同机器人的共享策略。

## 使用

1. 在列表中选择机器人，支持 Ctrl / Shift 多选。
2. 选择“站稳 / 平衡”或“向前移动”。机械臂自动使用末端到达目标点任务。
3. 设置每个模型的训练步数。默认 100,000 步仅是起点，不保证收敛。先用“全部短测”确认环境可用。
4. 点击“训练所选”或“训练全部可用”。进度条显示当前模型；训练日志保存在 `logs`，策略和训练曲线 CSV 保存在 `runs`。
5. 点击“停止并保存”可结束训练并保留检查点。关闭训练中心也会请求保存，然后等待训练进程退出。回放请关闭 MuJoCo 窗口；评估、环境检查会自行结束。
6. 在“已有训练”中选择运行，点击“续训”“评估”或“窗口回放”。续训增加指定步数，保持检查点原来的任务、回合长度、速度和归一化统计；修改任务时应新建训练。

普通 MuJoCo 物理仿真运行在 CPU。当前 PyTorch 安装也是 CPU 版；环境副本数大于 1 时通过 Windows 子进程并行采样。电脑有 RTX 4060，但此版本没有接入 MJX 或 GPU 批量物理仿真。默认一个副本，按 CPU 和内存情况增加到 2–4 个。

## 模型范围

- 1–22：Robot Lab 转换项目，保留原模型和控制器。1 号实际目录为 `1/MJCF`。
- 23：Thunder V4 平地模型。原 12 个力矩执行器通过关节 PD 接收位置残差；4 个轮子接收速度目标。默认姿态取自已有 Thunder 运行时代码，通用训练增益属于本工程参数，不表示已复现其原有策略。
- 24：Open Duck。当前目录只有 `.pt` / `.onnx` 权重，缺少匹配的 MJCF/URDF、网格与执行器定义。列表保留，批量训练跳过。
- 25：自制 SmallDog。URDF 已转换到 `generated/smalldog`，源文件未修改。但是原 URDF 的 effort 为 0，电机性能和膝连杆传动参数表也是空值，所以暂不加入有效训练。不能通过增加训练时长弥补零扭矩。转换报告记载临时质量、关节限位及碰撞设置；需要补齐动力学参数后接入。
- `arm`：根目录六轴机械臂场景，末端 site 为 `tool_center`。
- `go2_extra`：`unitree_go2` 中额外的 Go2 模型，与 19 号分别保存策略。

不重复登记 `robot_lab-main` 中用于生成编号项目的源模型，也不把地形文件、Blender 文件和同机器人的旧策略包视为新机器人。

## 训练任务与边界

移动机器人观测包含机体方向、机体系速度、相对高度、移动命令或站立偏移、关节位置与速度及上一动作。动作范围为 [-1, 1]，映射到关节位置残差或轮速，再按原模型控制范围限制。力矩模型使用 PD 并保留执行器限幅。

站立奖励关注高度、直立、低速度与低漂移；移动奖励关注机体系前向速度跟踪。跌倒、异常状态结束回合，时间上限独立标记为截断。机械臂从关节限位内的姿态计算末端目标，并学习减少目标距离。

训练会在内存中关闭名为 `standing_balance_assist` 的展示焊接约束，reset 后也保持关闭，不修改原 XML。因此人形模型初期跌倒是正常的，短测成功不等于学会站立或行走。

这是平地基础训练系统，不包含成熟步态、地形课程、域随机化、实机传感器延迟或电机标定。转换模型原有的简化碰撞设置继续保留；不能把仿真策略直接视为实机可用控制器。已有厂商/其他工程策略不会自动兼容本工程的观测与动作空间。

## 检查点与复现

每个检查点目录必须同时保留 `policy.zip`、`normalize.pkl` 和 `config.json`。自动检查点默认每 10,000 步保存，结束/停止时写入 `final`；`latest.json` 指向最新完整检查点。评估冻结观测统计并关闭奖励归一化。模型配置与关键物理参数不匹配时拒绝加载。

续训恢复策略、优化器及归一化状态，但会重置物理环境，并不是逐帧完全重现上次进程。PPO 按完整 rollout 更新，实际步数可能向上取整。队列中某模型失败会记录错误并继续后续模型，批次 JSON 汇总结果。

`smoke_runs` 存放每个可用模型 128 步的流程验证策略，不应当作成熟策略。`verification` 存放行为、保存加载和界面集成验证结果，`audit.json` 是全部模型环境检查结果。最初发现问题前的短测保存在 `verification/initial_runs`，不出现在主界面策略列表中。

## 命令行

以下命令在 `D:\mujoco\models` 的 PowerShell 中运行：

```powershell
# 全部环境检查
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\train.py' audit

# 单个 M20，2 个并行环境副本
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\train.py' train --robots 5 --steps 100000 --envs 2 --parallel

# 全部可用模型分别训练移动任务；机械臂自动使用 reach
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\train.py' train --robots all --task walk --steps 100000

# 将路径替换为实际运行目录
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\train.py' train --resume '实际运行目录' --steps 100000
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\train.py' eval '实际运行目录' --episodes 5
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\train.py' play '实际运行目录'

# 环境行为测试
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\test_system.py'
```

训练依赖已经装入公共 `.venv-mujoco`，可通过 `install_dependencies.bat` 重装锁定版本。它要求这个 Python 环境本身可执行；再次重装系统后，如虚拟环境指向已不存在的 Python，应先修复/重建同版本 Python 3.12 环境，单独加 PATH 不能修复这个引用。重新转换 25 号需额外保留既有的 trimesh / USD 转换工具依赖。

实现遵循 [Stable-Baselines3 自定义环境接口](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)及 [VecNormalize 保存与加载接口](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html#vecnormalize)。
