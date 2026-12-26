# 所有机器人在同一个场景

双击根目录 **启动所有机器人同场景.bat**，或原来的 **启动统一训练中心.bat**。两个入口现在都会打开新的同场景控制面板，并自动打开全体 MuJoCo 场景。

默认是全部模型，共 26 个模型同屏，25 个参与训练。选择“只看机器狗”，再点“打开 / 重置场景”，会切换到 15 个机器狗模型，其中 14 个可训练。25 号小狗的电机参数缺失，所以显示为标有 `DISPLAY ONLY` 的静态展品；它的关节已烘焙成站姿，不计入奖励和训练。24 号 Open Duck 没有物理模型，无法放入场景。

## 操作

- 初始全体画面暂停在站姿，方便查看所有机器人。滚轮缩放、左键旋转、右键平移。
- 点击“同场景开始训练”：全体机器人在同一窗口运动，面板显示总体训练步数和当前回合存活数量。
- “零动作仿真”会让所有机器人使用初始关节目标共同运行物理仿真。这不是已训练的步态；失去平衡的机器人可能倒下。
- “停止并保存”会保存策略和归一化统计；关闭训练窗口也会停止并保存。
- 选择已有同场景运行，可继续训练或进行全体策略回放。更换全体/仅狗分组需要分别训练，因为输入输出维度不同。
- “打开 / 重置场景”可以返回完整站姿预览。切换场景或任务时会先结束当前进程，训练会先保存。

## 这里确实是一个物理场景

系统把各模型通过 MuJoCo `MjSpec.attach` 合并，用名称前缀消除重复关节名。只有一个 `MjModel`、一个 `MjData`、一个地面和一个物理时间。全体场景有 413 个执行器，每次策略输出同时写入这些执行器，然后统一推进物理仿真；不是把多个独立仿真窗口拼在一起。

机器人间可以发生接触，初始按 2.3 米网格间距排列。为避免转换网格新增自碰撞，相同机器人的几何体不会相互碰撞；机器人与其他机器人、地面的碰撞开启。因此这仍是简化物理的基础训练场。训练没有根部焊接支撑，也不会把展示小狗算作训练成功。

现在采用中央 PPO 策略：输入场景中全部机器人的状态，输出全部动作，奖励是各机器人任务奖励的平均值。机器人跌倒后，在当前回合中失去奖励并停止接收策略动作；回合结束后全体重置。机械臂采用末端目标奖励。基础任务为站稳或移动速度跟踪，尚未加入群体协作任务、共享跨型号单体策略或成熟步态课程。大维度的中央策略比单机器人更难训练，短测只证明更新、保存和回放流程可用。

同场景训练保存在 `shared_runs`，与以前独立训练的 `runs` 分开，二者检查点不兼容。当前同场景物理与策略均在 CPU 运行。

## 文件

- `shared_scene/all/scene.xml`：26 个模型的完整场景。
- `shared_scene/dogs/scene.xml`：15 个机器狗模型的完整场景。
- `shared_scene/*/layout.json`：模型位置、执行器映射和展示/训练标记。
- `shared_world.py`：从源模型重新生成场景，保留源模型文件。
- `shared_environment.py`：共同场景环境。
- `shared_train.py`：预览、中央 PPO 训练和回放。
- `shared_dashboard.py`：新的默认控制面板。
- `test_shared_world.py`：同一个时钟、跨机器人碰撞、重置及场景数量检查。

场景 XML 使用相对于工作区的网格路径。原机器人模型修改后，需要重新生成共同场景，旧检查点会通过场景签名检查拒绝不匹配的模型。

```powershell
# 在 D:\mujoco\models 中执行
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\shared_world.py'
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\shared_train.py' preview --group all
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\shared_train.py' train --group dogs --steps 100000 --live
& '.\.venv-mujoco\Scripts\python.exe' '.\unified_training\shared_train.py' play '同场景运行目录' --live
```

合并使用 [MuJoCo 官方模型挂接接口](https://mujoco.readthedocs.io/en/latest/python.html#attachment)。
