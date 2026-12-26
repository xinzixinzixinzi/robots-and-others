# 第三方声明

除下列第三方材料外，本仓库中由项目作者编写的源码和文档采用根目录的
[MIT License](LICENSE)。第三方材料不适用 MIT 许可，其版权归原权利人所有。

## Unitree Go2 Description (MJCF)

- 位置：`models/unitree_go2/`
- 版权：Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
- 许可：BSD-3-Clause，完整条款见 `models/unitree_go2/LICENSE`
- 来源：Google DeepMind MuJoCo Menagerie 的 `unitree_go2` 模型包
  （<https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2>），
  其说明文件指出模型源自 Unitree 公开的 `unitree_ros` 描述并转换为 MJCF/OBJ。

`go2_demo.py` 只是调用该模型包，不改变其许可。

## 仅作为说明提到的项目

README 和源码注释中提到的 MuJoCo、Gymnasium、Stable-Baselines3、PyTorch、
Unreal Engine 等均为各自所有者的项目。本仓库没有打包它们的源代码或二进制，
使用时需按各自的许可单独安装。
