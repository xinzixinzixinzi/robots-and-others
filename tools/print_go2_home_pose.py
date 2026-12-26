"""Print Go2 home body poses as Unreal C++ initializers."""

import mujoco


model = mujoco.MjModel.from_xml_path(r"D:\mujoco\models\unitree_go2\scene.xml")
data = mujoco.MjData(model)
key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
mujoco.mj_resetDataKeyframe(model, data, key_id)
mujoco.mj_forward(model, data)

print("static const FGo2Pose HomePoses[] = {")
for body_id in range(1, model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    x, y, z = data.xpos[body_id]
    w, qx, qy, qz = data.xquat[body_id]
    print(
        f'    {{ TEXT("{name}"), '
        f"FVector({100 * x:.9f}, {-100 * y:.9f}, {100 * z:.9f}), "
        f"FQuat({-qx:.9f}, {qy:.9f}, {-qz:.9f}, {w:.9f}) }},"
    )
print("};")
