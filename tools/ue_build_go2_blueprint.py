"""Unreal Editor script: populate BP_Go2_Render with body and mesh components."""

import json

import unreal


ASSET_PATH = "/Game/Go2/BP_Go2_Render"
BLUEPRINT = unreal.load_asset(ASSET_PATH)
if not isinstance(BLUEPRINT, unreal.Blueprint):
    raise RuntimeError(f"Missing Blueprint: {ASSET_PATH}")

SUBSYSTEM = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
LIBRARY = unreal.SubobjectDataBlueprintFunctionLibrary
handles = SUBSYSTEM.k2_gather_subobject_data_for_blueprint(BLUEPRINT)
if len(handles) != 2:
    raise RuntimeError(
        f"Expected an empty Blueprint with two base subobjects, found {len(handles)}"
    )
actor_handle, root_handle = handles
SUBSYSTEM.rename_subobject(root_handle, unreal.Text("Go2Root"))


def add_component(parent_handle, component_class, name):
    params = unreal.AddNewSubobjectParams()
    params.set_editor_property("parent_handle", parent_handle)
    params.set_editor_property("new_class", component_class)
    params.set_editor_property("blueprint_context", BLUEPRINT)
    handle, fail_reason = SUBSYSTEM.add_new_subobject(params)
    if str(fail_reason):
        raise RuntimeError(f"Failed to add {name}: {fail_reason}")
    if not SUBSYSTEM.rename_subobject(handle, unreal.Text(name)):
        raise RuntimeError(f"Failed to rename component to {name}")
    data = LIBRARY.get_data(handle)
    component = LIBRARY.get_object(data)
    if component is None:
        raise RuntimeError(f"Could not resolve component template: {name}")
    return handle, component


HOME_POSES = {
    "base": ((0.0, 0.0, 27.0), (0.0, 0.0, 0.0, 1.0)),
    "FL_hip": ((19.34, -4.65, 27.0), (0.0, 0.0, 0.0, 1.0)),
    "FL_thigh": ((19.34, -14.2, 27.0), (0.0, 0.434965534, 0.0, 0.900447102)),
    "FL_calf": ((2.655136825, -14.2, 13.759707676), (0.0, -0.434965534, 0.0, 0.900447102)),
    "FR_hip": ((19.34, 4.65, 27.0), (0.0, 0.0, 0.0, 1.0)),
    "FR_thigh": ((19.34, 14.2, 27.0), (0.0, 0.434965534, 0.0, 0.900447102)),
    "FR_calf": ((2.655136825, 14.2, 13.759707676), (0.0, -0.434965534, 0.0, 0.900447102)),
    "RL_hip": ((-19.34, -4.65, 27.0), (0.0, 0.0, 0.0, 1.0)),
    "RL_thigh": ((-19.34, -14.2, 27.0), (0.0, 0.434965534, 0.0, 0.900447102)),
    "RL_calf": ((-36.024863175, -14.2, 13.759707676), (0.0, -0.434965534, 0.0, 0.900447102)),
    "RR_hip": ((-19.34, 4.65, 27.0), (0.0, 0.0, 0.0, 1.0)),
    "RR_thigh": ((-19.34, 14.2, 27.0), (0.0, 0.434965534, 0.0, 0.900447102)),
    "RR_calf": ((-36.024863175, 14.2, 13.759707676), (0.0, -0.434965534, 0.0, 0.900447102)),
}

body_handles = {}
for body_name, (position, quaternion) in HOME_POSES.items():
    body_handle, component = add_component(root_handle, unreal.SceneComponent, body_name)
    component.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    component.set_editor_property("component_tags", [unreal.Name("Go2Body"), unreal.Name(body_name)])
    component.set_editor_property("relative_location", unreal.Vector(*position))
    component.set_editor_property(
        "relative_rotation", unreal.Quat(*quaternion).rotator()
    )
    body_handles[body_name] = body_handle


def add_mesh(body_name, mesh_name, suffix, location=(0.0, 0.0, 0.0), quaternion=(0.0, 0.0, 0.0, 1.0)):
    component_name = f"{body_name}_{suffix}"
    _, component = add_component(
        body_handles[body_name], unreal.StaticMeshComponent, component_name
    )
    mesh = unreal.load_asset(f"/Game/Go2/Meshes/{mesh_name}.{mesh_name}")
    if not isinstance(mesh, unreal.StaticMesh):
        raise RuntimeError(f"Missing Go2 mesh: {mesh_name}")
    component.set_static_mesh(mesh)
    component.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    component.set_editor_property("component_tags", [unreal.Name("Go2Visual")])
    component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    component.set_editor_property("relative_location", unreal.Vector(*location))
    component.set_editor_property(
        "relative_rotation", unreal.Quat(*quaternion).rotator()
    )


for index in range(5):
    add_mesh("base", f"base_{index}", f"base_{index}_visual")

HIP_ROTATIONS = {
    "FL_hip": (0.0, 0.0, 0.0, 1.0),
    "FR_hip": (-1.0, 0.0, 0.0, 0.0000463268),
    "RL_hip": (0.0, 1.0, 0.0, 0.0000463268),
    "RR_hip": (-0.0000463268, 0.0000463268, 1.0, 0.00000000214617),
}
for body_name, quaternion in HIP_ROTATIONS.items():
    add_mesh(body_name, "hip_0", "hip_0_visual", quaternion=quaternion)
    add_mesh(body_name, "hip_1", "hip_1_visual", quaternion=quaternion)

for leg in ("FL", "RL"):
    add_mesh(f"{leg}_thigh", "thigh_0", "thigh_0_visual")
    add_mesh(f"{leg}_thigh", "thigh_1", "thigh_1_visual")
    add_mesh(f"{leg}_calf", "calf_0", "calf_0_visual")
    add_mesh(f"{leg}_calf", "calf_1", "calf_1_visual")
    add_mesh(f"{leg}_calf", "foot", "foot_visual", location=(0.0, 0.0, -21.3))

for leg in ("FR", "RR"):
    add_mesh(f"{leg}_thigh", "thigh_mirror_0", "thigh_0_visual")
    add_mesh(f"{leg}_thigh", "thigh_mirror_1", "thigh_1_visual")
    add_mesh(f"{leg}_calf", "calf_mirror_0", "calf_0_visual")
    add_mesh(f"{leg}_calf", "calf_mirror_1", "calf_1_visual")
    add_mesh(f"{leg}_calf", "foot", "foot_visual", location=(0.0, 0.0, -21.3))

unreal.BlueprintEditorLibrary.compile_blueprint(BLUEPRINT)
unreal.EditorAssetLibrary.save_loaded_asset(BLUEPRINT, only_if_is_dirty=False)
final_handles = SUBSYSTEM.k2_gather_subobject_data_for_blueprint(BLUEPRINT)
print(
    "GO2_BP_BUILD="
    + json.dumps(
        {
            "asset": ASSET_PATH,
            "body_components": len(body_handles),
            "total_subobjects": len(final_handles),
        }
    )
)
unreal.EditorAssetLibrary.sync_browser_to_objects([ASSET_PATH])
