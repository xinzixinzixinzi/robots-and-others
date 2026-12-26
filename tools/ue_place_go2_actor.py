"""Unreal Editor script: place BP_Go2_Render in front of the active viewport."""

import json

import unreal


actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
existing = [
    actor
    for actor in actors.get_all_level_actors()
    if unreal.Name("Go2Bridge") in actor.get_editor_property("tags")
]

if existing:
    actor = existing[0]
    created = False
else:
    blueprint_class = unreal.EditorAssetLibrary.load_blueprint_class(
        "/Game/Go2/BP_Go2_Render"
    )
    if blueprint_class is None:
        raise RuntimeError("Could not load BP_Go2_Render generated class")
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    camera_location, camera_rotation = editor.get_level_viewport_camera_info()
    forward = unreal.MathLibrary.get_forward_vector(camera_rotation)
    spawn_location = camera_location + forward * 250.0
    actor = actors.spawn_actor_from_class(
        blueprint_class, spawn_location, unreal.Rotator()
    )
    actor.set_actor_label("Go2_MuJoCo")
    actor.set_editor_property("tags", [unreal.Name("Go2Bridge")])
    created = True

actors.set_selected_level_actors([actor])
print(
    "GO2_ACTOR_PLACED="
    + json.dumps(
        {
            "created": created,
            "label": actor.get_actor_label(),
            "location": [
                actor.get_actor_location().x,
                actor.get_actor_location().y,
                actor.get_actor_location().z,
            ],
        }
    )
)
