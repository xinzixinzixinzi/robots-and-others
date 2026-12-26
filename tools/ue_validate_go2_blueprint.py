"""Unreal Editor script: temporarily spawn and inspect BP_Go2_Render."""

import json

import unreal


blueprint_class = unreal.EditorAssetLibrary.load_blueprint_class(
    "/Game/Go2/BP_Go2_Render"
)
if blueprint_class is None:
    raise RuntimeError("Could not load BP_Go2_Render generated class")

actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
actor = actors.spawn_actor_from_class(
    blueprint_class, unreal.Vector(0.0, 0.0, 0.0), unreal.Rotator()
)
try:
    components = actor.get_components_by_class(unreal.SceneComponent)
    body_components = [
        component
        for component in components
        if unreal.Name("Go2Body") in component.get_editor_property("component_tags")
    ]
    visual_components = [
        component
        for component in components
        if unreal.Name("Go2Visual") in component.get_editor_property("component_tags")
    ]
    print(
        "GO2_BP_VALIDATE="
        + json.dumps(
            {
                "scene_components": len(components),
                "body_components": len(body_components),
                "visual_components": len(visual_components),
                "body_names": sorted(component.get_name() for component in body_components),
            }
        )
    )
finally:
    actors.destroy_actor(actor)
