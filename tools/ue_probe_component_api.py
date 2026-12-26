"""Unreal Editor script: report component/Blueprint automation APIs."""

import json

import unreal


symbols = [
    "SubobjectDataSubsystem",
    "SubobjectDataBlueprintFunctionLibrary",
    "AddNewSubobjectParams",
    "BlueprintFactory",
    "register_slate_pre_tick_callback",
    "unregister_slate_pre_tick_callback",
]
result = {name: hasattr(unreal, name) for name in symbols}
if hasattr(unreal, "SubobjectDataSubsystem"):
    result["subobject_methods"] = [
        name for name in dir(unreal.SubobjectDataSubsystem) if "subobject" in name.lower()
    ]
result["actor_component_methods"] = [
    name for name in dir(unreal.Actor) if "component" in name.lower()
]
result["subobject_library_methods"] = [
    name for name in dir(unreal.SubobjectDataBlueprintFunctionLibrary)
    if any(token in name.lower() for token in ("data", "object", "name"))
]
print("GO2_API_PROBE=" + json.dumps(result))
