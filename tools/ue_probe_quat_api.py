"""Unreal Editor script: report quaternion conversion API."""

import json

import unreal


print(
    "GO2_QUAT_API="
    + json.dumps(
        {
            "quat_methods": [name for name in dir(unreal.Quat) if "rot" in name.lower()],
            "scene_transform_methods": [
                name for name in dir(unreal.SceneComponent) if "relative" in name.lower()
            ],
        }
    )
)
