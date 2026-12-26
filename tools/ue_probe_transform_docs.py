"""Unreal Editor script: print component transform method signatures."""

import unreal


for method in (
    unreal.SceneComponent.set_relative_location,
    unreal.SceneComponent.set_relative_rotation,
    unreal.SceneComponent.set_relative_location_and_rotation,
):
    print("GO2_TRANSFORM_DOC=" + str(method.__doc__))
