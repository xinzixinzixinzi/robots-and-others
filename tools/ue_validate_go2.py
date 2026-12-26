"""Unreal Editor script: validate Go2 import and reveal it in Content Browser."""

import json

import unreal


asset_path = "/Game/Go2/Meshes/base_4.base_4"
mesh = unreal.load_asset(asset_path)
if not isinstance(mesh, unreal.StaticMesh):
    raise RuntimeError(f"Failed to load StaticMesh: {asset_path}")

bounds = mesh.get_bounding_box()
size = bounds.max - bounds.min
result = {
    "asset": asset_path,
    "size_cm": [round(size.x, 3), round(size.y, 3), round(size.z, 3)],
}
print("GO2_VALIDATE_RESULT=" + json.dumps(result))
unreal.EditorAssetLibrary.sync_browser_to_objects([asset_path])
