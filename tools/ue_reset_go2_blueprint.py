"""Unreal Editor script: replace only the generated Go2 render Blueprint shell."""

import unreal


asset_path = "/Game/Go2/BP_Go2_Render"
if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
    if not unreal.EditorAssetLibrary.delete_asset(asset_path):
        raise RuntimeError(f"Could not delete generated asset: {asset_path}")

factory = unreal.BlueprintFactory()
factory.set_editor_property("parent_class", unreal.Actor)
asset = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
    "BP_Go2_Render", "/Game/Go2", unreal.Blueprint, factory
)
if not isinstance(asset, unreal.Blueprint):
    raise RuntimeError(f"Could not recreate Blueprint: {asset_path}")
unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
print("GO2_BP_RESET=success")
