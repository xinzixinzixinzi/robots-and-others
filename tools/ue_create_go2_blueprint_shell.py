"""Unreal Editor script: create the empty Go2 render Blueprint."""

import json

import unreal


ASSET_PATH = "/Game/Go2/BP_Go2_Render"
asset = unreal.EditorAssetLibrary.load_asset(ASSET_PATH)
if asset is None:
    factory = unreal.BlueprintFactory()
    factory.set_editor_property("parent_class", unreal.Actor)
    asset = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        "BP_Go2_Render", "/Game/Go2", unreal.Blueprint, factory
    )
if not isinstance(asset, unreal.Blueprint):
    raise RuntimeError(f"Could not create Blueprint: {ASSET_PATH}")

subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
library = unreal.SubobjectDataBlueprintFunctionLibrary
handles = subsystem.k2_gather_subobject_data_for_blueprint(asset)
names = [str(library.get_variable_name(library.get_data(handle))) for handle in handles]
unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
print("GO2_BP_SHELL=" + json.dumps({"path": ASSET_PATH, "subobjects": names}))
