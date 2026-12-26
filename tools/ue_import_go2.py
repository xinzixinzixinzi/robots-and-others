"""Unreal Editor script: import converted Go2 OBJ meshes."""

import json
from pathlib import Path

import unreal


SOURCE_DIR = Path(r"D:\mujoco\generated\go2_ue_obj")
DESTINATION = "/Game/Go2/Meshes"


def import_meshes() -> list[str]:
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    tasks = []
    for source in sorted(SOURCE_DIR.glob("*.obj")):
        task = unreal.AssetImportTask()
        task.filename = str(source)
        task.destination_path = DESTINATION
        task.destination_name = source.stem
        task.automated = True
        task.replace_existing = False
        task.replace_existing_settings = False
        task.save = True
        tasks.append(task)

    if len(tasks) != 16:
        raise RuntimeError(f"Expected 16 converted OBJ files, found {len(tasks)}")

    asset_tools.import_asset_tasks(tasks)
    imported = [path for task in tasks for path in task.imported_object_paths]
    unreal.EditorAssetLibrary.save_directory(DESTINATION, only_if_is_dirty=False, recursive=True)
    return imported


imported_paths = import_meshes()
registry = unreal.AssetRegistryHelpers.get_asset_registry()
assets = registry.get_assets_by_path(DESTINATION, recursive=False)
static_meshes = sorted(
    str(asset.package_name)
    for asset in assets
    if str(asset.asset_class_path.asset_name) == "StaticMesh"
)
print(
    "GO2_IMPORT_RESULT="
    + json.dumps(
        {
            "new_objects": imported_paths,
            "static_mesh_count": len(static_meshes),
            "static_meshes": static_meshes,
        },
        ensure_ascii=False,
    )
)
