"""Unreal Editor script: print relevant SubobjectData Python signatures."""

import unreal


for obj in (
    unreal.SubobjectDataSubsystem.k2_gather_subobject_data_for_blueprint,
    unreal.SubobjectDataSubsystem.add_new_subobject,
    unreal.SubobjectDataSubsystem.attach_subobject,
    unreal.SubobjectDataSubsystem.rename_subobject,
    unreal.SubobjectDataBlueprintFunctionLibrary.get_object,
    unreal.AddNewSubobjectParams,
):
    print("GO2_DOC=" + str(getattr(obj, "__doc__", None)))
