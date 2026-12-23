# For an install as an old-style add-on; as an extension, Blender reads blender_manifest.toml. Keep both the same.
bl_info = {
    "name": "SourceIO Kinora Support",
    "author": "SourceIO Kinora Support contributors",
    "version": (0, 1, 0),
    "blender": (4, 5, 0),
    "description": "Author Kinora assets in SourceIO model definition trees. Needs the SourceIO add-on",
    "location": "Node Editor > Model Definition > Add > Kinora",
    "category": "Import-Export",
}


def register():
    from .nodes import register

    register()


def unregister():
    from .nodes import unregister

    unregister()
