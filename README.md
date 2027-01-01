[![Blender](https://img.shields.io/badge/Blender->=_4.5-orange?logo=blender&logoColor=white)](https://www.blender.org/download)
[![Discord](https://img.shields.io/discord/554001378532655104?label=Chat&logo=discord&logoColor=white)](https://discord.gg/SF82W6aZ67)

# SourceIO Kinora Support

A Blender add-on that exports models to Kinora, and imports them back. It adds Kinora nodes to the **SourceIO Model Definition** node tree of [SourceIO](https://github.com/REDxEYE/SourceIO), so one graph can export the same model to Source 1 and to Kinora.

Node reference -> [WIKI](https://github.com/REDxEYE/SourceIO_kinora_support/wiki/Nodes)

# Requirements

* Blender 4.5 or newer, on 64-bit Linux or Windows
* The latest [SourceIO](https://github.com/REDxEYE/SourceIO) from its `master` branch, installed and enabled
* Kinora. Clamped textures need a recent build; older ones repeat every texture

# Installation

1. Install and enable SourceIO.
2. Download this repository with **Code > Download ZIP**.
3. In Blender, open **Edit > Preferences > Add-ons**, choose **Install from Disk** in the menu at the top right, and pick the ZIP.
4. Enable **SourceIO Kinora Support**.

It also works as a legacy add-on: put the folder `SourceIO_kinora_support` into `scripts/addons`. Use only one of the two ways at a time.

# Usage

1. Open a node editor, choose **SourceIO Model Definition**, and create a node tree.
2. Add **Geometry** and **Model entry**, and pick your mesh.
3. Add **Kinora > Kinora model output** and connect the model entry to **Models**.
4. Add a **Kinora Baked Material** for each Blender material of the mesh, and connect them to **Materials**. It copies the Principled BSDF and bakes what its nodes drive. To link textures yourself, use **Kinora PBR Material**.
5. Type a name such as `props/lamp` into **Model**, and press **Export Kinora Model**.
6. In Kinora, use **Rescan Library**.

The add-on finds your Kinora library by itself. Exporting again writes only what changed, and **Export Materials Only** updates the look without touching the mesh.

For pose correctives, connect **Kinora Drivers** to **Drivers** on the model output. It reads supported Blender bone drivers from every mesh in that model. **Generate Kinora Drivers** on the **Flex rule group** or **Kinora Drivers** node builds editable expressions inside the **Kinora Drivers** group. Choose **Edit Driver Group** to reach its **Driver Expression** and **Bone Fetch** nodes. The inner tree has a fake user, so it stays in the `.blend` even if you remove the outer node. Uncheck **Export driver** or mute an expression to leave the shape as an ordinary flex, even if **Read Blender drivers** is on.

A driver that reads a bone the export skeleton doesn't have is skipped, and the shape stays an ordinary flex. Fix that with a **Bone remap** table on the **Kinora Drivers** node: lines of `Blender bone = export skeleton bone`. **Generate Bone Remap** lists the missing bones and suggests the export bone whose rest frame matches exactly (or lists the candidates when several match). A Bone Fetch node can also name an **Export bone** directly. A remapped bone must have the same rest frame as the original, and for local channels its parent must too. Bones whose parent only changed to a bone with an identical rest frame are accepted with one warning, since the value then matches only if the new parent moves like the old one.

Corrective rules can combine local bone translation, local Euler angles, and model-space Euler angles using arithmetic, `clamp`, `min`, `max`, `sin`, `cos`, `tan`, `abs`, `sqrt`, `floor`, and `ceil`. They need a Kinora build with pose-driven flex support. Shape-to-shape drivers stay out of bone conversion. Exporting a corrective retains the bones it reads but does not recreate the Blender rig that moves them.

# Import

**File > Import > Kinora Model (.kmodel2)** brings a model back with its armature, shape keys, materials and the node tree that it was exported with. Modifiers come back applied, and baked materials as finished textures. See [the wiki](https://github.com/REDxEYE/SourceIO_kinora_support/wiki/Import).

# What is exported

| Feature | Export |
| ------ | ------ |
| Meshes, normals, UVs, skin weights | :heavy_check_mark: |
| Skeleton (one armature per model) | :heavy_check_mark: |
| Bodygroups and skin families | :heavy_check_mark: |
| Attachments | :heavy_check_mark: |
| Vertex groups, picked with a Kinora Vertex Groups node | :heavy_check_mark: |
| Shape keys, flex controllers and flex rules | :heavy_check_mark: |
| PBR materials with textures | :heavy_check_mark: |
| Blender materials (Principled BSDF), baked | :heavy_check_mark: With subsurface, coat, sheen, glass and thin film |
| Helper, axis and aim bones | :heavy_check_mark: |
| SFM rig, as an editable Kinora rig | :heavy_check_mark: With digitigrade legs. No finger curl sliders, and foot roll only on digitigrade legs |
| Eyeballs that turn to look | :heavy_check_mark: Eyelids do not follow the look |
| SourceIO Jiggle bone and Jiggle chain | :heavy_check_mark: Uses Kinora's Source-style spring simulation |
| Vertex animation | :x: |

A linked feature that is not supported stops the export with a message.

# License

[MIT](LICENSE), as SourceIO. The compiled Kinora writer in `writer/` is not covered by it: see [its notice](writer/NOTICE.md).
