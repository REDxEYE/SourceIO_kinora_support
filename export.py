from filecmp import cmp
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np

from .correctives import DriverGroup
from .library import destination, ensure_root, models_folder
from .materials import KinoraMaterial, Materials
from .model import KinoraVertexGroups, encode_model, unit_scale
from .recipe import decode_recipe, encode_recipe
from .rig import check_kept_rig, encode_rig, preserve_legacy_operator_ids


def _open_writer(api):
    if not hasattr(api, 'used_bones'):
        raise ValueError('Update SourceIO: this version is too old for the Kinora add-on')
    try:
        from . import writer
    except ImportError as exc:
        raise ValueError(f'Cannot load the Kinora writer: {exc}') from exc
    return writer


def _fingerprint(writer, payload):
    """What a model is made from. Blender's tangents differ a little in each session, so they do not count:
    they come from the positions, normals and UVs."""
    digest = sha256()

    def add(value):
        if isinstance(value, dict):
            digest.update(b'{%d' % len(value))
            for key, item in value.items():
                if key != 'tangents':
                    add(key)
                    add(item)
        elif isinstance(value, (list, tuple)):
            digest.update(b'[%d' % len(value))
            for item in value:
                add(item)
        elif isinstance(value, np.ndarray):
            digest.update(f'{value.dtype}{value.shape}'.encode())
            digest.update(np.ascontiguousarray(value).ravel())
        else:
            digest.update(f'{value!r};'.encode())

    add(payload)
    return f'{writer.__version__}:{digest.hexdigest()}'


def _imported_textures(output):
    return json.loads(output.imported_textures) if output.imported_textures else {}


def _linked_materials(api, output, resolve):
    rows = list(api.many_inputs(output, 'Materials', resolve, KinoraMaterial))
    for node in resolve.upstream(output):
        if node.bl_idname == 'SourceIOKinoraSkinFamilyNode' and not node.mute:
            rows.extend(api.many_inputs(node, 'Materials', resolve, KinoraMaterial))
    return {id(row): row for row in rows}.values()


def _vertex_group_names(api, output, resolve):
    """The vertex groups that the nodes linked to the output pick, in order, each once."""
    if 'Vertex groups' not in output.inputs:
        return ()
    rows = api.many_inputs(output, 'Vertex groups', resolve, KinoraVertexGroups)
    return tuple(dict.fromkeys(name for row in rows for name in row.names))


def _paws(api, output, resolve):
    """The leg recipes that go through a Kinora Paw node."""
    return [api.one_input(node, 'Leg', resolve, object) for node in resolve.upstream(output)
            if node.bl_idname == 'SourceIOKinoraPawNode' and not node.mute]


def export_materials(api, output):
    """Replace the materials of a model that is already exported, and leave its model and rig files alone."""
    writer = _open_writer(api)
    models_folder.cache_clear()
    path = destination(output.model_path)
    if not path.is_file():
        raise ValueError(f'{path} does not exist; export the whole model first')
    resolve = api.GraphResolver()
    rows = _linked_materials(api, output, resolve)
    if not rows:
        raise ValueError('Link a Kinora material to the output first')
    with TemporaryDirectory(prefix='.kinora-export-', dir=path.parent) as folder:
        stage = Path(folder)
        materials = Materials(api, rows, path.parent, writer, stage, api.collect_model(output, resolve),
                              _imported_textures(output))
        skipped = materials.update_exported()
        if len(skipped) == len(rows):
            raise ValueError('The exported model does not use these materials yet; export the whole model once')
        _publish(path, stage, materials.artifacts)
    return path, tuple(sorted(skipped, key=str.casefold))


def export_model(api, output, scene, *, overwrite=False, replace_rig=False, warnings=None):
    """Exports the model; the problems that do not stop it are added to the list `warnings`.

    Without `replace_rig`, a rig file that is already there stays as it is."""
    from SourceIO.blender_bindings.source1.model_export.prop_qc import BoneRenameRecipe

    writer = _open_writer(api)
    models_folder.cache_clear()
    path = destination(output.model_path)
    identity = output.model_id
    if not identity or any(node != output and node.bl_idname == output.bl_idname and node.model_id == identity
                           for tree in bpy.data.node_groups if api.is_model_tree(tree) for node in tree.nodes):
        raise ValueError('Each Kinora model output must have its own model ID; recreate this duplicate output')
    if path.exists() and not overwrite:
        raise FileExistsError(f'{path} already exists; confirm replacement in Blender')
    if others := [file for file in path.parent.glob('*.kmodel2') if file.name != path.name]:
        raise ValueError(f'{path.parent} already contains {others[0].name}; use one model per Kinora folder')
    resolve = api.GraphResolver()
    source = api.collect_model(output, resolve)
    renames = api.optional_one(output, 'Bone names', resolve, BoneRenameRecipe)
    drivers = tuple(api.many_inputs(output, 'Drivers', resolve, DriverGroup)) if 'Drivers' in output.inputs else ()
    rig_path = path.with_suffix('.krig2')
    keep_rig = source.sfm_rig is not None and rig_path.exists() and not replace_rig
    linked_materials = _linked_materials(api, output, resolve)
    parent = path.parent
    # Keep staged files on the destination filesystem; the model makes the asset visible last.
    staging_parent = parent if parent.is_dir() else parent.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.kinora-export-', dir=staging_parent) as folder:
        stage = Path(folder)
        materials = Materials(api, linked_materials, parent, writer, stage, source, _imported_textures(output))
        layout = []
        scale = unit_scale(scene) * output.export_scale
        payload, skeleton = encode_model(api, source, identity, path.stem, scale, materials,
                                         _vertex_group_names(api, output, resolve), warnings, layout,
                                         export_scale=output.export_scale, bone_names=renames.names if renames else (),
                                         drivers=drivers)
        payload['recipe'] = encode_recipe(output, source, scale, layout, skeleton, materials.split_names())
        if rig_path.is_file() and (not replace_rig or source.sfm_rig is None):
            old_recipe = decode_recipe(writer.read_recipe(path)) if path.is_file() else None
            old_names = ((old_recipe or {}).get('rig') or {}).get('bone_names', {})
            if old_names != skeleton.bone_names:
                raise ValueError('Bone names changed; link the SFM rig and tick Replace existing rig')
        if keep_rig:
            existing = writer.inspect_rig(rig_path, allow_newer=True)
            bones = {bone['name'].casefold() for bone in payload['bones']}
            if existing.get('incomplete'):
                if existing['model_id'] != identity or writer.model_id(path) != identity:
                    raise ValueError('Cannot keep the newer rig without its matching exported model')
                old_bones = {bone['name'] for bone in writer.read_model(path)['bones']}
                if missing := sorted(name for name in old_bones if name.casefold() not in bones):
                    raise ValueError('Cannot verify the newer rig after removing bones: ' + ', '.join(missing))
            else:
                check_kept_rig(existing, identity, bones)
        rig = None if source.sfm_rig is None or keep_rig else encode_rig(
            api, source.sfm_rig, skeleton, identity, payload['attachments'], _paws(api, output, resolve),
            payload['vertices'])
        staged_model = stage / path.name
        payload['fingerprint'] = _fingerprint(writer, payload)
        unchanged = path.is_file() and writer.model_fingerprint(path) == payload['fingerprint']
        writer.write_model(staged_model, payload)
        staged_rig = None
        if rig is not None:
            staged_rig = stage / rig_path.name
            replacing_rig = rig_path.exists()
            if replacing_rig:
                preserve_legacy_operator_ids(rig, writer.inspect_rig(rig_path, allow_newer=True))
            writer.write_rig(staged_rig, rig, model_path=staged_model)
            if replacing_rig:
                if cmp(staged_rig, rig_path, shallow=False):
                    staged_rig = None
                else:
                    rig['revision'] += 1
                    writer.write_rig(staged_rig, rig, model_path=staged_model, overwrite=True)
        if unchanged:
            staged_model = None
        ensure_root(path)
        _publish(path, stage, materials.artifacts, staged_model, staged_rig, overwrite, replace_rig)
    return path, tuple(sorted(materials.unresolved, key=str.casefold))


def _publish(path, stage, artifacts, staged_model=None, staged_rig=None, overwrite=False, replace_rig=False):
    parent = path.parent
    rig_path = path.with_suffix('.krig2')
    created_files = []
    created_dirs = []
    replaced_files = []

    def mkdir(directory):
        try:
            directory.mkdir()
        except FileExistsError:
            if directory.is_symlink() or not directory.is_dir():
                raise
        else:
            created_dirs.append(directory)

    def link(src, dst):
        os.link(src, dst)
        created_files.append(dst)

    def replace(src, dst):
        backup = stage / f'previous-{len(replaced_files)}'
        os.link(dst, backup)
        os.replace(src, dst)
        replaced_files.append((backup, dst))

    try:
        mkdir(parent)
        # Textures come before the materials that name them.
        for rel in sorted(artifacts, key=lambda rel: rel.suffix == '.kmat2'):
            dst = parent / rel
            mkdir(dst.parent)
            if dst.exists():
                replace(stage / rel, dst)
            else:
                link(stage / rel, dst)
        if staged_rig is not None:
            if replace_rig and rig_path.exists():
                if rig_path.is_symlink() or not rig_path.is_file():
                    raise ValueError(f'{rig_path}: expected a regular rig file')
                replace(staged_rig, rig_path)
            else:
                link(staged_rig, rig_path)
        if staged_model is None:
            pass
        elif overwrite:
            os.replace(staged_model, path)
        else:
            link(staged_model, path)
    except BaseException:
        for backup, file in reversed(replaced_files):
            os.replace(backup, file)
        for file in reversed(created_files):
            file.unlink(missing_ok=True)
        for directory in reversed(created_dirs):
            if not any(directory.iterdir()):
                directory.rmdir()
        raise
