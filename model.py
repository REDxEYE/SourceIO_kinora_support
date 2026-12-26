from dataclasses import dataclass
from math import radians, tan

import bpy
import numpy as np
from mathutils import Euler, Matrix

from .flex import Face


BASIS = np.array(((0, -1, 0), (1, 0, 0), (0, 0, 1)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class KinoraVertexGroups:
    """What a Kinora Vertex Groups node gives: the names of the vertex groups to export."""
    names: tuple


def unit_scale(scene):
    units = scene.unit_settings
    return 1.0 if units.system == 'NONE' else units.scale_length / 0.0254


def xyzw(matrix):
    q = Matrix(matrix).to_quaternion().normalized()
    return (q.x, q.y, q.z, q.w)


def local_transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def source_euler(angles):
    pitch, yaw, roll = angles
    return np.asarray(Euler(tuple(map(radians, (roll, pitch, yaw))), 'XYZ').to_matrix())


def _normalized(vectors, label):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-12):
        raise ValueError(f'{label}: invalid direction vector')
    return vectors / lengths


def _shape_deltas(mesh, shape, world, scale, vertices, corners, normals):
    """The exported vertices that a shape moves, their places in the source mesh, and the changes."""
    linear = BASIS @ world[:3, :3]
    offsets = np.asarray(shape.positions, dtype=np.float32) - mesh.positions
    shaped = np.asarray(shape.normals, dtype=np.float32).reshape(-1, 3)[corners]
    # Most shapes move a small part of the mesh: leave the rest out before the expensive part.
    changed = np.flatnonzero(offsets.any(axis=1)[vertices] |
                             (shaped != mesh.faces['normals'].reshape(-1, 3)[corners]).any(axis=1))
    vertices, normals = vertices[changed], normals[changed]
    moved = (offsets[vertices].astype(np.float64) @ linear.T) * scale
    shaped = shaped[changed].astype(np.float64) @ np.linalg.inv(linear)
    lengths = np.linalg.norm(shaped, axis=1, keepdims=True)
    # A shape may close a face to nothing, which leaves it without a normal.
    turned = np.where(lengths > 1e-10, shaped / np.where(lengths > 1e-10, lengths, 1), normals) - normals
    if not np.isfinite(moved).all() or not np.isfinite(turned).all():
        raise ValueError(f'{mesh.name}: shape key {shape.name!r} has invalid positions or normals')
    kept = np.flatnonzero((np.abs(moved).max(axis=1) > 1e-5) | (np.abs(turned).max(axis=1) > 1e-3))
    return (changed[kept], vertices[kept], np.ascontiguousarray(moved[kept], dtype=np.float32),
            np.ascontiguousarray(turned[kept], dtype=np.float32))


def _skin(mesh, ids, skeleton, rigid):
    """The bones and the normalized weights of each exported vertex; `ids` is the source vertex of each."""
    used, places = np.unique(ids, return_inverse=True)
    rows = [mesh.weights[i] or (((rigid, 1.0),) if rigid else ()) for i in used]
    counts = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    if not counts.all():
        raise ValueError(f'{mesh.name}: vertex {used[counts.argmin()]} has no weights for the exported armature')
    bones = {bone: skeleton.index(bone) for bone in {bone for row in rows for bone, _ in row}}
    filled = np.arange(counts.max()) < counts[:, None]
    joints = np.zeros(filled.shape, dtype=np.int64)
    weights = np.zeros(filled.shape)
    joints[filled] = [bones[bone] for row in rows for bone, _ in row]
    weights[filled] = [weight for row in rows for _, weight in row]
    totals = weights.sum(axis=1)
    bad = ~np.isfinite(weights).all(axis=1) | (weights < 0).any(axis=1) | (totals <= 0)
    if bad.any():
        raise ValueError(f'{mesh.name}: invalid skin weights at vertex {used[bad.argmax()]}')
    return joints[places], (weights / totals[:, None])[places]


def _mesh_streams(mesh, world, scale, needs_tangents):
    linear = BASIS @ world[:3, :3]
    det = np.linalg.det(linear)
    if not np.isfinite(det) or abs(det) < 1e-12:
        raise ValueError(f'{mesh.name}: invalid or singular object transform')
    vertex_ids = mesh.faces['vertices']
    positions = (mesh.positions @ linear.T + BASIS @ world[:3, 3]) * scale
    normals = _normalized(mesh.faces['normals'] @ np.linalg.inv(linear), mesh.name)
    uvs = mesh.faces['uvs'].copy()
    uvs[..., 1] = 1 - uvs[..., 1]
    across = np.cross(np.eye(3)[np.abs(normals).argmin(axis=-1)], normals)
    if mesh.tangents is None:
        if needs_tangents.any():
            raise ValueError(f'{mesh.name}: a normal-mapped material requires an active UV layer and tangents')
        directions = across
        signs = np.ones(normals.shape[:-1])
    else:
        directions = mesh.tangents[..., :3] @ linear.T
        directions -= (directions * normals).sum(axis=-1, keepdims=True) * normals
        # A triangle without area on the texture may have no direction there: any will do.
        directions = np.where(np.linalg.norm(directions, axis=-1, keepdims=True) > 1e-6, directions, across)
        signs = mesh.tangents[..., 3] * (1 if det < 0 else -1)
    tangents = np.empty((*vertex_ids.shape, 4), dtype=np.float32)
    tangents[..., :3] = _normalized(directions, mesh.name)
    tangents[..., 3] = signs
    normals = np.ascontiguousarray(normals, dtype=np.float32)
    # Preserve distinct source vertices, even when all their corner attributes coincide.
    keys = np.column_stack((vertex_ids.ravel(), normals.reshape(-1, 3).view(np.int32),
                            uvs.reshape(-1, 2).view(np.int32), tangents.reshape(-1, 4).view(np.int32)))
    _, first, corners = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    vertices = vertex_ids.ravel()[first]
    faces = corners.reshape(-1, 3)
    if det > 0:  # The front of a Kinora face is clockwise, as in Source; Blender's is not. A mirror turns it already.
        faces = faces[:, (0, 2, 1)]
    return (vertices, first, faces, np.ascontiguousarray(positions[vertices], dtype=np.float32),
            normals.reshape(-1, 3)[first], uvs.reshape(-1, 2)[first], tangents.reshape(-1, 4)[first])


class Skeleton:
    def __init__(self, rig, scale):
        self.rig = rig
        self.scale = scale
        self.indices = {} if rig is None else {bone.name: i for i, bone in enumerate(rig.bones)}
        if len({name.lower() for name in self.indices}) != len(self.indices):
            raise ValueError('Kinora bone names must not differ only by case')
        self.parents = {} if rig is None else {bone.name: bone.parent for bone in rig.bones}
        self.from_world = np.eye(4) if rig is None else np.linalg.inv(rig.matrix_world)
        self.bind = {}
        self.locals = {}
        self.bones = []
        if rig is None:
            return
        for bone in rig.bones:
            matrix = np.array(bone.matrix_local)
            # Blender stores rest axes as floats that are off by a few 1e-5: take the nearest exact rotation.
            left, stretch, right = np.linalg.svd(matrix[:3, :3])
            rotation = left @ right
            if not np.allclose(stretch, 1, atol=1e-3) or np.linalg.det(rotation) <= 0:
                raise ValueError(f'{bone.name}: unsupported rest scale, shear or reflection')
            matrix[:3, :3] = BASIS @ rotation
            matrix[:3, 3] = BASIS @ matrix[:3, 3] * scale
            self.bind[bone.name] = matrix
            local = matrix if bone.parent is None else np.linalg.solve(self.bind[bone.parent], matrix)
            self.locals[bone.name] = local
            self.bones.append(dict(name=bone.name, parent=self.indices.get(bone.parent),
                                   position=local[:3, 3].tolist(), rotation=xyzw(local[:3, :3]),
                                   inverse_bind=np.linalg.inv(matrix)[:3].tolist()))

    def index(self, name):
        if name not in self.indices:
            raise ValueError(f'Bone {name!r} is not in the exported armature')
        return self.indices[name]

    def point(self, world):
        return BASIS @ (self.from_world @ (*world, 1.0))[:3] * self.scale

    def eyes(self, entries, attachments):
        """The eyeballs of the model. Adds the attachment that the eyes look from, unless there is one."""
        recipes = [eye for entry in entries for eye in entry.eyeballs]
        if not recipes:
            return []
        length = self.scale * np.cbrt(abs(np.linalg.det(self.from_world[:3, :3])))
        result = []
        for eye in recipes:
            bone = self.index(eye.bone)
            to_bone = np.linalg.inv(self.bind[eye.bone])
            forward, _, up = to_bone[:3, :3].T.tolist()  # The model looks along X in Kinora.
            result.append(dict(name=eye.name, bone=bone, origin=(to_bone @ (*self.point(eye.position), 1))[:3].tolist(),
                               up=up, forward=forward, radius=float(eye.diameter / 2 * length),
                               iris_scale=float(1 / (eye.iris_width * length)), z_offset=tan(radians(eye.z_angle))))
        if all(item['name'].casefold() != 'eyes' for item in attachments):
            chains = []
            for eye in recipes:
                chain = [eye.bone]
                while (parent := self.parents[chain[-1]]) is not None:
                    chain.append(parent)
                chains.append(chain)
            # The head that the eyes share, not an eye bone, which may turn.
            shared = next((bone for bone in chains[0] if all(bone in chain for chain in chains)), chains[0][0])
            centre = np.mean([self.point(eye.position) for eye in recipes], axis=0)
            matrix = np.linalg.solve(self.bind[shared], local_transform(np.eye(3), centre))
            attachments.append(dict(name='eyes', bone=self.index(shared), matrix=matrix[:3].tolist()))
        return result

    def attach(self, source, api):
        result = []
        indices = {}
        for item in source.attachments:
            if item.name.casefold() in indices:
                raise ValueError(f'Duplicate attachment {item.name!r}')
            indices[item.name.casefold()] = len(result)
            matrix = local_transform(source_euler(item.rotation), np.asarray(item.position) * self.scale)
            result.append(dict(name=item.name, bone=self.index(item.bone), matrix=matrix[:3].tolist()))

        for rule in source.procedural:
            bone = self.bones[self.index(rule.bone)] if hasattr(rule, 'bone') else None
            if bone is not None and 'procedural' in bone:
                raise ValueError(f'{rule.bone}: more than one procedural rule')
            if isinstance(rule, api.HelperBoneRecipe):
                control_index = self.index(rule.control)
                control = self.locals[rule.control]
                rest = self.locals[rule.bone]
                triggers = []
                for t in rule.triggers:
                    delta = Euler(t.helper_rotation, 'XYZ').to_matrix()
                    target = rest @ local_transform(delta, np.asarray(t.helper_location) * self.scale)
                    trigger = control[:3, :3] @ np.asarray(Euler(t.control_rotation, 'XYZ').to_matrix())
                    triggers.append(dict(inverse_tolerance=1 / radians(t.tolerance), trigger=xyzw(trigger),
                                         position=target[:3, 3].tolist(), rotation=xyzw(target[:3, :3])))
                data = dict(kind='quat_interp', control=control_index, triggers=triggers)
            elif isinstance(rule, api.AxisInterpRecipe):
                control_index = self.index(rule.control)
                root = self.parents[rule.bone] is None
                basis = BASIS if root else np.eye(3)
                poses = rule.poses
                if self.parents[rule.control] is None:
                    poses = (poses[3], poses[2], poses[0], poses[1], poses[4], poses[5])
                data = dict(kind='axis_interp', control=control_index, axis=rule.axis - 1,
                            positions=[(basis @ p * self.scale).tolist() for p, _ in poses],
                            rotations=[xyzw(basis @ source_euler(r)) for _, r in poses])
            elif isinstance(rule, api.AimRecipe):
                if rule.attachment and rule.target.casefold() not in indices:
                    raise ValueError(f'{rule.bone}: missing aim attachment {rule.target!r}')
                target = indices[rule.target.casefold()] if rule.attachment else self.index(rule.target)
                data = dict(kind='aim_at_attachment' if rule.attachment else 'aim_at_bone',
                            parent=self.index(rule.parent), target=target, aim=rule.aim, up=rule.up,
                            base=(np.asarray(rule.position) * self.scale).tolist())
            else:
                raise ValueError(f'{getattr(rule, "bone", "Procedural bones")}: Kinora does not simulate jiggle rules')
            bone['procedural'] = data
        return result


def _check_geometry(geometry):
    if geometry.auto_merge or geometry.vertex_animations:
        raise ValueError(f'{geometry.key}: collection merge and vertex animation are not supported')


def _mark_eyes(entries, groups, meshes, run_materials, shaders):
    """Tell each run of triangles which eyeball it is, by the Blender material of the eye."""
    number = 0
    for entry in entries:
        for eye in entry.eyeballs:
            runs = [run for run in groups[entry.geometry.key]
                    if run_materials[run][0].casefold() == eye.material.casefold()]
            if not runs:
                raise ValueError(f'Eyeball {eye.name!r}: no faces of {entry.name!r} use its material {eye.material!r}')
            for run in runs:
                if shaders.get(run_materials[run][1], 'EyeRefract') != 'EyeRefract':
                    raise ValueError(f'Eyeball {eye.name!r}: {eye.material!r} needs a Kinora Eye Material node, '
                                     'not a PBR one')
                meshes[run]['eyeball'] = number
            number += 1
    for run, (name, record) in enumerate(run_materials):
        if shaders.get(record) == 'EyeRefract' and 'eyeball' not in meshes[run]:
            raise ValueError(f'{name!r} is an eye material, but no Eyeball node of its Model entry uses it')


def _group_weights(mesh, names):
    """The weight of each source vertex of a captured mesh in the vertex groups of its object that `names` has.

    Read as the capture reads them, from the evaluated mesh, so that the vertices are the same."""
    obj = bpy.data.objects.get(mesh.name)
    if obj is None:
        raise ValueError(f'{mesh.name}: the object is gone, so its vertex groups cannot be read')
    wanted = {group.index: group.name for group in obj.vertex_groups if group.name in names}
    if not wanted:
        return {}
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    blender_mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    try:
        if len(blender_mesh.vertices) != len(mesh.positions):
            raise ValueError(f'{mesh.name}: its vertices changed since the capture; export again')
        result = {name: np.zeros(len(mesh.positions), dtype=np.float32) for name in wanted.values()}
        for i, vertex in enumerate(blender_mesh.vertices):
            for item in vertex.groups:
                if item.group in wanted:
                    result[wanted[item.group]][i] = item.weight
        return result
    finally:
        evaluated.to_mesh_clear()


def _pick_weights(picked, mesh, ids, offset, names):
    """Adds to `picked` the exported vertices of `mesh` that have weight in a group of `names`. `ids` is the source
    vertex of each exported vertex, and `offset` the place of the first of them in the model."""
    for group, per_vertex in _group_weights(mesh, names).items():
        found = per_vertex[ids]
        kept = np.flatnonzero(found > 0)
        if not len(kept):
            continue
        lists = picked.setdefault(group, ([], []))
        lists[0].append(kept + offset)
        lists[1].append(found[kept])


def _vertex_groups(picked, names, warnings):
    """The `vertex_groups` of the payload: the groups of `names` that a mesh has, with the vertices of weight above 0."""
    groups = []
    for name in names:
        if name not in picked:
            if warnings is not None:
                warnings.append(f'Vertex group {name!r} has no weight on any mesh of the model; it is not exported')
            continue
        vertices, weights = picked[name]
        groups.append(dict(name=name, vertices=np.concatenate(vertices).astype(np.uint32),
                           weights=np.clip(np.concatenate(weights), 0, 1).astype(np.float32)))
    return groups


def encode_model(api, source, identity, name, scale, materials, vertex_group_names=(), warnings=None):
    """`vertex_group_names`: the vertex groups of the meshes to write into the model; `warnings` gets the problems
    that do not stop the export."""
    if len({group.casefold() for group in vertex_group_names}) != len(vertex_group_names):
        raise ValueError('Kinora vertex group names must not differ only by case')
    picked = {}
    part_choices = [(entry.name, (entry.geometry,)) for entry in source.models]
    part_choices.extend((group.name, group.entries) for group in source.bodygroups)
    owners = {}
    for part, choices in part_choices:
        for geometry in choices:
            if not isinstance(geometry, api.GeometryRecipe):
                continue
            first = owners.setdefault(geometry.key.casefold(), part)
            if first != part:
                raise ValueError(f'{geometry.key}: geometry is shared by independently visible parts '
                                 f'{first!r} and {part!r}')
    captures = {}
    rig = None
    keep_bones = api.used_bones(source)
    for geom in source.geometries:
        _check_geometry(geom)
        key = geom.source, geom.rig, geom.stereo_balance_groups
        if key not in captures:
            captures[key] = api.capture_geometry(geom, include_shapes=True, keep_bones=keep_bones)
        capture = captures[key]
        if capture.rig is not None:
            if rig is not None and rig != capture.rig:
                raise ValueError('Kinora models use one exported armature')
            rig = capture.rig
    entries = {entry.geometry.key: entry for entry in (*source.flex_entries, *source.models)}
    shaped = {}
    for geom in source.geometries:
        rule_set = entries[geom.key].flex_rule_set if geom.key in entries else None
        capture = captures[geom.source, geom.rig, geom.stereo_balance_groups]
        shaped[geom.key] = api.derive_rule_shapes(capture, rule_set.rules) if rule_set else capture
    advanced, errors = api.advanced_flex(source)
    if errors:
        raise ValueError('; '.join(f'Advanced flex Text {text!r}: {error}' for text, error in errors.items()))
    face = Face(api, shaped, entries, advanced)
    skeleton = Skeleton(rig, scale)
    attachments = skeleton.attach(source, api)
    eyeballs = skeleton.eyes(source.models, attachments)
    if eyeballs:
        face.add_eye_controllers()
    positions, normals, uvs, tangents, indices = [], [], [], [], []
    skins = []
    meshes, slots, groups = [], {}, {}
    run_materials = []
    mesh_slots = {}
    for capture in captures.values():
        for mesh in capture.meshes:
            used = {}
            for i in dict.fromkeys(mesh.faces['material']):
                material = materials.slot(mesh.materials[i], mesh.material_keys[i])
                used[i] = slots.setdefault(material, len(slots))
            mesh_slots[mesh] = used
    base_records = list(slots)
    rows = materials.skins(slots, source.skinfamilies)
    normal_mapped = {slot for row in rows for slot, material in enumerate(row)
                     if materials.records[material].get('requires_tangents')}
    first = vertex_offset = 0
    for geom in source.geometries:
        capture = captures[geom.source, geom.rig, geom.stereo_balance_groups]
        runs = []
        for mesh, flexed in zip(capture.meshes, shaped[geom.key].meshes, strict=True):
            face_slots = mesh.faces['material']
            slot_data = mesh_slots[mesh]
            mapped = np.isin(face_slots, [i for i, slot in slot_data.items() if slot in normal_mapped])
            world = skeleton.from_world @ mesh.matrix_world
            ids, corners, triangles, p, n, u, t = _mesh_streams(mesh, world, scale, mapped)

            def deltas(shape):
                kept, sources, moved, turned = _shape_deltas(mesh, shape, world, scale, ids, corners, n)
                return np.asarray(kept + vertex_offset, dtype=np.uint32), sources, moved, turned

            face.add_mesh(geom.key, flexed, deltas)
            if vertex_group_names:
                _pick_weights(picked, mesh, ids, vertex_offset, vertex_group_names)
            positions.append(p)
            normals.append(n)
            uvs.append(u)
            tangents.append(t)
            if rig is not None:
                rigid = mesh.parent_bone if mesh.parent == rig.name and mesh.parent_type == 'BONE' else None
                skins.append(_skin(mesh, ids, skeleton, rigid))
            for i, slot in slot_data.items():
                block = np.asarray(triangles[face_slots == i].ravel() + vertex_offset, dtype=np.uint32)
                indices.append(block)
                runs.append(len(meshes))
                run_materials.append((mesh.materials[i] or '', base_records[slot]))
                meshes.append(dict(first=first, count=len(block), slot=slot))
                first += len(block)
            vertex_offset += len(ids)
        groups[geom.key] = runs
    if not indices:
        raise ValueError('Kinora model has no drawable triangles')
    _mark_eyes(source.models, groups, meshes, run_materials, materials.shaders)
    parts = [dict(name=entry.name, options=[dict(name=entry.name, meshes=groups[entry.geometry.key])])
             for entry in source.models]
    for group in source.bodygroups:
        options = [dict(name=entry.basename, meshes=groups[entry.key]) if isinstance(entry, api.GeometryRecipe)
                   else dict(name='blank', meshes=[]) for entry in group.entries]
        parts.append(dict(name=group.name, options=options))
    vertices = dict(positions=np.concatenate(positions), normals=np.concatenate(normals),
                    uvs=np.concatenate(uvs), tangents=np.concatenate(tangents))
    if skins:
        width = max(bones.shape[1] for bones, _ in skins)
        if width > 255 or len(skeleton.bones) > 65536:
            raise ValueError('Skin exceeds Kinora influence or bone-index limits')
        joints = np.zeros((vertex_offset, width), dtype=np.uint16)
        influences = np.zeros((vertex_offset, width), dtype=np.float32)
        start = 0
        for bones, values in skins:
            place = slice(start, start + len(bones)), slice(bones.shape[1])
            joints[place], influences[place] = bones, values
            start += len(bones)
        vertices.update(influences=width, joints=joints, weights=influences)
    payload = dict(id=identity, name=name, vertices=vertices, indices=np.concatenate(indices), meshes=meshes,
                   materials=materials.records, parts=parts, skins=rows, bones=skeleton.bones,
                   attachments=attachments)
    if eyeballs:
        payload['eyeballs'] = eyeballs
    if groups := _vertex_groups(picked, vertex_group_names, warnings):
        payload['vertex_groups'] = groups
    if (flexes := face.payload()) is not None:
        payload['face'] = flexes
    return payload, skeleton
