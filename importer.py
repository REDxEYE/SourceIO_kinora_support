"""Imports a .kmodel2: the armature, the meshes, the materials, and the node tree that exports them again."""

import json
from pathlib import Path
import re
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Matrix

from .bake import BAKE_MAPS, NUMBERS
from .library import models_folder, shorten
from .materials import EYE_MAPS, MAPS, Materials
from .model import BASIS, JIGGLE_Y_TIP, unit_scale
from .recipe import TreeBuilder, decode_recipe, groups_of, unpack


_PBR = 'SourceIOKinoraPbrMaterialNode'
_EYE = 'SourceIOKinoraEyeMaterialNode'
_EYE_PROPS = {'$dilation': 'dilation', '$parallaxstrength': 'parallax_strength', '$corneabumpstrength': 'cornea_strength'}
_BLOCKS = {'bc1': 'BC1', 'bc2': 'BC2', 'bc3': 'BC3', 'bc7': 'BC7'}


def _lookup(folder, kind, stem, suffix):
    """A file that a model names: in the folder of its kind beside the model, or beside a folder above it."""
    for parent in (folder, *folder.parents):
        path = parent / kind / (stem + suffix)
        if path.is_file():
            return path
        if (parent / 'kinora-root.json').is_file():
            break
    return None


def _pixels(texture):
    """RGBA rows from the top, as bytes or as linear floats."""
    from SourceIO.library.utils.pylib.image import decode_texture

    width, height, form, data = (texture[key] for key in ('width', 'height', 'format', 'data'))
    if form == 'rgba8':
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4).copy()
    elif form == 'rgba8_snorm':
        signed = np.frombuffer(data, dtype=np.int8).reshape(height, width, 4).astype(np.float32)
        pixels = np.rint((signed.clip(-127) / 127 + 1) * 127.5).astype(np.uint8)
    elif form in _BLOCKS:
        pixels = np.frombuffer(decode_texture(data, width, height, _BLOCKS[form]), dtype=np.uint8)
        pixels = pixels.reshape(height, width, 4).copy()
    elif form == 'bc4':
        grey = np.frombuffer(decode_texture(data, width, height, 'BC4'), dtype=np.uint8)
        pixels = np.full((height, width, 4), 255, dtype=np.uint8)
        pixels[..., :3] = grey.reshape(height, width, 1)
    elif form == 'bc5':
        xy = np.frombuffer(decode_texture(data, width, height, 'BC5'), dtype=np.uint8).reshape(height, width, 2)
        x, y = np.moveaxis(xy.astype(np.float32) / 127.5 - 1, -1, 0)
        pixels = np.full((height, width, 4), 255, dtype=np.uint8)
        pixels[..., :2] = xy
        pixels[..., 2] = np.rint((np.sqrt(np.clip(1 - x * x - y * y, 0, 1)) + 1) * 127.5)
    else:
        if form == 'bc6h':
            data = decode_texture(data, width, height, 'BC6H')
        numbers = np.frombuffer(data, dtype=np.float16).reshape(height, width, -1)
        pixels = np.ones((height, width, 4), dtype=np.float32)
        pixels[..., :3] = numbers[..., :3]
        if numbers.shape[-1] == 4:
            pixels[..., 3] = numbers[..., 3]
    return pixels


class _Assets:
    """The materials and textures of the model as those of Blender and as nodes."""

    def __init__(self, writer, folder, model, scale, made, warnings):
        self.writer = writer
        self.folder = folder
        self.records = model['materials']
        self.metres = scale * 0.0254
        self.made = made
        self.warnings = warnings
        self.ids = {}
        self.links = []  # Material node, its input, the role of the map, the file.
        self._images = {}
        self._files = {}
        self._nodes = {}

    def file(self, stem):
        """The contents of a .kmat2, or None."""
        if stem not in self._files:
            path = _lookup(self.folder, 'materials', stem, '.kmat2') if stem else None
            self._files[stem] = None if path is None else self.writer.read_material(path)
        return self._files[stem]

    def image(self, stem):
        """The picture of a .ktx2 with its path and what the file says of it, or None."""
        if stem in self._images:
            return self._images[stem]
        from SourceIO.library.utils.pylib.image import encode_exr, encode_png

        path = _lookup(self.folder, 'textures', stem, '.ktx2')
        result = None
        if path is None:
            self.warnings.append(f'The texture {stem}.ktx2 is missing')
        else:
            texture = self.writer.read_texture(path)
            pixels = _pixels(texture)
            height, width = pixels.shape[:2]
            image = bpy.data.images.new(stem, width, height, alpha=True, float_buffer=pixels.dtype == np.float32)
            self.made.append(image)
            encoded = (encode_png if pixels.dtype == np.uint8 else encode_exr)(pixels.tobytes(), width, height, 4)
            image.pack(data=encoded, data_len=len(encoded))
            image.source = 'FILE'
            image.colorspace_settings.name = ('sRGB' if texture['srgb'] else 'Linear Rec.709'
                                              if texture['role'] == 'color' and pixels.dtype == np.float32
                                              else 'Non-Color')
            result = image, path, texture
        self._images[stem] = result
        return result

    def material(self, name, stem=None):
        """The Blender material of a slot; `stem` is its file."""
        key = 'Material', name
        if key not in self.ids:
            material = self.ids[key] = bpy.data.materials.new(name)
            self.made.append(material)
            data = self.file(stem)
            if data is None:
                if stem:
                    self.warnings.append(f'The material {stem}.kmat2 of {name!r} is missing')
            elif data['shader'] == 'PBR':
                _shade(material, data['params'], self)
            elif iris := data['params'].get('$iris' if data['shader'] == 'EyeRefract' else '$basetexture', {}).get('file'):
                _shade(material, dict(base_color_map=dict(file=iris)), self)
        return self.ids[key]

    def _source(self, tree, stem, location):
        key = tree.name, stem
        if key not in self._nodes:
            node = self._nodes[key] = tree.nodes.new('SourceIOImageSourceNode')
            node.image = self.image(stem)[0]
            node.location = location
        return self._nodes[key]

    def _link(self, tree, node, label, role, params, field, location):
        """Link the texture of a map to an input of a material node."""
        stem = params[field]['file']
        if self.image(stem) is None:
            return
        _, path, texture = self.image(stem)
        source = self._source(tree, stem, location)
        output = source.outputs[0]
        if role == 'channel':
            key = tree.name, stem, 'split'
            if key not in self._nodes:
                split = self._nodes[key] = tree.nodes.new('SourceIOTextureSplitChannelsNode')
                split.location = source.location.x + 200, source.location.y
                tree.links.new(output, split.inputs[0])
            channel = params.get(field.removesuffix('_map') + '_channel', 'r')
            output = self._nodes[key].outputs[channel.upper()]
        # The two pictures of the middle of an eye are clamped without a node.
        if texture['clamp'] and role not in {'iris', 'cornea'}:
            key = tree.name, stem, output.name, 'clamp'
            if key not in self._nodes:
                clamp = self._nodes[key] = tree.nodes.new('SourceIOTextureClampNode')
                clamp.location = source.location.x + 350, source.location.y
                clamp.clamp_u, clamp.clamp_v = 'u' in texture['clamp'], 'v' in texture['clamp']
                tree.links.new(output, clamp.inputs[0])
            output = self._nodes[key].outputs[0]
        tree.links.new(output, node.inputs[label])
        self.links.append((node, label, role, path))

    def node(self, tree, name, stem, location, resource_id=None):
        """The material node for a .kmat2, with its textures linked, or None if no node can author it."""
        data = self.file(stem)
        if data is None or data['shader'] not in {'PBR', 'EyeRefract'}:
            return None
        node = tree.nodes.new(_PBR if data['shader'] == 'PBR' else _EYE)
        node.location = location
        node.material = self.material(name, stem)
        if resource_id is None and (own := re.fullmatch('mat_([0-9a-f]{32})', stem)):
            resource_id = own[1]
        if resource_id:
            node.resource_id = resource_id
        (self._pbr if data['shader'] == 'PBR' else self._eye)(tree, node, dict(data['params']), location)
        return node

    def _pbr(self, tree, node, params, location):
        from .nodes import EXTRA_MAPS

        used = set()
        # What a file leaves out has the default of Kinora, which is not that of the node here.
        node.normal_convention = params.get('normal_convention', 'directx')
        node.double_sided = params.get('double_sided', False)
        for name, value in params.items():
            if name in node.bl_rna.properties and name not in {'name', 'extra', 'material'}:
                setattr(node, name, value)
                used.add(name)
        maps = [(label, field, role) for label, field, role in (*MAPS, *EXTRA_MAPS) if field + '_map' in params]
        for row, (label, field, role) in enumerate(maps):
            if label not in node.inputs:
                node.inputs.new('SourceIOTextureChannelSocket' if role == 'channel' else 'SourceIOTextureSocket', label)
            self._link(tree, node, label, role, params, field + '_map', (location[0] - 700, location[1] - 160 * row))
            used |= {field + '_map', field + '_channel'}
        for label, field, role in MAPS:
            if role == 'channel' and field in params:
                node.inputs[label].default_value = params[field]
                used.add(field)
        extra = {name: value for name, value in params.items() if name not in used}
        for name in [name for name in extra if name.endswith('_map')]:
            self.warnings.append(f'{node.material.name}: {name.replace("_", " ")} has no input in the node; it is left out')
            del extra[name]
        node.extra = json.dumps(extra) if extra else ''

    def _eye(self, tree, node, params, location):
        for name, prop in _EYE_PROPS.items():
            if name in params:
                setattr(node, prop, params.pop(name))
        for row, (label, field, role) in enumerate(EYE_MAPS):
            if params.get(field, {}).get('file'):
                self._link(tree, node, label, role, params, field, (location[0] - 700, location[1] - 160 * row))
                del params[field]
        if params:
            self.warnings.append(f'{node.material.name}: the eye node has no field for {", ".join(params)}')


def _shade(material, params, assets):
    """Set up the Principled BSDF of a material from the parameters of Kinora's PBR shader."""
    if material.node_tree is None:  # Blender before 5.0
        material.use_nodes = True
    tree = material.node_tree
    shader = next((node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
    if shader is None:
        shader = tree.nodes.new('ShaderNodeBsdfPrincipled')
        output = next((node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL'), None)
        output = output or tree.nodes.new('ShaderNodeOutputMaterial')
        tree.links.new(shader.outputs[0], output.inputs['Surface'])
    material.use_backface_culling = not params.get('double_sided', False)
    if params.get('alpha_mode') == 'blend':
        material.surface_render_method = 'BLENDED'
    pictures = {}
    row = 0

    def picture(stem):
        nonlocal row
        if stem not in pictures:
            found = assets.image(stem)
            if found is None:
                return None
            node = pictures[stem] = tree.nodes.new('ShaderNodeTexImage')
            node.image = found[0]
            node.location = shader.location.x - 900, shader.location.y - 280 * row
            if found[2]['clamp']:
                node.extension = 'EXTEND'
            row += 1
        return pictures[stem]

    for label, field, role in BAKE_MAPS:
        if label == 'Occlusion':
            continue
        socket = shader.inputs[label]
        if field in params and role != 'normal':
            value = params[field]
            socket.default_value = (*value, 1) if role == 'color' else value
        node = picture(params[field + '_map']['file']) if params.get(field + '_map', {}).get('file') else None
        if node is None:
            continue
        output = node.outputs['Color']
        place = node.location.x + 350, node.location.y
        if role == 'channel':
            channel = params.get(field + '_channel', 'r')
            if channel == 'a':
                output = node.outputs['Alpha']
            elif channel != 'r' or assets.image(params[field + '_map']['file'])[2]['format'] != 'bc4':
                split = tree.nodes.new('ShaderNodeSeparateColor')
                split.location = place
                tree.links.new(output, split.inputs[0])
                output = split.outputs['rgb'.index(channel)]
            ends = params.get(field + '_range', (0, 1000) if field == 'thin_film_thickness' else (0, 1))
            if tuple(ends) != (0, 1):
                spread = tree.nodes.new('ShaderNodeMapRange')
                spread.location = place[0] + 180, place[1]
                spread.inputs['To Min'].default_value, spread.inputs['To Max'].default_value = ends
                tree.links.new(output, spread.inputs['Value'])
                output = spread.outputs[0]
        elif role == 'normal':
            if params.get('normal_convention', 'directx') == 'directx':
                flip = tree.nodes.new('ShaderNodeVectorMath')
                flip.operation = 'MULTIPLY_ADD'
                flip.location = place
                flip.inputs[1].default_value, flip.inputs[2].default_value = (1, -1, 1), (0, 1, 0)
                tree.links.new(output, flip.inputs[0])
                output = flip.outputs[0]
            bump = tree.nodes.new('ShaderNodeNormalMap')
            bump.location = place[0] + 180, place[1]
            bump.inputs['Strength'].default_value = params.get('normal_strength', 1) if field == 'normal' else 1
            tree.links.new(output, bump.inputs['Color'])
            output = bump.outputs[0]
        elif tuple(params.get(field, (1, 1, 1))) != (1, 1, 1):
            tint = tree.nodes.new('ShaderNodeVectorMath')
            tint.operation = 'MULTIPLY'
            tint.location = place
            tint.inputs[1].default_value = params[field]
            tree.links.new(output, tint.inputs[0])
            output = tint.outputs[0]
        tree.links.new(output, socket)
    for label, field in NUMBERS:
        if field in params:
            value = params[field]
            shader.inputs[label].default_value = value / assets.metres if field == 'subsurface_scale' else value
    shader.inputs['Emission Strength'].default_value = params.get('emission_strength', 0)


def _faces(triangles, points, polygons, leads=()):
    """The corners of the polygons that the `triangles` were cut from, the number of corners of each, and its number.
    `points`: the vertex of the mesh at each corner, as the export may split a corner between its triangles. `polygons`:
    the polygon of each triangle, sorted. `leads`: the first vertex of each polygon of more than 4 corners."""
    counts = np.bincount(polygons)
    first = np.cumsum(counts) - counts
    sizes = counts + 2
    starts = np.cumsum(sizes) - sizes
    corners = np.empty(sizes.sum(), dtype=np.int64)
    single = np.flatnonzero(counts == 1)
    corners[starts[single][:, None] + np.arange(3)] = triangles[first[single]]
    others = np.flatnonzero(counts > 2).tolist()
    leads = dict(zip(others, leads))

    quads = np.flatnonzero(counts == 2)
    a, b = triangles[first[quads]], triangles[first[quads] + 1]
    p, q = points[first[quads]], points[first[quads] + 1]
    # The side that both triangles have, once in each direction.
    shared = (p[:, :, None] == np.roll(q, -1, axis=1)[:, None]) & (np.roll(p, -1, axis=1)[:, :, None] == q[:, None])
    good = shared.sum(axis=(1, 2)) == 1
    others.extend(quads[~good].tolist())
    i, j = np.unravel_index(shared.reshape(-1, 9).argmax(axis=1), (3, 3))
    row = np.arange(len(quads))
    # From this corner Blender cuts it into the same triangles in the same order.
    whole = np.stack((a[row, (i + 1) % 3], a[row, (i + 2) % 3], a[row, i], b[row, (j + 2) % 3]), axis=1)
    corners[starts[quads[good]][:, None] + np.arange(4)] = whole[good]

    split = {}
    for polygon in others:
        own = slice(first[polygon], first[polygon] + counts[polygon])
        parts = points[own].tolist()
        corner = dict(zip(points[own].ravel().tolist(), triangles[own].ravel().tolist()))
        sides = {(part[i], part[(i + 1) % 3]) for part in parts for i in range(3)}
        after = {start: end for start, end in sides if (end, start) not in sides}
        ring = [leads[polygon] if leads.get(polygon) in after else parts[0][0]]
        while len(ring) < len(after) and ring[-1] in after:
            ring.append(after[ring[-1]])
        if len(ring) == sizes[polygon] == len(set(ring)) and after.get(ring[-1]) == ring[0]:
            corners[starts[polygon]:starts[polygon] + sizes[polygon]] = [corner[point] for point in ring]
        else:
            split[polygon] = triangles[own].tolist()  # It touches itself: its triangles stay.
    owners = np.arange(len(counts))
    if split:
        rows = [(owner, part) for owner in owners.tolist()
                for part in split.get(owner, [corners[starts[owner]:starts[owner] + sizes[owner]].tolist()])]
        owners = np.array([owner for owner, _ in rows])
        sizes = np.array([len(part) for _, part in rows])
        corners = np.array([corner for _, part in rows for corner in part])
    return corners, sizes, owners


class _Geometry:
    """The vertices of the model, and the meshes that are made from them."""

    def __init__(self, model, scale):
        vertices = model['vertices']
        self.model = model
        self.scale = scale
        self.positions = np.asarray(vertices['positions']).reshape(-1, 3)
        self.normals = np.asarray(vertices['normals']).reshape(-1, 3)
        self.uvs = np.asarray(vertices['uvs']).reshape(-1, 2)
        width = vertices.get('influences', 0)
        self.joints = np.asarray(vertices['joints']).reshape(-1, width) if width else None
        self.weights = np.asarray(vertices['weights']).reshape(-1, width) if width else None
        self.indices = np.asarray(model['indices']).reshape(-1, 3)
        self.morphs = [dict(row, vertices=np.asarray(row['vertices']), positions=np.asarray(row['positions']).reshape(-1, 3))
                       for row in model.get('face', {}).get('morphs', ())]

    def triangles(self, runs):
        return [self.indices[run['first'] // 3:(run['first'] + run['count']) // 3] for run in runs]

    def welded(self, used):
        """For a model without a recipe: the same number for the vertices that were one, by all that they have."""
        rows = [self.positions[used]]
        if self.joints is not None:
            rows += [self.joints[used], self.weights[used]]
        mix = np.random.default_rng(0)
        moved = np.zeros((len(self.positions), 3))
        for morph in self.morphs:
            moved[morph['vertices']] += morph['positions'] * mix.random()
        rows.append(moved[used])
        return np.unique(np.concatenate([row.astype(np.float64) for row in rows], axis=1), axis=0, return_inverse=True)[1]

    def mesh(self, name, used, group, runs, world, slots, record):
        """`used`: the vertices of the model in the mesh. `group`: the vertex of the mesh that each of them is a part of.
        `runs`: the slot and the triangles of each run. `world`: the mesh in the space of the armature."""
        count = int(group.max()) + 1
        first = np.empty(count, dtype=np.int64)
        first[group[::-1]] = np.arange(len(used))[::-1]
        linear = BASIS @ world[:3, :3]
        back = np.linalg.inv(linear.T)
        points = (self.positions[used[first]].astype(np.float64) / self.scale - BASIS @ world[:3, 3]) @ back

        triangles = np.concatenate([part for _, part in runs])
        if np.linalg.det(linear) > 0:
            triangles = triangles[:, (0, 2, 1)]
        slot = np.repeat([slot for slot, _ in runs], [len(part) for _, part in runs])
        polygons = (groups_of(record['polygons'], len(triangles)) if 'polygons' in record
                    else np.arange(len(triangles)))
        places = np.empty(len(self.positions), dtype=np.int64)
        places[used] = group
        leads = unpack(record['leads'], np.int32).tolist() if 'leads' in record else ()
        corners, sizes, owners = _faces(triangles, places[triangles], polygons, leads)
        firsts = np.cumsum(np.bincount(polygons)) - np.bincount(polygons)

        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(count)
        mesh.vertices.foreach_set('co', points.astype(np.float32).ravel())
        mesh.loops.add(len(corners))
        mesh.loops.foreach_set('vertex_index', places[corners].astype(np.int32))
        mesh.polygons.add(len(sizes))
        mesh.polygons.foreach_set('loop_start', (np.cumsum(sizes) - sizes).astype(np.int32))
        mesh.polygons.foreach_set('material_index', slot[firsts[owners]].astype(np.int32))
        mesh.polygons.foreach_set('use_smooth', np.ones(len(sizes), dtype=bool))
        for material in slots:
            mesh.materials.append(material)
        mesh.update(calc_edges=True)
        uv = mesh.uv_layers.new(name=record.get('uv', 'UVMap'), do_init=False)
        coords = self.uvs[corners].copy()
        coords[:, 1] = 1 - coords[:, 1]
        uv.data.foreach_set('uv', coords.ravel())
        normals = self.normals[corners].astype(np.float64) @ linear
        mesh.normals_split_custom_set((normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(np.float32))
        return mesh, points, back, places, used[first]

    def shape_keys(self, obj, points, back, places, used, record):
        shapes = record['shapes']
        if not shapes:
            return
        obj.shape_key_add(name=record.get('basis', 'Basis'), from_mix=False)
        inside = np.zeros(len(self.positions), dtype=bool)
        inside[used] = True

        def delta(morph):
            result = np.zeros_like(points)
            if morph is not None:
                row = self.morphs[morph]
                own = inside[row['vertices']]
                result[places[row['vertices'][own]]] = row['positions'][own].astype(np.float64) / self.scale @ back
            return result

        settings = {name: rest for name, *rest in record['keys']} or {shape[2]: (0, 1, 0) for shape in shapes}
        for name, (low, high, value) in settings.items():
            parts = {side: (morph, factor) for _, morph, source, side, factor in shapes if source == name and factor}
            if not parts:
                continue
            # A flex rule made the left and the right half of a key, or a whole one; one half alone stays a half.
            wanted = [parts['']] if '' in parts else parts.values()
            moved = sum(delta(morph) / factor for morph, factor in wanted)
            key = obj.shape_key_add(name=name, from_mix=False)
            key.data.foreach_set('co', (points + moved).astype(np.float32).ravel())
            key.slider_min, key.slider_max = low, high
            key.value = value

    def groups(self, obj, places, used, record, bones):
        """The vertex groups; returns the bone that alone holds the whole mesh, if one does."""
        def add(name, vertices, weights):
            group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
            values, which = np.unique(weights, return_inverse=True)
            order = np.argsort(which, kind='stable')
            ends = np.cumsum(np.bincount(which, minlength=len(values)))
            for value, part in zip(values.tolist(), np.split(vertices[order], ends[:-1])):
                group.add(part.tolist(), value, 'REPLACE')

        rigid = None
        if self.joints is not None:
            joints, weights = self.joints[used], self.weights[used]
            present = np.unique(joints[weights > 0])
            if len(present) == 1:
                rigid = bones[present[0]]
            for bone in present:
                row, column = np.nonzero((joints == bone) & (weights > 0))
                add(bones[bone], row, weights[row, column])
        inside = np.zeros(len(self.positions), dtype=bool)
        inside[used] = True
        for picked in self.model.get('vertex_groups', ()):
            vertices, weights = np.asarray(picked['vertices']), np.asarray(picked['weights'])
            own = inside[vertices]
            if own.any() and picked['name'] not in bones:
                add(picked['name'], places[vertices[own]], weights[own])
        for name, text in record['groups'].items():
            weights = unpack(text, np.float32)
            if len(weights) == len(used) and name not in bones:
                kept = np.flatnonzero(weights > 0)
                add(name, kept, weights[kept])
        return rigid


def _armature(context, model, names, recipe, scale, collection, made):
    if not model.get('bones'):
        return None
    record = recipe.get('rig') or {}
    data = bpy.data.armatures.new(record.get('data', model['name']))
    rig = bpy.data.objects.new(record.get('name', model['name']), data)
    made += [rig, data]
    collection.objects.link(rig)
    rig.matrix_world = Matrix(record.get('matrix', np.eye(4).tolist()))
    rig.show_in_front = record.get('in_front', False)
    data.display_type = record.get('display', 'OCTAHEDRAL')
    binds = []
    y_tip = set(record.get('y_tip', ()))
    for name, bone in zip(names, model['bones'], strict=True):
        bind = np.linalg.inv(np.array([*bone['inverse_bind'], (0, 0, 0, 1)], dtype=np.float64))
        rotation = BASIS.T @ bind[:3, :3]
        if name in y_tip:
            rotation = rotation @ JIGGLE_Y_TIP.T
        left, _, right = np.linalg.svd(rotation)
        # A bone of Blender has no scale and is no mirror, as a few of SFM are.
        bind[:3, :3] = left @ np.diag((1, 1, np.sign(np.linalg.det(left @ right)))) @ right
        bind[:3, 3] = BASIS.T @ bind[:3, 3] / scale
        binds.append(bind)
    lengths = [np.inf] * len(binds)
    for i, bone in enumerate(model['bones']):
        if bone['parent'] is not None:
            gap = np.linalg.norm(binds[i][:3, 3] - binds[bone['parent']][:3, 3])
            if gap * scale > 0.05:  # Blender loses the direction of a bone that is almost a point.
                lengths[bone['parent']] = min(lengths[bone['parent']], gap)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        for i, bone in enumerate(model['bones']):
            edit = data.edit_bones.new(names[i])
            known = record.get('bones', {}).get(names[i])
            if not np.isfinite(lengths[i]):  # The parent, which comes first, has a length by now.
                lengths[i] = lengths[bone['parent']] / 2 if bone['parent'] is not None else 1 / scale
            edit.length = known[0] if known else max(lengths[i], 0.05 / scale)
            edit.matrix = Matrix(binds[i].tolist())
            edit.use_deform = known[1] if known else True
            if bone['parent'] is not None:
                edit.parent = data.edit_bones[names[bone['parent']]]
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def _plain_records(model):
    """The objects of a model without a recipe: one for each choice of its body groups, with the runs of each."""
    left = set(range(len(model['meshes'])))
    for part in model['parts']:
        for option in part['options']:
            runs = [run for run in option['meshes'] if model['meshes'][run]['count'] and run in left]
            if runs:
                left -= set(runs)
                name = part['name'] if len(part['options']) == 1 else option['name']
                yield name or part['name'], (part['name'], option['name']), runs
    if left := [run for run in sorted(left) if model['meshes'][run]['count']]:
        yield model['name'], (model['name'], ''), left


class _Importer:
    def __init__(self, api, writer, path, context, warnings):
        self.api, self.writer, self.path, self.context, self.warnings = api, writer, path, context, warnings
        self.made = []
        self.model = writer.read_model(path)
        self.recipe = decode_recipe(self.model.get('recipe'))
        self.scale = self.recipe['scale'] if self.recipe else unit_scale(context.scene)
        self.assets = _Assets(writer, path.parent, self.model, self.scale, self.made, warnings)
        self.ids = self.assets.ids
        self.geometry = _Geometry(self.model, self.scale)
        aliases = ((self.recipe or {}).get('rig') or {}).get('bone_names', {})
        originals = {alias: name for name, alias in aliases.items()}
        self.bones = [originals.get(bone['name'], bone['name']) for bone in self.model.get('bones', ())]
        self.options = {}

    def _slot_material(self, slot):
        record = self.model['materials'][self.model['skins'][0][slot]]
        return self.assets.material(record['name'], record.get('file'))

    def _object(self, name, used, group, runs, slots, record):
        matrix = np.array(record['matrix'])
        from_world = np.linalg.inv(np.array(self.rig.matrix_world)) if self.rig else np.eye(4)
        mesh, points, back, places, first = self.geometry.mesh(name, used, group, runs, from_world @ matrix, slots, record)
        obj = bpy.data.objects.new(name, mesh)
        self.made += [obj, mesh]
        self.collection.objects.link(obj)
        rigid = self.geometry.groups(obj, places, first, record, self.bones)
        self.geometry.shape_keys(obj, points, back, places, first, record)
        if self.rig is not None:
            obj.parent = self.rig
            if record.get('parent_type') == 'BONE' and rigid == record['parent_bone']:
                obj.parent_type, obj.parent_bone = 'BONE', rigid
                obj.vertex_groups.remove(obj.vertex_groups[rigid])
            else:
                obj.modifiers.new('Armature', 'ARMATURE').object = self.rig
            self.context.view_layer.update()
        obj.matrix_world = Matrix(matrix.tolist())
        return obj

    def _recipe_objects(self):
        runs = self.model['meshes']
        legacy = iter(runs)
        for record in self.recipe['meshes']:
            if 'index_runs' in record:
                own = [dict(runs[run], first=runs[run]['first'] + start * 3, count=count * 3)
                       for (run, start), (_, count) in zip(record['index_runs'], record['runs'], strict=True)]
            else:
                own = [next(legacy) for _ in record['runs']]
            if ('Object', record['object']) in self.ids:
                continue  # Two geometries of the model are the same object.
            slots = [self.assets.material(name) if name and ('Material', name) in self.ids else name
                     for name in record['slots']]
            parts = []
            for (slot, _), run, triangles in zip(record['runs'], own, self.geometry.triangles(own)):
                parts.append((slot, triangles))
                if slot < len(slots):
                    slots[slot] = self._slot_material(run['slot'])
            slots = [(self.assets.material(slot) if slot else None) if isinstance(slot, str) else slot for slot in slots]
            used = np.arange(record['start'], record['start'] + record['vertices'])
            group = groups_of(record['split'], len(used))
            self.ids['Object', record['object']] = self._object(record['object'], used, group, parts, slots, record)

    def _plain_objects(self):
        names = self.model.get('face', {}).get('flex_descs', ())
        for name, option, runs in _plain_records(self.model):
            meshes = [self.model['meshes'][run] for run in runs]
            parts = self.geometry.triangles(meshes)
            used = np.unique(np.concatenate(parts))
            order = list(dict.fromkeys(mesh['slot'] for mesh in meshes))
            shapes = {}
            for i, morph in enumerate(self.geometry.morphs):
                if np.isin(morph['vertices'], used).any():
                    shape = names[morph['flex_desc']]
                    while shape in shapes:
                        shape += '_'
                    shapes[shape] = (shape, i, shape, '', 1.0)
            record = dict(matrix=np.eye(4), shapes=list(shapes.values()), keys=[], groups={})
            obj = self._object(name, used, self.geometry.welded(used), [(order.index(mesh['slot']), part)
                                                                      for mesh, part in zip(meshes, parts)],
                               [self._slot_material(slot) for slot in order], record)
            self.options[option] = obj

    def _others(self):
        """The objects, collections and texts that the nodes name."""
        recipe = self.recipe
        for name, record in recipe['objects'].items():
            empty = self.ids['Object', name] = bpy.data.objects.new(name, None)
            self.made.append(empty)
            self.collection.objects.link(empty)
            if 'display' in record:
                empty.empty_display_type, empty.empty_display_size = record['display']
        for name, record in recipe['objects'].items():
            empty = self.ids['Object', name]
            parent, kind, bone = record.get('parent', ('', '', ''))
            parent = self.ids.get(('Object', parent))
            if parent is not None and (kind != 'BONE' or bone in self.bones):
                empty.parent, empty.parent_type = parent, kind if kind in {'OBJECT', 'BONE'} else 'OBJECT'
                empty.parent_bone = bone
        self.context.view_layer.update()
        for name, record in recipe['objects'].items():
            self.ids['Object', name].matrix_world = Matrix(record['matrix'])
        for name, members in recipe['collections'].items():
            group = self.ids['Collection', name] = bpy.data.collections.new(name)
            self.made.append(group)
            self.collection.children.link(group)
            for member in members:
                if ('Object', member) in self.ids:
                    group.objects.link(self.ids['Object', member])
        for name, contents in recipe['texts'].items():
            text = self.ids['Text', name] = bpy.data.texts.new(name)
            self.made.append(text)
            text.from_string(self._renamed(contents))

    def _renamed(self, text):
        """The lines `object=vertex group` with the names that the objects got here."""
        for (kind, name), item in self.ids.items():
            if kind == 'Object' and item.name != name:
                text = re.sub(rf'(?m)^(\s*){re.escape(name)}(?=\s*=)', lambda found: found[1] + item.name, text)
        return text

    def _material_node(self, tree, record):
        props = record['props']
        name = (props.get('material') or {}).get('name')
        place = record['absolute']
        node = None
        if name and props.get('resource_id'):
            stem = f'mat_{props["resource_id"].replace("-", "")}'
            node = self.assets.node(tree, name, stem, place, props['resource_id'])
        if node is None:
            self.warnings.append(f'{record["name"]}: its material file is missing, so its textures are not linked')
            node = tree.nodes.new(_EYE if record['type'] == _EYE else _PBR)
            if name:
                node.material = self.assets.material(name)
        return node

    def _recipe_tree(self, tree):
        builder = TreeBuilder(self.recipe, self.ids, self._material_node, self.warnings, self.made)
        nodes = builder.build(tree, self.recipe['tree'])
        for node in nodes:
            if getattr(node, 'stereo_balance_groups', ''):
                node.stereo_balance_groups = self._renamed(node.stereo_balance_groups)
        return nodes[0]

    def _plain_tree(self, tree):
        """A tree for a model that says nothing of its nodes."""
        model = self.model
        output = tree.nodes.new('SourceIOKinoraModelOutputNode')
        output.location = 700, 0
        y = 0
        basenames = set()

        def link(node, name, into=output):
            tree.links.new(node.outputs[0], into.inputs[name])

        def geometry(obj):
            nonlocal y
            node = tree.nodes.new('SourceIOPropGeometryNode')
            node.obj, node.rig, node.location = obj, self.rig, (0, y)
            y -= 300
            name = re.sub(r'[^A-Za-z0-9_-]+', '_', obj.name).strip('_') or 'mesh'
            while name.casefold() in basenames:
                name += '_'
            basenames.add(name.casefold())
            node.basename = name
            return node

        for part in model['parts']:
            options = [(option['name'], self.options.get((part['name'], option['name']))) for option in part['options']]
            if len(options) == 1 and options[0][1] is not None:
                entry = tree.nodes.new('SourceIOModelEntryNode')
                entry.entry_name, entry.location = part['name'], (350, y)
                link(geometry(options[0][1]), 'Geometry', entry)
                link(entry, 'Models')
            elif any(obj is not None for _, obj in options):
                group = tree.nodes.new('SourceIOPropBodygroupNode')
                group.bodygroup_name, group.location = part['name'], (350, y)
                for _, obj in reversed(options):
                    node = geometry(obj) if obj is not None else tree.nodes.new('SourceIOPropBlankNode')
                    link(node, 'Choices', group)
                link(group, 'Bodygroups')
        nodes = {}
        for i, record in enumerate(model['materials']):
            node = self.assets.node(tree, record['name'], record.get('file'), (350, y))
            if node is not None:
                nodes[i] = node
                y -= 500
        first, *others = model['skins']
        for i in first:
            if i in nodes and not nodes[i].outputs[0].is_linked:
                link(nodes[i], 'Materials')
        if others and all(i in nodes for skin in model['skins'] for i in skin):
            for skin in reversed(model['skins']):
                family = tree.nodes.new('SourceIOKinoraSkinFamilyNode')
                family.location = 550, y
                y -= 120
                for i in reversed(skin):
                    link(nodes[i], 'Materials', family)
                link(family, 'Skin families')
        elif others:
            self.warnings.append('The skins were not imported: not every material has a node')
        for item in model['attachments']:
            matrix = np.array(item['matrix'])
            node = tree.nodes.new('SourceIOPropAttachmentNode')
            roll, pitch, yaw = Matrix(matrix[:, :3].tolist()).to_euler('XYZ')
            node.attachment_name, node.armature, node.bone = item['name'], self.rig, self.bones[item['bone']]
            node.position, node.rotation = (matrix[:, 3] / self.scale).tolist(), (pitch, yaw, roll)
            node.location = 0, y
            y -= 220
            link(node, 'Attachments')
        if model.get('vertex_groups'):
            node = tree.nodes.new('SourceIOKinoraVertexGroupsNode')
            node.location = 350, y
            for group in model['vertex_groups']:
                item = node.groups.add()
                item.name, item.use = group['name'], True
            link(node, 'Vertex groups')
        left = [what for what, there in (
            ('flex controllers and rules', model.get('face', {}).get('controllers')), ('eyeballs', model.get('eyeballs')),
            ('procedural bones', any(bone.get('procedural') for bone in model.get('bones', ()))),
            ('mouths', model.get('mouths')), ('the rig', self.path.with_suffix('.krig2').is_file())) if there]
        self.warnings.append('The file has no node tree of Blender, so a plain one was made'
                             + (f'; without {", ".join(left)}' if left else ''))
        return output

    def _remember_textures(self, output):
        """Tell the output which textures are still what their files have, so that they are not compressed twice."""
        materials = Materials(self.api, (), self.path.parent, self.writer, self.path.parent)
        resolve = self.api.GraphResolver()
        output.imported_textures = json.dumps({
            materials.texture_digest(resolve(node.inputs[label]), role): (str(path), self.writer.texture_fingerprint(path))
            for node, label, role, path in self.assets.links})

    def run(self):
        context = self.context
        if context.object is not None and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        self.collection = bpy.data.collections.new(self.model['name'])
        self.made.append(self.collection)
        context.scene.collection.children.link(self.collection)
        self.rig = _armature(context, self.model, self.bones, self.recipe or {}, self.scale, self.collection, self.made)
        tree = bpy.data.node_groups.new(self.recipe['tree_name'] if self.recipe else self.model['name'],
                                        self.api.MODEL_TREE_ID)
        self.made.append(tree)
        if self.recipe:
            if self.rig is not None and self.recipe.get('rig'):
                self.ids['Object', self.recipe['rig']['name']] = self.rig
            self._recipe_objects()
            self._others()
            output = self._recipe_tree(tree)
        else:
            self._plain_objects()
            output = self._plain_tree(tree)
        self._remember_textures(output)
        identity = self.model['id']
        taken = any(node.bl_idname == output.bl_idname and node != output and node.model_id == identity
                    for other in bpy.data.node_groups if self.api.is_model_tree(other) for node in other.nodes)
        # A model of SFM, or a second copy in this file, becomes a model of its own.
        if identity.startswith('kinora:') and not taken:
            output.model_id = identity
            output.model_path = shorten(self.path)
        scale = self.scale / output.export_scale
        if abs(scale - unit_scale(context.scene)) > 1e-6 * scale:
            self.warnings.append('The model was exported with another unit scale: set the Unit Scale of the scene to '
                                 f'{scale * 0.0254:.6g} (Metric) before you export it again')
        for obj in context.selected_objects:
            obj.select_set(False)
        context.view_layer.objects.active = self.rig or next(iter(self.collection.all_objects), None)
        return tree


def import_model(api, path, context, warnings):
    """Import the model at `path`; what could not be restored is added to the list `warnings`. Returns its tree."""
    from .export import _open_writer

    models_folder.cache_clear()
    importer = _Importer(api, _open_writer(api), Path(path).absolute(), context, warnings)
    try:
        return importer.run()
    except BaseException:
        bpy.data.batch_remove(importer.made)
        raise
