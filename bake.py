"""The Principled BSDF of a Blender material as numbers and baked textures for Kinora's PBR shader."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import bpy
import numpy as np


# Input of the Principled BSDF, Kinora parameter, texture role. Occlusion is baked from the shape of the mesh.
BAKE_MAPS = (
    ('Base Color', 'base_color', 'color'),
    ('Metallic', 'metallic', 'channel'),
    ('Roughness', 'roughness', 'channel'),
    ('Normal', 'normal', 'normal'),
    ('Occlusion', 'occlusion', 'channel'),
    ('Alpha', 'alpha', 'channel'),
    ('Emission Color', 'emission_color', 'color'),
    ('Diffuse Roughness', 'diffuse_roughness', 'channel'),
    ('Subsurface Weight', 'subsurface_weight', 'channel'),
    ('Specular IOR Level', 'specular_ior_level', 'channel'),
    ('Specular Tint', 'specular_tint', 'color'),
    ('Anisotropic', 'anisotropic', 'channel'),
    ('Anisotropic Rotation', 'anisotropic_rotation', 'channel'),
    ('Transmission Weight', 'transmission_weight', 'channel'),
    ('Coat Weight', 'coat_weight', 'channel'),
    ('Coat Roughness', 'coat_roughness', 'channel'),
    ('Coat Tint', 'coat_tint', 'color'),
    ('Coat Normal', 'coat_normal', 'normal'),
    ('Sheen Weight', 'sheen_weight', 'channel'),
    ('Sheen Roughness', 'sheen_roughness', 'channel'),
    ('Sheen Tint', 'sheen_tint', 'color'),
    ('Thin Film Thickness', 'thin_film_thickness', 'channel'),
)
# Kinora has only a number for these.
NUMBERS = (
    ('IOR', 'ior'),
    ('Subsurface Radius', 'subsurface_radius'),
    ('Subsurface Scale', 'subsurface_scale'),
    ('Subsurface IOR', 'subsurface_ior'),
    ('Subsurface Anisotropy', 'subsurface_anisotropy'),
    ('Coat IOR', 'coat_ior'),
    ('Thin Film IOR', 'thin_film_ior'),
)
# The inputs of a layer count only while this one is above 0.
_LAYERS = {'Subsurface ': 'Subsurface Weight', 'Coat ': 'Coat Weight', 'Sheen ': 'Sheen Weight',
           'Thin Film ': 'Thin Film Thickness', 'Anisotropic ': 'Anisotropic'}
_FILM = 1000.0  # Nanometres that white stands for in Kinora's map of the film.
_GLOW = 10.0  # Emission strength that white stands for when nodes drive the strength.
_VERSION = 2  # Raise it when the same inputs give other pixels.
# Properties that do not change what is computed. Those of a node itself: its sockets are read apart.
_COSMETIC = {'rna_type', 'execution_time', 'node_warnings', 'panels'}
_NODE_COSMETIC = _COSMETIC | {
    'location', 'location_absolute', 'width', 'width_hidden', 'height', 'dimensions', 'select', 'color',
    'use_custom_color', 'label', 'parent', 'hide', 'inputs', 'outputs', 'internal_links', 'warning_propagation',
    'color_tag', 'is_active_output'}


@dataclass(frozen=True, eq=False)
class BakedMap:
    material: object
    label: str
    role: str
    size: int


def _origin(socket):
    """The output that feeds an input, through reroutes, or None."""
    while socket.is_linked and not socket.links[0].is_muted:
        output = socket.links[0].from_socket
        if output.node.bl_idname != 'NodeReroute':
            return output
        socket = output.node.inputs[0]
    return None


def constant(socket):
    """The number or color of an input, or None if nodes drive it."""
    output = _origin(socket)
    if output is not None and output.node.bl_idname not in {'ShaderNodeValue', 'ShaderNodeRGB'}:
        return None
    value = (socket if output is None else output).default_value
    if not hasattr(value, '__len__'):
        # A color that drives a grey input counts by its brightness, and the other way round.
        return (float(value),) * 3 if socket.type == 'RGBA' else float(value)
    if socket.type == 'VALUE':
        return float(np.dot(value[:3], (0.2126, 0.7152, 0.0722)))
    return tuple(value)[:3]


def principled(material):
    """The Principled BSDF that is the whole surface of a material."""
    output = material.node_tree and material.node_tree.get_output_node('CYCLES')
    source = _origin(output.inputs['Surface']) if output else None
    if source is None or source.node.bl_idname != 'ShaderNodeBsdfPrincipled':
        raise ValueError(f'{material.name}: the Surface of its Material Output must be a Principled BSDF')
    return source.node


def is_used(shader, label):
    """Whether an input counts: it exists in this Blender, and its layer is above 0."""
    if label not in shader.inputs:
        return False
    weight = next((weight for prefix, weight in _LAYERS.items() if label.startswith(prefix) and label != weight), None)
    if label in {'Normal', 'Coat Normal'} and _origin(shader.inputs[label]) is None:
        return False
    if label == 'Emission Color' and constant(shader.inputs['Emission Strength']) == 0:
        return False
    return weight is None or weight not in shader.inputs or constant(shader.inputs[weight]) != 0


def is_driven(shader, label):
    """Whether an input needs a map."""
    if label == 'Occlusion':
        return True
    if not is_used(shader, label):
        return False
    if label == 'Emission Color' and constant(shader.inputs['Emission Strength']) is None:
        return True
    return label in {'Normal', 'Coat Normal'} or constant(shader.inputs[label]) is None


def parameters(material, sizes, metres):
    """The numbers of a material and its maps to bake. ``sizes``: Kinora parameter to the resolution of its map, for
    the maps that are wanted."""
    shader = principled(material)
    params, maps = {}, []
    for label, field, role in BAKE_MAPS:
        if is_driven(shader, label):
            if field in sizes:
                maps.append((field, role, BakedMap(material, label, role, sizes[field])))
                continue
        if label != 'Occlusion' and role != 'normal' and is_used(shader, label):
            socket = shader.inputs[label]
            value = constant(socket)
            if value is None:
                value = socket.default_value if role == 'channel' else tuple(socket.default_value)[:3]
            params[field] = value
    for label, field in NUMBERS:
        if is_used(shader, label):
            socket = shader.inputs[label]
            value = constant(socket)
            if value is None:
                value = tuple(socket.default_value) if socket.type == 'VECTOR' else socket.default_value
            params[field] = value * metres if field == 'subsurface_scale' else value
    strength = constant(shader.inputs['Emission Strength'])
    if strength is None:
        baked = any(field == 'emission_color' for field, _, _ in maps)
        strength = _GLOW if baked else shader.inputs['Emission Strength'].default_value
    params['emission_strength'] = strength
    alpha = constant(shader.inputs['Alpha'])
    params['alpha_mode'] = ('opaque' if alpha is not None and alpha >= 1 else
                            'blend' if material.surface_render_method == 'BLENDED' else 'mask')
    params['double_sided'] = not material.use_backface_culling
    params['normal_convention'] = 'opengl'
    return params, maps


class _Digest:
    """What a bake depends on, read without baking."""

    def __init__(self):
        self.hash = sha256()
        self.seen = set()

    def add(self, *values):
        self.hash.update(repr(values).encode())

    def struct(self, item):
        skipped = _NODE_COSMETIC if isinstance(item, bpy.types.Node) else _COSMETIC
        for prop in item.bl_rna.properties:
            name = prop.identifier
            if name in skipped or name.startswith(('show_', 'bl_', 'ui_')):
                continue
            value = getattr(item, name)
            if prop.type == 'POINTER':
                self.add(name, value is None)
                if value is not None:
                    self.block(value) if isinstance(value, bpy.types.ID) else self.struct(value)
            elif prop.type == 'COLLECTION':
                self.add(name, len(value))
                for child in value:
                    self.struct(child)
            else:
                self.add(name, tuple(value) if getattr(prop, 'is_array', False) else value)

    def block(self, item):
        if item.as_pointer() in self.seen:
            self.add(item.name_full)
            return
        self.seen.add(item.as_pointer())
        self.add(type(item).__name__)
        if isinstance(item, bpy.types.NodeTree):
            self.tree(item)
        elif isinstance(item, bpy.types.Image):
            self.image(item)
        else:
            self.add(item.name_full)
            if isinstance(item, bpy.types.Object):
                self.add(*map(tuple, item.matrix_world))

    def tree(self, tree):
        for node in tree.nodes:
            self.add(node.bl_idname, node.name)
            self.struct(node)
            for socket in (*node.inputs, *node.outputs):
                value = getattr(socket, 'default_value', None)
                if isinstance(value, bpy.types.ID):
                    self.block(value)
                else:
                    self.add(socket.identifier, tuple(value) if hasattr(value, '__len__') and not isinstance(value, str)
                             else value)
        for link in tree.links:
            self.add(link.from_node.name, link.from_socket.identifier, link.to_node.name, link.to_socket.identifier,
                     link.is_muted)

    def image(self, image):
        self.add(image.source, image.colorspace_settings.name, image.alpha_mode, tuple(image.size))
        path = Path(bpy.path.abspath(image.filepath, library=image.library))
        if image.is_dirty or image.source not in {'FILE', 'TILED', 'SEQUENCE', 'MOVIE'}:
            pixels = np.empty(len(image.pixels), dtype=np.float32)
            image.pixels.foreach_get(pixels)
            self.hash.update(pixels)
        elif image.packed_files:
            for packed in image.packed_files:
                self.hash.update(packed.packed_file.data)
        elif path.is_file():
            with path.open('rb') as stream:
                self.hash.update(file_digest(stream, 'sha256').digest())
        else:
            self.add(str(path))

    def object(self, obj):
        self.add(*map(tuple, obj.matrix_world))
        data = obj.data
        if not isinstance(data, bpy.types.Mesh):
            self.struct(data)
            return
        self.add(data.uv_layers.active_index, next((i for i, uv in enumerate(data.uv_layers) if uv.active_render), 0))
        for attribute in data.attributes:
            if attribute.name.startswith('.') and attribute.name not in {'.corner_vert', '.edge_verts'}:
                continue  # Selections and other states of the editor.
            field = next((name for name in ('vector', 'color', 'value') if attribute.data and
                          name in attribute.data[0].bl_rna.properties), None)
            if field is None:
                continue
            prop = attribute.data[0].bl_rna.properties[field]
            if prop.type not in {'FLOAT', 'INT', 'BOOLEAN'}:
                continue
            values = np.empty(len(attribute.data) * max(prop.array_length, 1),
                              dtype={'FLOAT': np.float32, 'INT': np.int32, 'BOOLEAN': bool}[prop.type])
            attribute.data.foreach_get(field, values)
            self.add(attribute.name, attribute.domain)
            self.hash.update(values)
        for modifier in obj.modifiers:
            if modifier.type != 'ARMATURE' and modifier.show_viewport:
                self.struct(modifier)
                if modifier.type == 'NODES' and not hasattr(modifier, 'properties'):  # Blender before 5.2
                    self.add([(key, str(value)) for key, value in modifier.items()])


def _fill(pixels):
    """Spread the colors of the baked texels over the empty ones, so that no edge of a UV island shows."""
    if not pixels[..., 3].any():
        return None
    pixels[..., :3] *= pixels[..., 3:]
    levels = [pixels]
    while len(levels[-1]) > 1:
        half = len(levels[-1]) // 2
        levels.append(levels[-1].reshape(half, 2, half, 2, 4).mean(axis=(1, 3)))
    filled = levels.pop()
    filled = filled[..., :3] / filled[..., 3:]
    while levels:
        level = levels.pop()
        weight = level[..., 3:]
        filled = np.where(weight > 0, level[..., :3] / np.where(weight > 0, weight, 1),
                          filled.repeat(2, axis=0).repeat(2, axis=1))
    return filled


def _tiles(coords):
    """The whole steps that bring all of the UVs onto the texture, which repeats; the texture itself comes last."""
    low = np.floor(coords.min(axis=1) + 1e-4).astype(int)
    high = np.maximum(np.ceil(coords.max(axis=1) - 1e-4).astype(int) - 1, low)
    found = {(0, 0)}
    for (u0, v0), (u1, v1) in np.unique(np.stack((low, high), axis=1), axis=0):
        # A long row of tiles shows the same texture again and again.
        found.update((u, v) for u in range(u0, min(u1, u0 + 2) + 1) for v in range(v0, min(v1, v0 + 2) + 1))
    return sorted(found, key=lambda tile: -(abs(tile[0]) + abs(tile[1])))[-9:]


class Baker:
    def __init__(self, source):
        """``source``: the linked parts of the model, which tell the meshes that a material is on."""
        self.source = source
        self._digests = {}

    def _objects(self, material):
        objects = {}
        for geometry in self.source.geometries if self.source is not None else ():
            item = geometry.source
            for obj in item.all_objects if isinstance(item, bpy.types.Collection) else (item,):
                if obj.type in {'MESH', 'CURVE'}:
                    objects[obj.name_full] = obj
        # A material of another skin is on no mesh: it is baked on the faces of the one that it takes the place of.
        names = {material.name.casefold()}
        used = {slot.material.name.casefold() for obj in objects.values() for slot in obj.material_slots
                if slot.material is not None}
        if not names & used and self.source is not None and self.source.skinfamilies:
            first, *others = self.source.skinfamilies
            names = {base.casefold() for family in others for base, name in zip(first.materials, family.materials)
                     if name.casefold() == material.name.casefold()}
        found = []
        for _, obj in sorted(objects.items()):
            slots = {i for i, slot in enumerate(obj.material_slots)
                     if slot.material is not None and slot.material.name.casefold() in names}
            if slots:
                found.append((obj, slots))
        if not found:
            raise ValueError(f'{material.name}: no exported mesh uses this material, so it cannot be baked')
        return found

    def digest(self, item):
        """What the pixels of a map depend on."""
        if item.material not in self._digests:
            digest = _Digest()
            digest.add(_VERSION, bpy.app.version)
            digest.tree(item.material.node_tree)
            for obj, slots in self._objects(item.material):
                digest.add(sorted(slots))
                digest.object(obj)
            self._digests[item.material] = digest.hash.hexdigest()
        return f'{self._digests[item.material]} {item.label} {item.size}'

    @contextmanager
    def session(self, maps):
        session = _Session(self, maps)
        try:
            yield session
        finally:
            session.close()


class _Session:
    """The bakes of one material. Blender's own data is not touched: copies are baked in a scene of their own."""

    def __init__(self, baker, maps):
        self.baker = baker
        self.maps = maps
        self.results = {}
        self.scene = None
        self.material = None
        self.blank = None
        self.objects = []
        self.data = []

    def pixels(self, item):
        """The baked map, bottom row first: H×W for a channel, H×W×3 of stored values otherwise."""
        if item not in self.results:
            if self.scene is None:
                self._prepare(item.material)
            batch = [item]
            if item.role == 'channel' and item.label != 'Occlusion':  # Three grey maps fit into one bake.
                batch += [other for other in self.maps if other is not item and other.role == 'channel'
                          and other.label != 'Occlusion' and other.size == item.size
                          and other not in self.results][:2]
            baked = self._bake(batch)
            if item.role == 'channel':
                for channel, other in enumerate(batch):
                    self.results[other] = baked[..., channel] / (_FILM if other.label == 'Thin Film Thickness' else 1)
            elif item.role == 'color':
                baked = np.clip(baked, 0, 1)
                self.results[item] = np.where(baked <= 0.0031308, baked * 12.92, 1.055 * baked ** (1 / 2.4) - 0.055)
            else:
                self.results[item] = baked
        return self.results.pop(item)

    def _prepare(self, material):
        self.scene = bpy.data.scenes.new('Kinora bake')
        try:
            self.scene.render.engine = 'CYCLES'
        except TypeError as exc:
            raise ValueError('Enable the Cycles Render Engine add-on to bake materials') from exc
        self.scene.cycles.device = 'GPU'  # Cycles uses the CPU itself when the preferences enable no GPU.
        self.material = material.copy()
        self._separate_alpha(self.material.node_tree)
        # Faces of other materials bake into a picture of their own, which is thrown away.
        self.blank = bpy.data.materials.new('Kinora bake')
        if self.blank.node_tree is None:  # Blender before 5.0
            self.blank.use_nodes = True
        picture = bpy.data.images.new('Kinora bake', 1, 1)
        self.data.append((bpy.data.images, picture))
        node = self.blank.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = picture
        self.blank.node_tree.nodes.active = node
        for obj, slots in self.baker._objects(material):
            self._add(obj, slots)

    def _separate_alpha(self, tree):
        """Blender multiplies the color of an image by its alpha unless the Alpha output is in use, which it no longer
        is while another input is baked: tell the images so. Returns whether the tree has such an image."""
        found = False
        for node in tree.nodes:
            if node.bl_idname == 'ShaderNodeGroup' and node.node_tree is not None:
                group = node.node_tree.copy()
                self.data.append((bpy.data.node_groups, group))
                if self._separate_alpha(group):
                    node.node_tree = group
                    found = True
            elif (node.bl_idname == 'ShaderNodeTexImage' and node.image is not None
                  and node.image.alpha_mode == 'STRAIGHT' and node.outputs['Alpha'].is_linked):
                node.image = self._packed(node.image)
                found = True
        return found

    def _packed(self, image):
        if image.is_dirty or image.source == 'GENERATED':  # A copy would lose the pixels that are not saved.
            copy = bpy.data.images.new('Kinora bake', *image.size, alpha=True, float_buffer=image.is_float)
            copy.colorspace_settings.name = image.colorspace_settings.name
            copy.alpha_mode = 'CHANNEL_PACKED'
            pixels = np.empty(len(image.pixels), dtype=np.float32)
            image.pixels.foreach_get(pixels)
            copy.pixels.foreach_set(pixels)
            copy.update()
        else:
            copy = image.copy()
            copy.alpha_mode = 'CHANNEL_PACKED'
        self.data.append((bpy.data.images, copy))
        return copy

    def _add(self, obj, slots):
        clone = obj.copy()
        self.data.append((bpy.data.objects, clone))
        for modifier in clone.modifiers:
            if modifier.type == 'ARMATURE':  # The mesh is exported at rest.
                modifier.show_viewport = False
        scene = bpy.context.scene
        scene.collection.objects.link(clone)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        mesh = bpy.data.meshes.new_from_object(clone.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                               depsgraph=depsgraph)
        self.data.append((bpy.data.meshes, mesh))
        scene.collection.objects.unlink(clone)
        layer = mesh.uv_layers.active
        if layer is None:
            raise ValueError(f'{obj.name}: baking needs a UV map')
        indices = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get('material_index', indices)
        mesh.materials.clear()
        for i in range(max(len(obj.material_slots), 1)):
            mesh.materials.append(self.material if i in slots else self.blank)
        mesh.polygons.foreach_set('material_index', indices)
        coords = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        layer.data.foreach_get('uv', coords)
        mesh.calc_loop_triangles()
        triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get('loops', triangles)
        owners = np.empty(len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get('material_index', owners)
        corners = coords.reshape(-1, 2)[triangles.reshape(-1, 3)[np.isin(owners, list(slots))]]
        if not len(corners):
            return
        baked = bpy.data.objects.new('Kinora bake', mesh)
        self.data.append((bpy.data.objects, baked))
        baked.matrix_world = obj.matrix_world
        self.scene.collection.objects.link(baked)
        tiles = _tiles(corners)
        target = layer.name
        if tiles != [(0, 0)]:
            # The shader keeps reading the real UVs; only the place on the picture is moved.
            render = next(uv.name for uv in mesh.uv_layers if uv.active_render)
            moved = mesh.uv_layers.new(name='Kinora bake', do_init=False)
            if moved is None:
                raise ValueError(f'{obj.name}: remove a UV map; baking UVs outside of 0 to 1 needs a free one')
            target = moved.name
            mesh.uv_layers[render].active_render = True
        self.objects.append((baked, target, coords, tiles))

    def _bake(self, batch):
        size = batch[0].size
        label = batch[0].label
        tree = self.material.node_tree
        nodes, links = tree.nodes, tree.links
        shader = principled(self.material)
        output = tree.get_output_node('CYCLES')
        surface = output.inputs['Surface'].links[0].from_socket
        image = bpy.data.images.new('Kinora bake', size, size, alpha=True, float_buffer=True, is_data=True)
        image.generated_color = (0, 0, 0, 0)
        added = [target := nodes.new('ShaderNodeTexImage')]
        target.image = image
        nodes.active = target

        def wire(name, socket):
            source = _origin(shader.inputs[name])
            if source is not None:
                links.new(source, socket)
            else:
                value = shader.inputs[name].default_value
                socket.default_value = value if hasattr(value, '__len__') == hasattr(socket.default_value, '__len__') \
                    else (value, value, value, 1)

        try:
            if batch[0].role == 'normal' or label == 'Occlusion':
                kind = 'AO' if label == 'Occlusion' else 'NORMAL'
                added.append(node := nodes.new('ShaderNodeBsdfDiffuse'))
                if kind == 'NORMAL':
                    wire(label, node.inputs['Normal'])
            else:
                kind = 'EMIT'
                added.append(node := nodes.new('ShaderNodeEmission'))
                if batch[0].role == 'channel':
                    added.append(combine := nodes.new('ShaderNodeCombineColor'))
                    for i, item in enumerate(batch):
                        wire(item.label, combine.inputs[i])
                    links.new(combine.outputs[0], node.inputs['Color'])
                else:
                    wire(label, node.inputs['Color'])
                    if label == 'Emission Color' and constant(shader.inputs['Emission Strength']) is None:
                        added.append(scale := nodes.new('ShaderNodeMath'))
                        scale.operation = 'DIVIDE'
                        wire('Emission Strength', scale.inputs[0])
                        scale.inputs[1].default_value = _GLOW
                        links.new(scale.outputs[0], node.inputs['Strength'])
            links.new(node.outputs[0], output.inputs['Surface'])
            # An odd number, as samples of a normal that are turned round would cancel the others out. A texel of a
            # small texture covers more of the source images.
            self.scene.cycles.samples = 32 if kind == 'AO' else 17 if size <= 2048 else 5
            for obj, target_uv, coords, tiles in self.objects:
                for tile in tiles:
                    layer = obj.data.uv_layers[target_uv]
                    obj.data.uv_layers.active = layer
                    if len(tiles) > 1:
                        layer.data.foreach_set('uv', (coords.reshape(-1, 2) - tile).astype(np.float32).ravel())
                        obj.data.update()
                    with bpy.context.temp_override(scene=self.scene, view_layer=self.scene.view_layers[0], object=obj,
                                                   active_object=obj, selected_objects=[obj],
                                                   selected_editable_objects=[obj]):
                        bpy.ops.object.bake(type=kind, margin=0, use_clear=False, uv_layer=target_uv,
                                            normal_space='TANGENT', target='IMAGE_TEXTURES')
            pixels = np.empty(size * size * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
        except RuntimeError as exc:
            raise ValueError(f'{batch[0].material.name}: Blender could not bake {label}: {exc}') from exc
        finally:
            links.new(surface, output.inputs['Surface'])
            for node in added:
                nodes.remove(node)
            bpy.data.images.remove(image)
        pixels = pixels.reshape(size, size, 4)
        if kind == 'NORMAL':
            # Cycles turns the normal round on a fold, where the smooth normal points away from the face.
            covered = pixels[..., 3] > 0
            normals = pixels[covered, :3] * 2 - 1
            normals[normals[:, 2] < 0] *= -1
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
            pixels[covered, :3] = normals * 0.5 + 0.5
        filled = _fill(pixels)
        if filled is None:
            raise ValueError(f'{batch[0].material.name}: no faces with this material lie on its texture')
        return filled

    def close(self):
        if self.scene is not None:
            bpy.data.scenes.remove(self.scene)
        for material in (self.material, self.blank):
            if material is not None:
                bpy.data.materials.remove(material)
        for blocks, item in reversed(self.data):
            blocks.remove(item)
