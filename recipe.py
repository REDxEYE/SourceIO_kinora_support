"""What a model was made from, kept in its .kmodel2 for the importer: the node tree, and what Kinora has no place for."""

from base64 import b64decode, b64encode
import json
import re
from uuid import uuid4
from zlib import compress, decompress

import bpy
import numpy as np


VERSION = 1
MATERIAL_NODES = {'SourceIOKinoraPbrMaterialNode', 'SourceIOKinoraBakedMaterialNode', 'SourceIOKinoraEyeMaterialNode'}
_GROUP_NODES = {'SourceIOFlexGroupNode', 'SourceIOKinoraDriverGroupNode'}
_BASE = ('name', 'label', 'width', 'hide', 'mute', 'use_custom_color', 'color')
# Previews and drivers act on the scene when they are set, and the rest belongs to one file.
_SKIPPED = {'rna_type', 'node_tree', 'live_preview', 'use_drivers', 'driver_state', 'driver_error', 'driver_object',
            'model_id', 'model_path', 'imported_textures', 'is_active_output'}


def pack(array):
    return b64encode(compress(np.ascontiguousarray(array).tobytes())).decode()


def unpack(text, dtype):
    return np.frombuffer(decompress(b64decode(text)), dtype=dtype)


def _starts(ids):
    """A bit for each of the sorted `ids`: whether it is another than the one before it."""
    return pack(np.packbits(np.diff(ids, prepend=-1) != 0))


def groups_of(text, count):
    """The number of the run that each of `count` items is in, from the text of `_starts`."""
    return np.cumsum(np.unpackbits(unpack(text, np.uint8), count=count).astype(np.int64)) - 1


def mesh_record(mesh, start, ids, blocks, key):
    """How to put a mesh of the model together again. `ids`: the source vertex of each exported vertex. `blocks`: for
    each run of triangles, the material slot of the object and the places of its triangles in `mesh`."""
    obj = bpy.data.objects[mesh.name]
    record = dict(object=mesh.name, geometry=key, start=start, vertices=len(ids), split=_starts(ids),
                  matrix=np.asarray(mesh.matrix_world).tolist(), parent_type=mesh.parent_type,
                  parent_bone=mesh.parent_bone, slots=[name or '' for name in mesh.materials[:-1]],
                  runs=[(int(slot), len(faces)) for slot, faces in blocks], shapes=[], groups={}, keys=[])
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    blender_mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    try:
        if blender_mesh.uv_layers.active is not None:
            record['uv'] = blender_mesh.uv_layers.active.name
        corners = np.empty(len(blender_mesh.polygons), dtype=np.int32)
        blender_mesh.polygons.foreach_get('loop_total', corners)
        first = np.empty(len(corners), dtype=np.int32)
        blender_mesh.polygons.foreach_get('loop_start', first)
        points = np.empty(len(blender_mesh.loops), dtype=np.int32)
        blender_mesh.loops.foreach_get('vertex_index', points)
    finally:
        evaluated.to_mesh_clear()
    polygons = np.repeat(np.arange(len(corners)), corners - 2)
    if len(polygons) == len(mesh.faces):
        order = np.concatenate([polygons[faces] for _, faces in blocks])
        record['polygons'] = _starts(order)
        # Blender cuts a polygon of more than 4 corners into other triangles when it starts at another corner.
        order = order[np.diff(order, prepend=-1) != 0]
        leads = points[first[order[corners[order] > 4]]]
        record['leads'] = pack(np.searchsorted(np.unique(ids), leads).astype(np.int32))
    if obj.type == 'MESH' and obj.data.shape_keys is not None:
        basis, *keys = obj.data.shape_keys.key_blocks
        record['basis'] = basis.name
        record['keys'] = [(key.name, key.slider_min, key.slider_max, key.value) for key in keys if not key.mute]
    return record


def _object_record(obj):
    """An object that a node names, and that is no part of the model: it comes back as an empty."""
    record = dict(matrix=[list(row) for row in obj.matrix_world])
    if obj.parent is not None:
        record['parent'] = (obj.parent.name, obj.parent_type, obj.parent_bone)
    if obj.type == 'EMPTY':
        record['display'] = (obj.empty_display_type, obj.empty_display_size)
    return record


class _TreeReader:
    def __init__(self):
        self.objects, self.collections, self.texts, self.trees = {}, {}, {}, {}

    def _value(self, prop, value):
        if prop.type == 'COLLECTION':
            return [self.properties(item) for item in value]
        if prop.type == 'ENUM':
            return sorted(value) if prop.is_enum_flag else value
        if prop.type != 'POINTER':
            return list(value) if getattr(prop, 'is_array', False) else value
        if value is None:
            return None
        if isinstance(value, bpy.types.Object):
            self.objects[value.name] = value
        elif isinstance(value, bpy.types.Collection):
            self.collections[value.name] = [obj.name for obj in value.all_objects]
        elif isinstance(value, bpy.types.Text):
            self.texts[value.name] = value.as_string()
        elif isinstance(value, bpy.types.PropertyGroup):
            return self.properties(value)
        elif not isinstance(value, bpy.types.Material):
            raise TypeError
        return {'id': type(value).__name__, 'name': value.name}

    def properties(self, item, without=()):
        result = {}
        for prop in item.bl_rna.properties:
            name = prop.identifier
            if name in without or name in _SKIPPED or prop.is_skip_save or (
                    prop.is_readonly and prop.type != 'COLLECTION'):
                continue
            try:
                result[name] = self._value(prop, getattr(item, name))
            except TypeError:
                pass  # An image or other data that the importer makes itself, or that no node of a model needs.
        return result

    def tree(self, nodes):
        """The `nodes` of one tree and the links between them."""
        nodes = list(nodes)
        places = {node: i for i, node in enumerate(nodes)}
        base = set(bpy.types.Node.bl_rna.properties.keys())
        records, links = [], []
        for node in nodes:
            finished = node.bl_idname in MATERIAL_NODES
            record = dict(type=node.bl_idname, location=list(node.location), absolute=list(node.location_absolute), props=self.properties(node, base),
                          **{name: list(value) if name == 'color' else value
                             for name in _BASE for value in (getattr(node, name),)})
            if node.parent is not None and node.parent in places:
                record['frame'] = places[node.parent]
            else:
                record['location'] = list(node.location_absolute)
            if uid := node.get('sourceio_node_id'):
                record['uid'] = uid
            if node.bl_idname in _GROUP_NODES and node.node_tree is not None:
                record['tree'] = node.node_tree.name
                if node.node_tree.name not in self.trees:
                    self.trees[node.node_tree.name] = None
                    self.trees[node.node_tree.name] = self.tree(node.node_tree.nodes)
            record['inputs'] = [] if finished else [self._socket(socket) for socket in node.inputs]
            records.append(record)
            if finished:
                # Its .kmat2 has the rest, so that a change of a material leaves the model file alone.
                record['props'] = {name: record['props'][name] for name in ('material', 'resource_id')}
                continue
            for place, socket in enumerate(node.inputs):
                for link in sorted(socket.links, key=lambda link: link.multi_input_sort_id, reverse=True):
                    if link.from_node in places:
                        sockets = list(link.from_node.outputs)
                        links.append((places[link.from_node], sockets.index(link.from_socket), places[node], place))
        return dict(nodes=records, links=links)

    @staticmethod
    def _socket(socket):
        value = getattr(socket, 'default_value', None)
        if hasattr(value, '__len__') and not isinstance(value, str):
            value = list(value)
        return dict(name=socket.name, type=socket.bl_idname, hide=socket.hide,
                    **({'value': value} if isinstance(value, (bool, int, float, str, list)) else {}))


def _tree_nodes(output):
    """The nodes that the model is made from, with their frames; nothing before a material node."""
    found, todo = {}, [output]
    while todo:
        node = todo.pop()
        if node in found:
            continue
        found[node] = None
        if node.parent is not None:
            todo.append(node.parent)
        if node.bl_idname not in MATERIAL_NODES:
            todo.extend(link.from_node for socket in node.inputs for link in socket.links)
    return found


def encode_recipe(output, source, scale, layout, skeleton, split):
    """The recipe of a model as bytes. `layout`: its mesh records. `split`: its UDIM material parts by resource ID."""
    rig = skeleton.rig
    reader = _TreeReader()
    tree = reader.tree(_tree_nodes(output))
    for record in tree['nodes']:
        if parts := split.get(record['props'].get('resource_id')):
            record['parts'] = parts
    made = {record['object'] for record in layout}
    data = dict(version=VERSION, scale=scale, tree=tree, tree_name=output.id_data.name, trees=reader.trees,
                texts=reader.texts, meshes=layout, collections=reader.collections)
    if rig is not None:
        obj = bpy.data.objects[rig.name]
        made.add(rig.name)
        data['rig'] = dict(name=obj.name, data=obj.data.name, matrix=np.asarray(rig.matrix_world).tolist(),
                           display=obj.data.display_type, in_front=obj.show_in_front,
                           bones={bone.name: (obj.data.bones[bone.name].length, obj.data.bones[bone.name].use_deform)
                                  for bone in rig.bones})
        if skeleton.y_tip:
            data['rig']['y_tip'] = sorted(skeleton.y_tip)
        if skeleton.bone_names:
            data['rig']['bone_names'] = skeleton.bone_names
    for geometry in source.geometries:
        if isinstance(geometry.source, bpy.types.Collection):
            reader.collections.setdefault(geometry.source.name, [obj.name for obj in geometry.source.all_objects])
    data['objects'] = {name: _object_record(obj) for name, obj in reader.objects.items() if name not in made}
    return json.dumps(data, separators=(',', ':'), ensure_ascii=False).encode()


def decode_recipe(data):
    """The recipe of a file, or None without one that this version reads."""
    if data is None:
        return None
    try:
        text = data.decode()
        recipe = json.loads(text)
    except ValueError:
        return None
    if not isinstance(recipe, dict) or recipe.get('version') != VERSION:
        return None
    # Flex rules find their collector by an ID that only one collector of a .blend file may have.
    for identity in set(re.findall(r'"group_id":"([0-9a-f]{32})"', text)):
        text = text.replace(identity, uuid4().hex)
    return json.loads(text)


class TreeBuilder:
    """Makes the nodes of a recipe again. `ids`: the type and saved name of each datablock to the new one."""

    def __init__(self, recipe, ids, material_node, warnings, made):
        self.recipe = recipe
        self.ids = ids
        self.material_node = material_node
        self.warnings = warnings
        self.made = made

    def _set(self, item, name, value):
        prop = item.bl_rna.properties.get(name)
        if prop is None:
            return
        if prop.type == 'COLLECTION':
            collection = getattr(item, name)
            collection.clear()
            for values in value:
                self._fill(collection.add(), values)
            return
        if isinstance(value, dict):
            if 'id' not in value:
                self._fill(getattr(item, name), value)
                return
            value = self.ids.get((value['id'], value['name']))
        elif prop.type == 'ENUM' and prop.is_enum_flag:
            value = set(value)
        current = getattr(item, name)
        if (tuple(current) if isinstance(value, list) else current) != (tuple(value) if isinstance(value, list) else value):
            setattr(item, name, value)

    def _fill(self, item, values):
        # Some properties fill others when they are set, so the values are set until they stay.
        for _ in range(2):
            for name, value in values.items():
                try:
                    self._set(item, name, value)
                except (TypeError, ValueError, AttributeError) as exc:
                    self.warnings.append(f'{getattr(item, "name", item)}: {name} was not restored ({exc})')

    def _node(self, tree, record):
        if record['type'] in MATERIAL_NODES:
            node = self.material_node(tree, record)
        else:
            node = tree.nodes.new(record['type'])
            if node.bl_idname in _GROUP_NODES and node.node_tree is not None:
                self.made.append(node.node_tree)
            self._fill(node, record['props'])
        for name in _BASE:
            setattr(node, name, record[name])
        if 'uid' in record:
            node['sourceio_node_id'] = record['uid']
        return node

    def _parts(self, tree, record):
        x, y = record['absolute']
        for row, (name, resource_id) in enumerate(record['parts']):
            yield self._node(tree, dict(
                record, name=name, absolute=(x, y - 700 * row),
                props=dict(material=dict(id='Material', name=name), resource_id=resource_id)))

    def _sockets(self, node, records):
        """The inputs of the node for those of its record. The same name can be there more than once."""
        left = list(node.inputs)
        result = []
        for record in records:
            socket = next((socket for socket in left if socket.name == record['name']), None)
            if socket is None:
                if not hasattr(bpy.types, record['type']):
                    result.append(None)
                    continue
                socket = node.inputs.new(record['type'], record['name'])
            else:
                left.remove(socket)
            result.append(socket)
            if 'value' in record and hasattr(socket, 'default_value'):
                socket.default_value = record['value']
            socket.hide = record['hide']
        return result

    def build(self, tree, data):
        from SourceIO.blender_bindings.ui.export_nodes.model_tree_nodes import paused_updates

        with paused_updates(tree):
            nodes = []
            parts = {}  # The nodes of the other UDIM tiles of a material.
            for i, record in enumerate(data['nodes']):
                try:
                    if 'parts' in record:
                        first, *parts[i] = self._parts(tree, record)
                        nodes.append(first)
                    else:
                        nodes.append(self._node(tree, record))
                except RuntimeError as exc:
                    nodes.append(None)
                    self.warnings.append(f'Node {record["name"]!r} was not restored ({exc})')
            inputs = [None if node is None else self._sockets(node, record['inputs'])
                      for node, record in zip(nodes, data['nodes'])]
            for i, (node, record) in enumerate(zip(nodes, data['nodes'])):
                if node is None:
                    continue
                if 'frame' in record and nodes[record['frame']] is not None:
                    node.parent = nodes[record['frame']]
                node.location = record['location']
                for row, other in enumerate(parts.get(i, ()), 1):
                    other.parent = node.parent
                    other.location = node.location.x, node.location.y - 700 * row
                if record.get('tree') in self.recipe['trees']:
                    inner = node.node_tree
                    inner.name = record['tree']
                    with paused_updates(inner):
                        inner.nodes.clear()
                        self.build(inner, self.recipe['trees'][record['tree']])
            # The input lists the newest link first.
            for start, output, end, place in reversed(data['links']):
                if nodes[start] is not None and nodes[end] is not None and inputs[end][place] is not None:
                    for node in (*reversed(parts.get(start, ())), nodes[start]):
                        tree.links.new(node.outputs[output], inputs[end][place])
        return nodes
