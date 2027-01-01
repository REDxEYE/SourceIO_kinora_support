from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
from uuid import uuid4

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
                       PointerProperty, StringProperty)
from bpy.types import (Material, Menu, Node, NodeSocket, NODE_MT_add, Operator, PropertyGroup, TOPBAR_MT_file_import,
                       UIList)
from bpy_extras.io_utils import ImportHelper

from .bake import BAKE_MAPS, NUMBERS, constant, image_of, image_udims, is_driven, is_used, parameters, principled
from .library import SUFFIX, destination, models_folder, shorten
from .materials import EYE_MAPS, MAPS, KinoraMaterial
from .model import KinoraVertexGroups, unit_scale


_TREE_ID = 'sourceio.model_definition'
_API = 'SourceIO.blender_bindings.ui.export_nodes.external'
_SPLIT_NODE = 'SourceIOTextureSplitChannelsNode'
# Input: its value without a link.
_CHANNEL_DEFAULTS = {'Metallic': 0.0, 'Roughness': 0.5, 'Occlusion': 1.0, 'Alpha': 1.0,
                     'Transmission': 0.0, 'Thickness (m)': 0.0}


# Maps that the node has an input for only when an imported material uses them.
EXTRA_MAPS = tuple(row for row in BAKE_MAPS if row[1] not in {field for _, field, _ in MAPS})


def _host():
    if not bpy.types.NodeTree.bl_rna_get_subclass_py(_TREE_ID):
        return None
    try:
        api = import_module(_API)
    except ImportError:
        return None
    return api if getattr(api, 'API_VERSION', None) == 1 and api.is_ready() else None


class _ModelTreeNode:
    @classmethod
    def poll(cls, tree):
        return tree.bl_idname == _TREE_ID and _host() is not None


class SourceIOKinoraMaterialSocket(NodeSocket):
    bl_idname = 'SourceIOKinoraMaterialSocket'
    bl_label = 'Kinora material'

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    @classmethod
    def draw_color_simple(cls):
        return (0.56, 0.42, 0.92, 1)


class SourceIOKinoraVertexGroupsSocket(NodeSocket):
    bl_idname = 'SourceIOKinoraVertexGroupsSocket'
    bl_label = 'Kinora vertex groups'

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    @classmethod
    def draw_color_simple(cls):
        return (0.35, 0.75, 0.45, 1)


class _MaterialNode(_ModelTreeNode):
    def copy(self, source):
        self.resource_id = uuid4().hex

    def _recipe(self, params, textures, shader=None):
        if not self.resource_id:
            if self.id_data.library is not None:
                raise ValueError(f'{self.name}: open and save the source blend to assign this material node an ID')
            self.resource_id = uuid4().hex
        return KinoraMaterial(self.material, params, tuple(textures), self.resource_id, shader)


class SourceIOKinoraPbrMaterialNode(_MaterialNode, Node):
    bl_idname = 'SourceIOKinoraPbrMaterialNode'
    bl_label = 'Kinora PBR Material'
    # A texture linked straight into a channel input goes through Split Channels.
    sourceio_link_wrappers = {('SourceIOTextureSocket', name): (_SPLIT_NODE, 'texture', 'R')
                              for name in _CHANNEL_DEFAULTS}
    material: PointerProperty(name='Blender material', type=Material)
    resource_id: StringProperty(options={'HIDDEN'})
    base_color: FloatVectorProperty(name='Base Color', size=3, subtype='COLOR', default=(1, 1, 1), min=0, max=1)
    # The soft limits are those of Kinora's own material editor.
    metallic_range: FloatVectorProperty(name='Metallic range', size=2, default=(0, 1), soft_min=0, soft_max=1)
    roughness_range: FloatVectorProperty(name='Roughness range', size=2, default=(0, 1), soft_min=0, soft_max=1)
    ior: FloatProperty(name='IOR', default=1.5, min=1, soft_max=2.5,
                       description='Index of refraction: how strongly the surface reflects, and bends light in glass')
    transmission_weight_range: FloatVectorProperty(name='Transmission range', size=2, default=(0, 1),
                                                   soft_min=0, soft_max=1)
    thickness_range: FloatVectorProperty(name='Thickness range (m)', size=2, default=(0, 0.1), min=0, soft_max=0.1,
                                         precision=3)
    attenuation_color: FloatVectorProperty(name='Absorption', size=3, subtype='COLOR', default=(1, 1, 1), min=0, max=1,
                                           description='Color that light takes on its way through thick glass')
    attenuation_distance: FloatProperty(name='Absorption distance (m)', min=0, soft_max=1, precision=3,
                                        description='Way through the glass after which light has the absorption color; '
                                                    '0 absorbs nothing')
    normal_strength: FloatProperty(name='Normal strength', default=1, min=0, soft_max=2)
    normal_convention: EnumProperty(name='Normal convention', items=(('opengl', 'OpenGL', 'Y up'),
                                                                     ('directx', 'DirectX', 'Y down')))
    occlusion_strength: FloatProperty(name='Occlusion strength', default=1, min=0, max=1)
    emission_color: FloatVectorProperty(name='Emission color', size=3, subtype='COLOR', default=(1, 1, 1), min=0, soft_max=1)
    emission_strength: FloatProperty(name='Emission strength', min=0, soft_max=10)
    alpha_range: FloatVectorProperty(name='Alpha range', size=2, default=(0, 1), soft_min=0, soft_max=1)
    alpha_mode: EnumProperty(name='Alpha mode', items=(('opaque', 'Opaque', ''), ('mask', 'Mask', ''),
                                                      ('blend', 'Blend', '')))
    alpha_cutoff: FloatProperty(name='Alpha cutoff', default=0.5, min=0, max=1)
    double_sided: BoolProperty(name='Double sided', default=True)
    extra: StringProperty(options={'HIDDEN'}, description='The numbers of an imported material that have no field here')

    def init(self, context):
        self.width = 250
        self.resource_id = uuid4().hex
        api = _host()
        for label, _, role in MAPS:
            if role == 'channel':
                self.inputs.new(api.TEXTURE_CHANNEL_SOCKET_ID, label).default_value = _CHANNEL_DEFAULTS[label]
            else:
                self.inputs.new(api.TEXTURE_SOCKET_ID, label)
        self.outputs.new(SourceIOKinoraMaterialSocket.bl_idname, 'Material')

    def merge_kind_sockets(self):
        """Give a node saved with texture inputs and channel menus, or before an input existed, its channel inputs.
        SourceIO calls it by this name on each update of the tree."""
        api = _host()
        # Init still adds the inputs, or SourceIO is unloading.
        if not self.outputs or api is None:
            return
        old = [name for name in _CHANNEL_DEFAULTS
               if name not in self.inputs or self.inputs[name].bl_idname == api.TEXTURE_SOCKET_ID]
        if not old:
            return
        from SourceIO.blender_bindings.ui.export_nodes.model_tree_nodes import paused_updates

        # The properties are gone from the class, but the file still has their values.
        saved = self.bl_system_properties_get() if hasattr(self, 'bl_system_properties_get') else self
        saved = {} if saved is None else saved
        tree = self.id_data
        splits = {}
        with paused_updates(tree):
            for name in old:
                socket = self.inputs.get(name)
                if socket is None:
                    self.inputs.new(api.TEXTURE_CHANNEL_SOCKET_ID, name).default_value = _CHANNEL_DEFAULTS[name]
                    continue
                index = list(self.inputs).index(socket)
                source = socket.links[0].from_socket if socket.is_linked else None
                self.inputs.remove(socket)
                socket = self.inputs.new(api.TEXTURE_CHANNEL_SOCKET_ID, name)
                socket.default_value = saved.get(name.lower(), _CHANNEL_DEFAULTS[name])
                self.inputs.move(len(self.inputs) - 1, index)
                if source is None:
                    continue
                if source not in splits:
                    split = splits[source] = tree.nodes.new(_SPLIT_NODE)
                    split.location = (source.node.location_absolute + self.location_absolute) * 0.5
                    tree.links.new(source, split.inputs['texture'])
                tree.links.new(splits[source].outputs[saved.get(f'{name.lower()}_channel', 0)],
                               self.inputs[name])

    def _uses(self, name):
        return self.inputs[name].is_linked or self.inputs[name].default_value != 0

    def draw_buttons(self, context, layout):
        for name in ('material', 'base_color', 'ior', 'emission_color', 'emission_strength', 'alpha_mode',
                     'double_sided'):
            layout.prop(self, name)
        if self._uses('Transmission') and self._uses('Thickness (m)'):
            layout.prop(self, 'attenuation_color')
            layout.prop(self, 'attenuation_distance')
        if self.alpha_mode == 'mask':
            layout.prop(self, 'alpha_cutoff')
        for socket, props in (('Normal', ('normal_convention', 'normal_strength')),
                              ('Occlusion', ('occlusion_strength',)),
                              ('Metallic', ('metallic_range',)),
                              ('Roughness', ('roughness_range',)),
                              ('Alpha', ('alpha_range',)),
                              ('Transmission', ('transmission_weight_range',)),
                              ('Thickness (m)', ('thickness_range',))):
            if self.inputs[socket].is_linked:
                for prop in props:
                    layout.prop(self, prop)
        for name, value in (json.loads(self.extra) if self.extra else {}).items():
            if not name.endswith('_range'):
                shown = value if isinstance(value, str) else ' '.join(f'{number:g}' for number in np.ravel(value))
                layout.label(text=f'{name.replace("_", " ").capitalize()}: {shown}')

    def recipe(self, resolve):
        if self.material is None:
            raise ValueError(f'{self.name}: select a Blender material to bind this PBR recipe')
        params = json.loads(self.extra) if self.extra else {}
        params |= {name: getattr(self, name) for name in (
            'normal_strength', 'normal_convention', 'occlusion_strength', 'emission_strength',
            'alpha_mode', 'alpha_cutoff', 'double_sided')}
        for name in ('base_color', 'emission_color', 'metallic_range', 'roughness_range', 'alpha_range'):
            params[name] = tuple(getattr(self, name))
        # Only what is used is written, so that other materials keep their files.
        if self.ior != 1.5:
            params['ior'] = self.ior
        glass = self._uses('Transmission')
        if glass:
            params['attenuation_color'] = tuple(self.attenuation_color)
            params['attenuation_distance'] = self.attenuation_distance
        textures = []
        for input_name, field, role in MAPS:
            socket = self.inputs[input_name]
            if field in {'transmission_weight', 'thickness'}:
                if not glass:
                    continue
                if socket.is_linked:
                    params[field + '_range'] = tuple(getattr(self, field + '_range'))
            if socket.is_linked:
                textures.append((field, role, resolve(socket)))
            elif role == 'channel':
                value = socket.default_value
                if value < 0 or value > 1 and field != 'thickness':
                    raise ValueError(f'{self.name}: {input_name} must be '
                                     + ('0 or more' if field == 'thickness' else 'from 0 to 1'))
                if field != 'occlusion':
                    params[field] = value
                elif value != 1:  # Kinora has no number for it, only a map.
                    textures.append((field, role, np.full((4, 4), value, dtype=np.float32)))
        for label, field, role in EXTRA_MAPS:
            if label in self.inputs and self.inputs[label].is_linked:
                textures.append((field, role, resolve(self.inputs[label])))
        return self._recipe(params, textures)


_UDIMS = range(1001, 1101)
_SIZES = tuple((str(size), str(size), '') for size in (256, 512, 1024, 2048, 4096, 8192))


class SourceIOKinoraBakedMaterialNode(_MaterialNode, Node):
    bl_idname = 'SourceIOKinoraBakedMaterialNode'
    bl_label = 'Kinora Baked Material'
    bl_description = "Copies the Principled BSDF of a Blender material, and bakes what its nodes drive into textures"
    material: PointerProperty(name='Blender material', type=Material)
    resource_id: StringProperty(options={'HIDDEN'})
    resolution: EnumProperty(name='Resolution', items=_SIZES, default='2048')
    alpha_cutoff: FloatProperty(name='Alpha cutoff', default=0.5, min=0, max=1,
                                description='Alpha below which the surface is cut out')
    translucency: FloatProperty(name='Translucency', min=0, max=1,
                                description='Light that shines through thin parts such as ears')
    thickness: FloatProperty(name='Thickness (m)', min=0, soft_max=0.1, precision=3,
                             description='Thickness of the glass; 0 is a thin wall')
    attenuation_color: FloatVectorProperty(name='Absorption', size=3, subtype='COLOR', default=(1, 1, 1), min=0, max=1)
    attenuation_distance: FloatProperty(name='Absorption distance (m)', min=0, soft_max=1, precision=3,
                                        description='0 absorbs nothing')
    # A tick and a resolution for each map.
    __annotations__.update({f'use_{field}': BoolProperty(name=label, default=label != 'Occlusion',
                                                         description=f'Bake {label} into a texture')
                            for label, field, _ in BAKE_MAPS})
    __annotations__.update({f'size_{field}': EnumProperty(name=f'{label} resolution', default='NODE', items=(
        ('NODE', 'Default', 'Resolution of the UDIM tile or of the node'), *_SIZES)) for label, field, _ in BAKE_MAPS})
    __annotations__.update({f'udim_{udim}': EnumProperty(
        name=f'Tile {udim}', default='NODE', items=(('NODE', 'Default', 'Resolution of the node'), *_SIZES),
        description='Resolution of this UDIM tile, for the maps that have none of their own') for udim in _UDIMS})

    def init(self, context):
        self.width = 280
        self.resource_id = uuid4().hex
        self.outputs.new(SourceIOKinoraMaterialSocket.bl_idname, 'Material')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'material')
        layout.prop(self, 'resolution')
        if self.material is None:
            return
        try:
            shader = principled(self.material)
        except ValueError as exc:
            layout.label(text=str(exc), icon='ERROR')
            return
        if len(udims := sorted(image_udims(self.material.node_tree))) > 1:
            layout.label(text='UDIMs: a material for each tile', icon='INFO')
            column = layout.column(align=True)
            for udim in udims:
                if udim in _UDIMS:
                    column.prop(self, f'udim_{udim}', text=str(udim))
        column = layout.column(align=True)
        for label, field, role in BAKE_MAPS:
            if is_driven(shader, label):
                row = column.row(align=True)
                as_is = getattr(self, f'size_{field}') == 'NODE' and image_of(shader, label, role)
                row.prop(self, f'use_{field}', text=f'{label} (as is)' if as_is else label)
                size = row.row(align=True)
                size.active = getattr(self, f'use_{field}')
                size.prop(self, f'size_{field}', text='')
        for label, _ in NUMBERS:
            if is_used(shader, label) and constant(shader.inputs[label]) is None:
                layout.label(text=f'{label}: Kinora takes only a number', icon='ERROR')
        if constant(shader.inputs['Alpha']) is None and self.material.surface_render_method != 'BLENDED':
            layout.prop(self, 'alpha_cutoff')
        if constant(shader.inputs['Subsurface Weight']) != 0:
            layout.prop(self, 'translucency')
        if constant(shader.inputs['Transmission Weight']) != 0:
            layout.prop(self, 'thickness')
            if self.thickness:
                layout.prop(self, 'attenuation_color')
                layout.prop(self, 'attenuation_distance')

    def recipe(self, resolve):
        if self.material is None:
            raise ValueError(f'{self.name}: select the Blender material to bake')
        sizes = {field: int(self.resolution if getattr(self, f'size_{field}') == 'NODE'
                            else getattr(self, f'size_{field}'))
                 for _, field, _ in BAKE_MAPS if getattr(self, f'use_{field}')}
        scale = next((output.export_scale for output in _model_outputs(self)), 1)
        params, maps = parameters(self.material, sizes, unit_scale(bpy.context.scene) * scale * 0.0254)
        tiles = {udim: int(size) for udim in _UDIMS if (size := getattr(self, f'udim_{udim}')) != 'NODE'}
        maps = [(field, role, replace(item, udim_sizes=tiles) if getattr(self, f'size_{field}') == 'NODE'
                 else replace(item, fixed=True))
                for field, role, item in maps]
        if params['alpha_mode'] == 'mask':
            params['alpha_cutoff'] = self.alpha_cutoff
        shader = principled(self.material)
        if self.translucency and constant(shader.inputs['Subsurface Weight']) != 0:
            params['translucency'] = self.translucency
        if self.thickness and constant(shader.inputs['Transmission Weight']) != 0:
            params.update(thickness=self.thickness, attenuation_color=tuple(self.attenuation_color),
                          attenuation_distance=self.attenuation_distance)
        return self._recipe(params, maps)


class SourceIOKinoraEyeMaterialNode(_MaterialNode, Node):
    bl_idname = 'SourceIOKinoraEyeMaterialNode'
    bl_label = 'Kinora Eye Material'
    bl_description = 'Material of an eye that turns to look; the eye needs an Eyeball node'
    material: PointerProperty(name='Blender material', type=Material)
    resource_id: StringProperty(options={'HIDDEN'})
    dilation: FloatProperty(name='Pupil size', default=0.5, min=0, max=1,
                            description='0.5 leaves the pupil as the texture has it')
    parallax_strength: FloatProperty(name='Iris depth', default=0.25, min=0, soft_max=1,
                                     description='Depth of the iris under the cornea')
    cornea_strength: FloatProperty(name='Cornea strength', default=1, min=0, soft_max=2,
                                   description='Strength of the normals of the cornea')

    def init(self, context):
        self.width = 250
        self.resource_id = uuid4().hex
        for label, _, _ in EYE_MAPS:
            self.inputs.new(_host().TEXTURE_SOCKET_ID, label)
        self.outputs.new(SourceIOKinoraMaterialSocket.bl_idname, 'Material')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'material')
        layout.prop(self, 'dilation')
        if self.inputs['Cornea'].is_linked:
            layout.prop(self, 'parallax_strength')
            layout.prop(self, 'cornea_strength')

    def recipe(self, resolve):
        if self.material is None:
            raise ValueError(f'{self.name}: select the Blender material of the eye')
        if not self.inputs['Iris'].is_linked:
            raise ValueError(f'{self.name}: link a texture to Iris')
        return self._recipe({'$dilation': self.dilation, '$parallaxstrength': self.parallax_strength,
                             '$corneabumpstrength': self.cornea_strength},
                            [(field, role, resolve(self.inputs[label])) for label, field, role in EYE_MAPS
                             if self.inputs[label].is_linked], 'EyeRefract')


class SourceIOKinoraSkinFamilyNode(_ModelTreeNode, Node):
    bl_idname = 'SourceIOKinoraSkinFamilyNode'
    bl_label = 'Kinora Skin Family'

    def init(self, context):
        self.inputs.new(SourceIOKinoraMaterialSocket.bl_idname, 'Materials', use_multi_input=True)
        socket_id = next(socket for name, socket, _ in _host().MODEL_INPUT_SOCKETS if name == 'Skin families')
        self.outputs.new(socket_id, 'Skin family')

    def recipe(self, resolve):
        api = _host()
        recipes = api.many_inputs(self, 'Materials', resolve, KinoraMaterial)
        return api.SkinFamilyRecipe(tuple(recipe.material.name for recipe in recipes))


class SourceIOKinoraVertexGroup(PropertyGroup):
    name: StringProperty(name='Vertex group')
    # Nodes saved by the first version list every group of the model, and tick those to export.
    use: BoolProperty(options={'HIDDEN'})


def _found_groups(node, context, text):
    """The vertex groups of the linked model with `text` in their names, without those that the node has."""
    api = _host()
    if api is None:
        return []
    # Read from the nodes themselves: the groups can be picked before the graph is ready for an export.
    resolve = api.GraphResolver()
    sources = [getattr(geometry, 'collection' if geometry.source_type == 'COLLECTION' else 'obj')
               for output in _model_outputs(node) for geometry in resolve.upstream(output)
               if geometry.bl_idname == 'SourceIOPropGeometryNode']
    objects = {obj for source in filter(None, sources)
               for obj in (source.all_objects if isinstance(source, bpy.types.Collection) else (source,))
               if obj.type == 'MESH'}
    names = {group.name for obj in objects for group in obj.vertex_groups} - {item.name for item in node.groups}
    return sorted((name for name in names if text.casefold() in name.casefold()), key=lambda n: (n.casefold(), n))


def _add_group(node, context):
    name = node.search
    if not name:
        return
    node.search = ''
    if name not in node.groups:
        item = node.groups.add()
        item.name, item.use = name, True
    node.active_group = node.groups.find(name)


class SourceIOKinoraVertexGroupsNode(_ModelTreeNode, Node):
    bl_idname = 'SourceIOKinoraVertexGroupsNode'
    bl_label = 'Kinora Vertex Groups'
    bl_description = 'Picks the vertex groups of the meshes that are written into the model, with their weights'
    groups: CollectionProperty(type=SourceIOKinoraVertexGroup)
    active_group: IntProperty(options={'HIDDEN'})
    search: StringProperty(name='Add', description='Search the vertex groups of the model, and add one to the list',
                           search=_found_groups, search_options=set(), update=_add_group, options={'SKIP_SAVE'})

    def init(self, context):
        self.width = 250
        self.outputs.new(SourceIOKinoraVertexGroupsSocket.bl_idname, 'Vertex groups')

    def merge_kind_sockets(self):
        """Drop the groups that a node of the first version lists without a tick. SourceIO calls it by this name on
        each update of the tree."""
        for i in reversed(range(len(self.groups))):
            if not self.groups[i].use:
                self.groups.remove(i)

    def draw_buttons(self, context, layout):
        if _model_outputs(self):
            layout.prop(self, 'search', text='', icon='VIEWZOOM', placeholder='Add a vertex group')
        else:
            layout.label(text='Link to a Kinora model output to add groups', icon='INFO')
        if self.groups:
            layout.template_list('SOURCEIO_KINORA_UL_vertex_groups', '', self, 'groups', self, 'active_group',
                                 rows=min(len(self.groups), 8), maxrows=8)

    def recipe(self, resolve):
        return KinoraVertexGroups(tuple(item.name for item in self.groups if item.use))


class SOURCEIO_KINORA_UL_vertex_groups(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index):
        layout.label(text=item.name, icon='GROUP_VERTEX')
        op = layout.operator('sourceio_kinora.remove_vertex_group', text='', icon='X', emboss=False)
        op.node, op.index = data.name, index


class SourceIOKinoraPawNode(_ModelTreeNode, Node):
    bl_idname = 'SourceIOKinoraPawNode'
    bl_label = 'Kinora Paw'
    bl_description = ('Makes a leg of the SFM IK rig a paw in Kinora: a leg that stands on its toes. '
                      'Put it between the SFM IK chain and the rig; SFM still gets an ordinary leg')

    def init(self, context):
        self.width = 200
        self.inputs.new('SourceIOSfmIkChainSocket', 'Leg')
        self.outputs.new('SourceIOSfmIkChainSocket', 'Paw')

    @property
    def armature(self):
        """The armature of the rig: SourceIO's chain node asks the node after it, for its bone fields."""
        return next((armature for link in self.outputs[0].links
                     if (armature := getattr(link.to_node, 'armature', None)) is not None), None)

    def draw_buttons(self, context, layout):
        links = self.inputs['Leg'].links
        if not links:
            layout.label(text='Link an SFM IK chain', icon='INFO')
        elif getattr(links[0].from_node, 'kind', 'LEG') != 'LEG':
            layout.label(text='The IK chain has to be a Leg', icon='ERROR')
        elif not getattr(links[0].from_node, 'toe_bone', '-').strip():
            layout.label(text='Pick the Toe bone of the leg', icon='ERROR')

    def recipe(self, resolve):
        chain = _host().one_input(self, 'Leg', resolve, object, required=True)
        if getattr(chain, 'kind', None) != 'LEG' or not chain.toe.strip():
            raise ValueError(f'{self.name}: link an SFM IK chain of the kind Leg that has a toe bone')
        return chain  # The export finds this node by itself.


_BONE_NAMES_INPUT = ('Bone names', 'SourceIOBoneNamesSocket', False)


class SourceIOKinoraModelOutputNode(_ModelTreeNode, Node):
    bl_idname = 'SourceIOKinoraModelOutputNode'
    bl_label = 'Kinora model output'
    sourceio_link_wrappers = {
        (SourceIOKinoraMaterialSocket.bl_idname, 'Skin families'):
            (SourceIOKinoraSkinFamilyNode.bl_idname, 'Materials', 'Skin family'),
    }
    model_id: StringProperty(options={'HIDDEN'})
    imported_textures: StringProperty(options={'HIDDEN'})
    model_path: StringProperty(name='Model', description='A name such as "lamp" or "props/lamp" in your Kinora '
                                                         'library, or the full path of a .kmodel2 file')
    export_scale: FloatProperty(name='Scale', default=1, min=0.0001, soft_min=0.01, soft_max=100, precision=3,
                                description='Size of the model in Kinora; 1 is its size in Blender')

    def init(self, context):
        self.width = 300
        self.model_id = f'kinora:{uuid4()}'
        for name, socket, multi in (*_host().MODEL_INPUT_SOCKETS, _BONE_NAMES_INPUT):
            self.inputs.new(socket, name, use_multi_input=multi)
        # Before Materials: from there on, an update of the tree adds the inputs that are missing.
        self.inputs.new(SourceIOKinoraVertexGroupsSocket.bl_idname, 'Vertex groups', use_multi_input=True)
        self.inputs.new(SourceIOKinoraMaterialSocket.bl_idname, 'Materials', use_multi_input=True)

    def merge_kind_sockets(self):
        """Give a node saved before an input existed that input. SourceIO calls it by this name on each update of
        the tree; Materials is the last input that init adds."""
        api = _host()
        if 'Materials' in self.inputs and api is not None:
            for name, socket, multi in (*api.MODEL_INPUT_SOCKETS, _BONE_NAMES_INPUT):
                if name not in self.inputs:
                    self.inputs.new(socket, name, use_multi_input=multi)
            if 'Vertex groups' not in self.inputs:
                self.inputs.new(SourceIOKinoraVertexGroupsSocket.bl_idname, 'Vertex groups', use_multi_input=True)
            # An earlier version could add this input twice to a new node; the export reads the first one.
            for socket in [socket for socket in self.inputs if socket.name == 'Vertex groups'][1:]:
                for link in list(socket.links):
                    self.id_data.links.new(link.from_socket, self.inputs['Vertex groups'])
                self.inputs.remove(socket)

    def copy(self, source):
        self.model_id = f'kinora:{uuid4()}'
        self.model_path = ''

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, 'model_path', placeholder='Name or path')
        row.operator('sourceio_kinora.browse_model', text='', icon='FILE_FOLDER').output_node = self.name
        models = models_folder()
        try:
            path = destination(self.model_path) if self.model_path.strip() else models
        except ValueError as exc:
            layout.label(text=str(exc), icon='ERROR')
        else:
            library = models.parent.parent
            layout.label(text=str(path.relative_to(library) if path.is_relative_to(library) else path),
                         icon='ASSET_MANAGER' if path.is_relative_to(library) else 'FILE')
        layout.prop(self, 'export_scale')
        layout.operator('sourceio_kinora.export_model', icon='EXPORT').output_node = self.name
        layout.operator('sourceio_kinora.export_materials', icon='MATERIAL').output_node = self.name
        layout.label(text='Close model trees before disabling SourceIO', icon='INFO')


def _target(context, name):
    tree = getattr(context.space_data, 'edit_tree', None)
    if tree is None or tree.bl_idname != _TREE_ID:
        return None
    node = tree.nodes.get(name) if name else tree.nodes.active
    return node if node is not None and node.bl_idname == SourceIOKinoraModelOutputNode.bl_idname else None


def _model_outputs(node):
    """The Kinora model outputs that the outputs of `node` lead to, through reroutes and skin families."""
    found, todo, seen = [], [node], set()
    while todo:
        for socket in todo.pop().outputs:
            for link in socket.links:
                target = link.to_node
                if target.bl_idname == SourceIOKinoraModelOutputNode.bl_idname:
                    found.append(target)
                elif target.bl_idname in {'NodeReroute', SourceIOKinoraSkinFamilyNode.bl_idname} and target.name not in seen:
                    seen.add(target.name)
                    todo.append(target)
    return found


class SOURCEIO_KINORA_OT_remove_vertex_group(Operator):
    bl_idname = 'sourceio_kinora.remove_vertex_group'
    bl_label = 'Remove Vertex Group'
    bl_description = 'Take this vertex group off the list; the mesh keeps it'
    bl_options = {'INTERNAL', 'UNDO'}
    node: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    index: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        node = context.space_data.edit_tree.nodes[self.node]
        node.groups.remove(self.index)
        node.active_group = max(min(node.active_group, len(node.groups) - 1), 0)
        return {'FINISHED'}


class SOURCEIO_KINORA_OT_browse_model(Operator):
    bl_idname = 'sourceio_kinora.browse_model'
    bl_label = 'Choose Kinora Model'
    bl_description = 'Choose the model file, starting in your Kinora library'
    bl_options = {'INTERNAL', 'UNDO'}
    output_node: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: StringProperty(default='*' + SUFFIX, options={'HIDDEN'})

    def invoke(self, context, event):
        output = _target(context, self.output_node)
        if output is None:
            return {'CANCELLED'}
        models_folder.cache_clear()
        try:
            path = destination(output.model_path)
            folder, name = path.parent, path.name
        except ValueError:
            folder, name = models_folder(), ''
        while not folder.is_dir() and folder != folder.parent:
            folder = folder.parent
        # The empty name leaves the separator that marks a folder for the file browser.
        self.filepath = bpy.path.native_pathsep(f'{folder}/{name}')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        output = _target(context, self.output_node)
        path = Path(self.filepath)
        if output is None or not path.name or path.is_dir():
            self.report({'ERROR'}, 'Enter a file name for the model')
            return {'CANCELLED'}
        output.model_path = shorten(path if path.suffix == SUFFIX else path.with_name(path.name + SUFFIX))
        return {'FINISHED'}


class SOURCEIO_KINORA_OT_export_model(Operator):
    bl_idname = 'sourceio_kinora.export_model'
    bl_label = 'Export Kinora Model'
    output_node: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    overwrite: BoolProperty(name='Replace existing model', options={'SKIP_SAVE'})
    replace_rig: BoolProperty(name='Replace existing rig', options={'SKIP_SAVE'},
                              description='Write the linked SFM rig over the existing one. Changes made to the rig in '
                                          'Kinora are lost. When off, the existing rig stays as it is')

    @classmethod
    def poll(cls, context):
        tree = getattr(context.space_data, 'edit_tree', None)
        return tree is not None and tree.bl_idname == _TREE_ID

    def invoke(self, context, event):
        output = _target(context, self.output_node)
        if output is None:
            self.report({'ERROR'}, 'Select a valid Kinora model output')
            return {'CANCELLED'}
        self.output_node = output.name
        try:
            models_folder.cache_clear()
            path = destination(output.model_path)
        except (OSError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if path.exists() or path.with_suffix('.krig2').exists():
            self.overwrite = path.exists()
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def draw(self, context):
        self.layout.label(text=str(destination(_target(context, self.output_node).model_path)))
        self.layout.prop(self, 'overwrite')
        self.layout.prop(self, 'replace_rig')
        self.layout.label(text='Changes made to its materials in Kinora are lost', icon='INFO')

    def execute(self, context):
        from .export import export_model

        output = _target(context, self.output_node)
        api = _host()
        if api is None or output is None:
            self.report({'ERROR'}, 'Enable compatible SourceIO and select a valid Kinora model output')
            return {'CANCELLED'}
        warnings = []
        try:
            path, unresolved = export_model(api, output, context.scene, overwrite=self.overwrite,
                                            replace_rig=self.replace_rig, warnings=warnings)
        except (api.GraphBuildError, OSError, ValueError, TypeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        message = f'Exported {path}'
        if warnings:
            self.report({'WARNING'}, '; '.join(warnings))
        if unresolved:
            self.report({'WARNING'}, f'{message}; no Kinora material file for {", ".join(unresolved)}')
        else:
            self.report({'INFO'}, message)
        return {'FINISHED'}


class SOURCEIO_KINORA_OT_import_model(Operator, ImportHelper):
    bl_idname = 'sourceio_kinora.import_model'
    bl_label = 'Import Kinora Model'
    bl_description = 'Import a .kmodel2 with its materials, and build its export node tree again'
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = SUFFIX
    filter_glob: StringProperty(default='*' + SUFFIX, options={'HIDDEN'})

    def invoke(self, context, event):
        models_folder.cache_clear()
        if not self.filepath and models_folder().is_dir():
            self.filepath = bpy.path.native_pathsep(f'{models_folder()}/')
        return super().invoke(context, event)

    def execute(self, context):
        from .importer import import_model

        api = _host()
        if api is None:
            self.report({'ERROR'}, 'Enable compatible SourceIO to import Kinora models')
            return {'CANCELLED'}
        warnings = []
        try:
            tree = import_model(api, Path(self.filepath), context, warnings)
        except (OSError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        for warning in warnings:
            self.report({'WARNING'}, warning)
        self.report({'INFO'}, f'Imported {self.filepath}; its node tree is {tree.name!r}')
        return {'FINISHED'}


class SOURCEIO_KINORA_OT_export_materials(Operator):
    bl_idname = 'sourceio_kinora.export_materials'
    bl_label = 'Export Materials Only'
    bl_description = 'Replace the materials and textures of the exported model; its mesh and rig stay as they are'
    output_node: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return SOURCEIO_KINORA_OT_export_model.poll(context)

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(
            self, event, title='Replace the materials?', confirm_text='Replace',
            message='Changes made to these materials in Kinora are lost.')

    def execute(self, context):
        from .export import export_materials

        output = _target(context, self.output_node)
        api = _host()
        if api is None or output is None:
            self.report({'ERROR'}, 'Enable compatible SourceIO and select a valid Kinora model output')
            return {'CANCELLED'}
        try:
            path, skipped = export_materials(api, output)
        except (api.GraphBuildError, OSError, ValueError, TypeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if skipped:
            self.report({'WARNING'}, f'Not in the exported model yet, export it whole to add: {", ".join(skipped)}')
        else:
            self.report({'INFO'}, f'Exported the materials of {path}')
        return {'FINISHED'}


_NODES = (SourceIOKinoraModelOutputNode, SourceIOKinoraBakedMaterialNode, SourceIOKinoraPbrMaterialNode,
          SourceIOKinoraEyeMaterialNode, SourceIOKinoraSkinFamilyNode, SourceIOKinoraVertexGroupsNode,
          SourceIOKinoraPawNode)

class SOURCEIO_KINORA_MT_add(Menu):
    bl_idname = 'SOURCEIO_KINORA_MT_add'
    bl_label = 'Kinora'

    def draw(self, context):
        for cls in _NODES:
            op = self.layout.operator('node.add_node', text=cls.bl_label)
            op.type = cls.bl_idname
            op.use_transform = True


_CLASSES = (SourceIOKinoraMaterialSocket, SourceIOKinoraVertexGroupsSocket, SourceIOKinoraVertexGroup, *_NODES,
            SOURCEIO_KINORA_UL_vertex_groups, SOURCEIO_KINORA_OT_remove_vertex_group, SOURCEIO_KINORA_OT_browse_model,
            SOURCEIO_KINORA_OT_export_model, SOURCEIO_KINORA_OT_export_materials, SOURCEIO_KINORA_OT_import_model,
            SOURCEIO_KINORA_MT_add)


def _draw_add_menu(menu, context):
    tree = getattr(context.space_data, 'edit_tree', None)
    if tree is not None and _ModelTreeNode.poll(tree):
        menu.layout.separator()
        menu.layout.menu(SOURCEIO_KINORA_MT_add.bl_idname)


def _draw_import_menu(menu, context):
    menu.layout.operator(SOURCEIO_KINORA_OT_import_model.bl_idname, text='Kinora Model (.kmodel2)')


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    NODE_MT_add.append(_draw_add_menu)
    TOPBAR_MT_file_import.append(_draw_import_menu)


def unregister():
    TOPBAR_MT_file_import.remove(_draw_import_menu)
    NODE_MT_add.remove(_draw_add_menu)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
