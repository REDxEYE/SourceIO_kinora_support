"""Compile shape-key transform drivers to Kinora flex ops without executing Blender scripts."""

import ast
from collections import Counter
from dataclasses import dataclass, replace
import math

import bpy
import numpy as np
from mathutils import Matrix


_BINARY = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'pose_div'}
_UNARY = frozenset(('abs', 'sin', 'cos', 'tan', 'sqrt', 'floor', 'ceil'))
_CONSTANTS = {'pi': math.pi, 'tau': math.tau, 'e': math.e}
_EULER = frozenset(('XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX'))


@dataclass(frozen=True, slots=True)
class Transform:
    armature: object
    bone: str
    space: str
    channel: str
    order: str
    export_bone: str = ''  # The bone of the export skeleton that stands in for `bone`, if it has another name.
    reference_bone: str = ''  # For local space: the export bone standing in for `bone`'s parent in `armature`.


@dataclass(frozen=True, slots=True)
class DriverRule:
    obj: object
    shape: str
    expression: str
    inputs: tuple
    enabled: bool = True

    def compile(self):
        keys = self.obj.data.shape_keys
        key = keys.key_blocks.get(self.shape) if keys else None
        # shortcut: signed shape weights need separate negative morph deltas in Kinora.
        if not key or not keys.use_relative or not 0 <= key.slider_min <= key.slider_max <= 1:
            raise ValueError('requires a relative shape with slider limits within [0, 1]')
        try:
            return _compile(self.expression, dict(self.inputs), key.slider_min, key.slider_max)
        except (SyntaxError, RecursionError) as error:
            raise ValueError(f'{self.obj.name}: invalid driver expression for {self.shape!r}: {error}') from error


@dataclass(frozen=True, slots=True)
class DriverGroup:
    automatic: bool
    rules: tuple
    remap: tuple = ()  # (Blender bone, export skeleton bone) pairs


def parse_remap(text):
    """`Blender bone = export bone` lines; a line without an export bone is left unmapped."""
    pairs = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        name, equals, target = (part.strip() for part in line.partition('='))
        if not equals or not name:
            raise ValueError(f'Bone remap line {number}: expected "Blender bone = export bone"')
        if name in pairs:
            raise ValueError(f'Bone remap line {number}: {name!r} is mapped twice')
        pairs[name] = target
    return tuple((name, target) for name, target in pairs.items() if target)


def _transform(variable):
    target = variable.targets[0]
    armature = target.id
    if (variable.type != 'TRANSFORMS' or not isinstance(armature, bpy.types.Object)
            or armature.type != 'ARMATURE' or target.bone_target not in armature.pose.bones):
        raise ValueError(f'{variable.name!r} is not an armature bone transform')
    channel = target.transform_type
    if channel not in {'ROT_X', 'ROT_Y', 'ROT_Z', 'LOC_X', 'LOC_Y', 'LOC_Z'}:
        raise ValueError(f'{variable.name!r} uses unsupported channel {channel}')
    space = target.transform_space
    if space == 'LOCAL_SPACE':
        space = 'local'
    elif space == 'WORLD_SPACE' and channel.startswith('ROT_'):
        space = 'model'
    else:
        raise ValueError(f'{variable.name!r} uses unsupported {space} {channel}')
    order = 'XYZ'
    if channel.startswith('ROT_'):
        order = target.rotation_mode
        if order == 'AUTO':
            order = armature.pose.bones[target.bone_target].rotation_mode
            if order in {'QUATERNION', 'AXIS_ANGLE'}:
                order = 'XYZ'
        if order not in _EULER:
            raise ValueError(f'{variable.name!r} uses unsupported rotation mode {order}')
    return Transform(armature, target.bone_target, space, channel.lower(), order.lower())


def _literal(value):
    if type(value) not in (int, float) or not -3.4028234663852886e38 <= value <= 3.4028234663852886e38:
        raise ValueError('expected a finite numeric constant')
    return {'const': float(value)}


def _compile(expression, variables, lower, upper):
    ops = []

    def emit(node):
        if isinstance(node, ast.Constant):
            ops.append(_literal(node.value))
        elif isinstance(node, ast.Name):
            name = node.id
            if name in variables:
                ops.append(variables[name])
            elif name in _CONSTANTS:
                ops.append(_literal(_CONSTANTS[name]))
            else:
                raise ValueError(f'unknown variable {name!r}')
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            emit(node.operand)
            if isinstance(node.op, ast.USub):
                ops.append('neg')
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            emit(node.left)
            emit(node.right)
            ops.append(_BINARY[type(node.op)])
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords
              and node.func.id not in variables):
            name, count = node.func.id, len(node.args)
            if name in _UNARY and count == 1:
                emit(node.args[0])
                ops.append(name)
            elif name in {'min', 'max'} and count >= 2:
                emit(node.args[0])
                for arg in node.args[1:]:
                    emit(arg)
                    ops.append(name)
            elif name == 'clamp' and 1 <= count <= 3:
                emit(node.args[0])
                if count >= 2:
                    emit(node.args[1])
                else:
                    ops.append(_literal(0))
                ops.append('max')
                if count == 3:
                    emit(node.args[2])
                else:
                    ops.append(_literal(1))
                ops.append('min')
            else:
                raise ValueError(f'unsupported function or arity: {name}({count} arguments)')
        else:
            raise ValueError(f'unsupported expression: {type(node).__name__}')

    root = ast.parse(expression.strip(), mode='eval').body
    emit(root)
    already_clamped = (isinstance(root, ast.Call) and isinstance(root.func, ast.Name)
                       and root.func.id == 'clamp' and len(root.args) == 1 and (lower, upper) == (0, 1))
    if not already_clamped:
        ops.extend((_literal(lower), 'max', _literal(upper), 'min'))
    return tuple(ops)


def _rule(obj, key, driver):
    variables = {variable.name: variable for variable in driver.variables}
    names = tuple(variables)
    if driver.type == 'SCRIPTED':
        expression = driver.expression.strip()
    elif driver.type in {'SUM', 'AVERAGE', 'MIN', 'MAX'} and names:
        expression = ' + '.join(names)
        if len(names) > 1:
            if driver.type == 'AVERAGE':
                expression = f'({expression}) / {len(names)}'
            elif driver.type in {'MIN', 'MAX'}:
                expression = f'{driver.type.lower()}({", ".join(names)})'
    else:
        raise ValueError(f'unsupported driver mode {driver.type}')
    used = {node.id for node in ast.walk(ast.parse(expression, mode='eval')) if isinstance(node, ast.Name)}
    inputs = {name: var for name, var in variables.items() if name in used}
    if not any(var.type == 'TRANSFORMS' for var in inputs.values()):
        # Shape-to-shape expressions and controller properties remain ordinary flexes.
        return None
    return DriverRule(obj, key.name, expression, tuple((name, _transform(var)) for name, var in inputs.items()))


def scan(obj, warn, overridden=()):
    if obj.type != 'MESH' or not (keys := obj.data.shape_keys) or not keys.animation_data:
        return {}
    drivers = [f for f in keys.animation_data.drivers if f.array_index == 0]
    if not drivers:
        return {}
    by_path = {key.path_from_id('value'): key for key in keys.key_blocks[1:]}
    counts = Counter(f.data_path for f in drivers)
    found = {}
    for curve in drivers:
        path = curve.data_path
        if not counts[path]:
            continue
        count = counts[path]
        counts[path] = 0
        if curve.mute:
            continue
        key = by_path.get(path)
        label = f'{obj.name}: shape driver {key.name!r}' if key else f'{obj.name}: driver {path}'
        if key is None:
            warn(f'{label} targets a missing shape key')
            continue
        if key.mute or (obj.name, key.name) in overridden:
            continue
        if count > 1:
            warn(f'{label} has {count} F-curves; using the first, as Blender does')
        try:
            if rule := _rule(obj, key, curve.driver):
                found[key.name] = (rule, rule.compile())
        except (ValueError, SyntaxError, RecursionError) as error:
            warn(f'{label} was not converted: {error}')
    return found


def collect(geometries, groups, warn):
    from SourceIO.blender_bindings.source1.model_export.geometry_rig import source_objects

    objects = {obj.name: obj for geom in geometries for obj in source_objects(geom.source)}
    authored = {}
    for group in groups:
        for rule in group.rules:
            if not rule.enabled and (rule.obj is None or objects.get(rule.obj.name) != rule.obj):
                continue
            name = rule.obj.name
            if objects.get(name) != rule.obj:
                raise ValueError(f'Driver object {name!r} is not in the exported model')
            target = name, rule.shape
            if target in authored:
                raise ValueError(f'{name}: more than one driver expression targets {rule.shape!r}')
            authored[target] = (rule, rule.compile()) if rule.enabled else None
    scanned = ({name: scan(obj, warn, authored) for name, obj in objects.items()}
               if any(group.automatic for group in groups) else {})
    for (name, shape), entry in authored.items():
        if entry is not None:
            scanned.setdefault(name, {})[shape] = entry
    remap = {name: target for group in groups for name, target in group.remap}

    def resolved(op):
        parent = op.armature.data.bones[op.bone].parent if op.space == 'local' else None
        return replace(op, export_bone=op.export_bone or remap.get(op.bone, ''),
                       reference_bone=remap.get(parent.name, parent.name) if parent else '')

    for shapes in scanned.values():
        for shape, (rule, ops) in shapes.items():
            shapes[shape] = (rule, tuple(resolved(op) if isinstance(op, Transform) else op for op in ops))
    return scanned


def _same_rest(source, export_rig, name):
    return np.allclose(source.matrix_local, export_rig.data.bones[name].matrix_local, atol=1e-4, rtol=0)


def _input(ref, skeleton, model_basis, y_tip):
    authored = ref.bone
    name = ref.export_bone or authored
    if name not in skeleton.indices:
        raise ValueError(f'bone {name!r} does not exist in the export skeleton; map it in Bone remap')
    source = ref.armature.data.bones[authored]
    export_rig = bpy.data.objects[skeleton.rig.name]
    reference = None
    if ref.space == 'local':
        moved = ref.armature != export_rig
        if (moved or name != authored) and not _same_rest(source, export_rig, name):
            raise ValueError(f'bone {name!r} has a different rest pose than {authored!r} in {ref.armature.name!r}')
        # Blender measures a local value against the authored parent; if the export skeleton
        # reparents the bone, Kinora measures against that parent instead of its own.
        old, new = source.parent, skeleton.parents[name]
        if old is None:
            if new is not None:
                raise ValueError(f'bone {name!r} is a root in {ref.armature.name!r} but has parent {new!r}')
        else:
            parent = ref.reference_bone or old.name
            if parent not in skeleton.indices:
                raise ValueError(f'{authored!r} was authored under {old.name!r}, which is not in the export '
                                 f'skeleton; map it in Bone remap')
            if (moved or parent != old.name) and not _same_rest(old, export_rig, parent):
                raise ValueError(f'{parent!r} has a different rest pose than {old.name!r}, the parent of {authored!r}')
            if parent != new:
                reference = skeleton.indices[parent]
    if ref.space == 'model':
        if name in skeleton.y_tip:
            raise ValueError(f'world rotation of {name!r} uses a reoriented jiggle bone')
        world = np.asarray(ref.armature.matrix_world.to_3x3(), dtype=np.float64)
        left, stretch, right = np.linalg.svd(world)
        rotation = left @ right
        if not np.allclose(stretch, stretch[0]) or np.linalg.det(rotation) <= 0:
            raise ValueError('world rotation requires an armature without nonuniform scale, shear or reflection')
        # Recreate the source armature's world axes without using the actor's scene placement.
        basis = rotation @ model_basis.T
    else:
        basis = y_tip if name in skeleton.y_tip else np.eye(3)
    q = Matrix(basis).to_quaternion().normalized()
    spec = dict(bone=skeleton.indices[name], space=ref.space, channel=ref.channel, order=ref.order,
                basis=(q.x, q.y, q.z, q.w), distance_factor=1.0 / skeleton.scale if ref.channel.startswith('loc_') else 1.0)
    if reference is not None:
        spec['reference'] = reference
    return spec


def bind(scanned, geometries, originals, skeleton, model_basis, y_tip, warn):
    """Bind exact source-object rules to captured meshes; identical merged shapes share one rule."""
    bound = {}
    specs = {}
    for geometry in geometries:
        by_shape = {}
        result = bound[geometry.key] = {}
        for mesh in originals[geometry.key]:
            for shape in mesh.shapes:
                if geometry.auto_merge:
                    by_shape.setdefault(shape.name, []).append(mesh.name)
                else:
                    by_shape[mesh.name, shape.name] = [mesh.name]
        for target, owners in by_shape.items():
            mesh, shape = (geometry.basename, target) if geometry.auto_merge else target
            first = scanned.get(owners[0], {}).get(shape)
            rule = first[1] if first else None
            if any((other_rule[1] if (other_rule := scanned.get(other, {}).get(shape)) else None) != rule
                   for other in owners[1:]):
                warn(f'{mesh}: merged shape {shape!r} has different drivers; keeping its manual flex')
                continue
            if rule is None:
                continue
            try:
                for op in rule:
                    if isinstance(op, Transform) and op not in specs:
                        specs[op] = _input(op, skeleton, model_basis, y_tip)
            except ValueError as error:
                warn(f'{mesh}: shape driver {shape!r} was not converted: {error}')
                continue
            result[mesh, shape] = rule
    return bound, specs
