from hashlib import blake2s
import re
from uuid import UUID

import numpy as np

from .model import local_transform, xyzw


_SETTINGS = dict(use_position=True, use_rotation=True, use_scale=False, aim=(1, 0, 0), up=(0, 0, 1),
                 up_object=None, world_up=(0, 0, 1), roll=0.0, min_angles=(-180, -180, -180),
                 max_angles=(180, 180, 180), shape='box', box_min=(-1, -1, -1), box_max=(1, 1, 1),
                 radius=1.0, copy=(True, False, False), factor=1.0)


def _ref(kind, name=None):
    return {'kind': kind} if name is None else {'kind': kind, kind: name}


def _pole(start, middle, end):
    axis = end - start
    length = np.linalg.norm(axis)
    upper = middle - start
    reach = np.linalg.norm(upper) + np.linalg.norm(end - middle)
    if length <= 1e-7 or reach <= 1e-7:
        raise ValueError('Cannot define a pole for a zero-length IK chain')
    axis /= length
    bend = upper - np.dot(upper, axis) * axis
    if np.linalg.norm(bend) < 0.02 * reach:
        world = np.eye(3)[np.argmin(np.abs(axis))]
        bend = world - np.dot(world, axis) * axis
    return middle + bend * (0.4 * reach / np.linalg.norm(bend))


def _operator_id(kind, node_id, role=''):
    if not node_id:
        raise ValueError('Rig recipe has no persistent node ID; use the matching SourceIO build')
    base = f'{kind}_{UUID(node_id).hex}'
    return f'{base}_{blake2s(role.encode(), digest_size=8).hexdigest()}' if role else base


def _legacy_key(operator):
    if operator['kind'] == 'two_bone_ik':
        return 'ik', operator['handle'], tuple(operator['bones'])
    if operator['kind'] == 'constraint':
        targets = tuple(tuple(sorted(target['object'].items())) for target in operator['targets'])
        return 'constraint', operator['type'], operator['follower'], targets
    return None


def preserve_legacy_operator_ids(rig, existing):
    if existing['model_id'] != rig['model_id']:
        raise ValueError('The existing rig belongs to another model')
    old_groups, new_groups = {}, {}
    for old in existing['operators']:
        if re.fullmatch(r'(?:ik|constraint)_\d+', old['id']):
            old_groups.setdefault(_legacy_key(old), []).append(old)
    for operator in rig['operators']:
        new_groups.setdefault(_legacy_key(operator), []).append(operator)
    for key, old in old_groups.items():
        matching = new_groups.get(key, ())
        if key is None or len(old) != 1 or len(matching) != 1:
            names = ', '.join(item['name'] for item in old)
            raise ValueError(f'Cannot safely migrate rig operator IDs for {names}; '
                             'restore the matching rig graph before replacing this rig')
        matching[0]['id'] = old[0]['id']
    rig['revision'] = existing['revision']


def encode_rig(api, source, skeleton, model_id, attachments):
    if not skeleton.bones:
        raise ValueError('SFM rig requires an exported armature')
    layout = api.resolve_rig(source, skeleton.parents)
    if layout.curls:
        raise ValueError('SFM rig: finger curl sliders have no equivalent Kinora operator')
    attach_names = {item['name'].casefold() for item in attachments}
    for limb in layout.limbs:
        if source.foot_roll and limb[10].casefold() in attach_names:
            raise ValueError(f'SFM rig: foot roll on {limb[2]!r} has no verified Kinora mapping')

    bind = skeleton.bind
    frames = {'rig_root': np.eye(4), 'rig_hips': bind[source.pelvis]}
    frames.update({handle: bind[bone] for handle, bone, _, _ in layout.fk})
    frames.update({handle: bind[bone] for handle, bone in layout.helpers})
    explicit_poles = {name: skeleton.point(point) for name, _, point in layout.poles}
    for _, _, handle, pole, start, middle, end, *_ in layout.limbs:
        frames[handle] = bind[end]
        point = explicit_poles.get(pole)
        if point is None:
            point = _pole(*(bind[name][:3, 3] for name in (start, middle, end)))
        frames[pole] = local_transform(np.eye(3), point)

    # Kinora draws a ring around X and a pad flat on Z, so these handles are turned from the frames of their bones.
    along = sum((np.abs(bind[bone][:3, :3].T @ (bind[tip][:3, 3] - bind[bone][:3, 3]))
                 for limb in layout.limbs for bone, tip in (limb[4:6], limb[5:7])), np.array([0, 1e-6, 0]))
    ring = local_transform(np.roll(np.eye(3), np.argmax(along), axis=0), np.zeros(3))
    shown = dict(frames)
    for name in ('rig_hips', *(fk[0] for fk in layout.fk), *(limb[2] for limb in layout.limbs)):
        shown[name] = frames[name] @ ring
    for kind, _, name, _, _, _, _, toe, *_ in layout.limbs:
        if kind == 'leg':
            ahead = (frames[toe] - frames[name])[:3, 3] * (1, 1, 0) if toe else np.zeros(3)
            length = np.linalg.norm(ahead)
            x, y, _ = ahead / length if length > 1e-3 else (1, 0, 0)
            shown[name] = local_transform(np.array([[x, -y, 0], [y, x, 0], [0, 0, 1]]), frames[name][:3, 3])

    def distance(bone, other):
        return float(np.linalg.norm(bind[bone][:3, 3] - bind[other][:3, 3]))

    fk_bones = {name: bone for name, bone, _, _ in layout.fk}
    following = {}  # The next bone of the chain of each FK handle.
    for _, bone, parent, _ in layout.fk:
        if parent in fk_bones:
            following.setdefault(parent, bone)

    def ring_size(name):
        bone = fk_bones[name]
        tips = [following[name]] if name in following else [b for b, up in skeleton.parents.items() if up == bone]
        if not tips and skeleton.parents[bone]:
            tips = [skeleton.parents[bone]]
        length = sum(distance(bone, tip) for tip in tips) / max(len(tips), 1)
        return max(1.5 * length, 0.25) if length > 1e-3 else 4.0  # Wider than long: a body is thicker than its bones.

    # The shares of a limb that Kinora gives the handles of its own IK.
    reach = {limb[2]: distance(limb[4], limb[5]) + distance(limb[5], limb[6]) for limb in layout.limbs}
    longest = max(reach.values(), default=32.0)
    handles, operations = [], []

    def handle(name, parent, group, shape, size, side='middle'):
        kind, target = parent
        parent_frame = shown[target] if kind == 'handle' else bind[target] if kind == 'bone' else np.eye(4)
        loc = np.linalg.solve(parent_frame, shown[name])
        handles.append(dict(id=name, name=name, group=group, parent=_ref(kind, target), spaces=[],
                            position=loc[:3, 3].tolist(), orientation=xyzw(loc[:3, :3]),
                            shape=shape, size=size, color={'side': side}))

    def target(ref, follower, keep_offset=False, weight=1.0):
        kind, name = ref
        matrix = shown[name] if kind == 'handle' else bind[name]
        # Without an offset the bone takes the frame that the handle has in SFM, not the turned one.
        rest = bind[follower] if keep_offset else frames[name] if kind == 'handle' else matrix
        offset = np.linalg.solve(matrix, rest)
        return dict(object=_ref(kind, name), weight=weight, position=offset[:3, 3].tolist(),
                    orientation=xyzw(offset[:3, :3]), scale=1.0)

    def constraint(operator_id, kind, follower, targets, name):
        operations.append(dict(id=operator_id, name=name, enabled=True,
                               kind='constraint', type=kind, follower=follower, targets=targets,
                               settings=_SETTINGS, weight=1.0))

    handle('rig_root', ('root', None), 'RigBody', 'pad', 0.5 * longest)
    # At the place of the pelvis: wider, so that both can be clicked.
    handle('rig_hips', ('handle', 'rig_pelvis'), 'RigBody', 'ring', 1.25 * ring_size('rig_pelvis'))
    toes = {limb[7] for limb in layout.limbs if limb[7]}
    for name, bone, parent, group in layout.fk:
        handle(name, ('handle', parent), group, 'ring', ring_size(name))
        if name not in toes:
            driver = 'rig_hips' if name == 'rig_pelvis' else name
            constraint(_operator_id('fk', layout.node_ids.get(name), bone), 'parent', bone,
                       [target(('handle', driver), bone)], name)
    for name, bone in layout.helpers:
        handle(name, ('bone', bone), 'RigHelpers', 'diamond', 0.03 * longest)
    for kind, limb, name, pole, start, middle, end, toe, pole_parent, group, _ in layout.limbs:
        side = {'L': 'left', 'R': 'right'}.get(limb, 'middle')
        handle(name, ('handle', 'rig_root'), group, 'pad' if kind == 'leg' else 'ring', 0.25 * reach[name], side)
        handle(pole, ('handle', pole_parent), group, 'diamond', 0.06 * reach[name], side)
        operations.append(dict(id=_operator_id('ik', layout.node_ids.get(name)), name=name,
                               enabled=True, kind='two_bone_ik',
                               bones=(start, middle, end), handle=name, pole={'handle': pole}, soft=0.0,
                               foot=None, weight=1.0, fk_ik=1.0, knee=0.0))
        if toe:
            bone = next(bone for name, bone, _, _ in layout.fk if name == toe)
            constraint(_operator_id('toe', layout.node_ids.get(toe)), 'parent', bone,
                       [target(('handle', toe), bone)], toe)
    for recipe, (kind, follower, targets, offset, *_) in zip(source.constraints, layout.constraints, strict=True):
        if kind not in {'point', 'orient', 'parent', 'aim'} or follower[0] != 'bone':
            raise ValueError(f'SFM rig: {kind} constraint on {follower[1]!r} has no equivalent Kinora operator')
        if kind == 'aim' and offset:
            raise ValueError(f'SFM rig: maintain-offset aim on {follower[1]!r} has no verified Kinora mapping')
        bone = follower[1]
        constraint(_operator_id('constraint', recipe.node_id), kind, bone,
                   [target(ref, bone, offset, weight) for ref, weight in targets], f'{kind} {bone}')
    hidden = set(source.hidden_bones)
    if source.hide_driven_bones:
        hidden.update(layout.driven_bones())
    for bone in hidden:
        skeleton.index(bone)
    return dict(model_id=model_id, handles=handles, operators=operations,
                overrides=[dict(bone=bone, hidden=True, name=None, group=None) for bone in sorted(hidden)])
