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


def _straightened(point, start, middle, end):
    """A pole that is meant to be in the plane of its limb, put exactly there: Kinora turns the limb at rest toward a
    pole that is off it. One that is more than 2 degrees off is left, as somebody wants it there."""
    axis = (end - start) / max(np.linalg.norm(end - start), 1e-9)
    normal = np.cross(axis, middle - start)
    if np.linalg.norm(normal) < 1e-3 * np.linalg.norm(middle - start):
        return point
    normal /= np.linalg.norm(normal)
    offset = (point - start) @ normal
    return point - normal * offset if abs(offset) < 0.035 * ((point - start) @ np.cross(normal, axis)) else point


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
    # A newer rig exposes only its revision and model ID; replacing it is explicit.
    for old in existing.get('operators', ()):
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


def check_kept_rig(rig, model_id, bones):
    """Raise unless a rig file that stays as it is still fits the exported model."""
    if rig['model_id'] != model_id:
        raise ValueError('The existing rig belongs to another model; tick Replace existing rig')
    missing = set()

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {'bone', 'bones', 'follower', 'toe', 'from', 'hand'}:
                    names = item if isinstance(item, list) else [item]
                    missing.update(name for name in names if name and name.casefold() not in bones)
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit([rig['handles'], rig['operators'], rig['overrides']])
    if missing:
        raise ValueError(f'The existing rig uses bones that the model no longer has: {", ".join(sorted(missing))}; '
                         'tick Replace existing rig')


def _paw_foot(skeleton, vertices, pelvis, tarsus, toe):
    """The frame of the handle of a paw at rest, at the ball of the foot, and the points on the ground that it rolls
    and banks on, from the part of the mesh that its toes hold."""
    bind = skeleton.bind
    ball = bind[toe][:3, 3]
    ahead = (ball - bind[tarsus][:3, 3]) * (1, 1, 0)
    length = np.linalg.norm(ahead)
    x = ahead / length if length > 1e-3 else np.array([1.0, 0, 0])
    below = {toe}
    for bone in skeleton.parents:  # Parents come first.
        if skeleton.parents[bone] in below:
            below.add(bone)
    held = np.isin(vertices['joints'], [skeleton.index(bone) for bone in below]) * vertices['weights']
    points = np.concatenate((vertices['positions'][held.sum(axis=1) >= 0.5], [bind[bone][:3, 3] for bone in below]))
    y = np.cross((0, 0, 1), x)
    frame = local_transform(np.column_stack((x, y, (0, 0, 1))), ball)
    points = (points - ball) @ frame[:3, :3]
    tip = float(points[:, 0].max())
    if tip < 1e-2:
        raise ValueError(f'Kinora Paw: nothing of the mesh lies ahead of the toe bone {toe!r}')
    ground = float(points[:, 2].min())
    # The sole: what is on the ground but for claws and folds that are a little higher.
    sole = points[points[:, 2] <= ground + 0.2 * max(-ground, 0.1 * tip)]
    sides = float(sole[:, 1].min()), float(sole[:, 1].max())
    inner, outer = sides if (ball - bind[pelvis][:3, 3]) @ y >= 0 else reversed(sides)
    return frame, dict(toe=None, pivot='ball', heel=(float(sole[:, 0].min()), 0.0, ground), ball=(0.0, 0.0, 0.0),
                       tip=(tip, 0.0, ground), inner=(0.0, inner, ground), outer=(0.0, outer, ground),
                       break_angle=30.0, roll=0.0, bank=0.0)


def encode_rig(api, source, skeleton, model_id, attachments, paws=(), vertices=None):
    """``paws``: the leg recipes that stand on their toes. ``vertices``: those of the model, for the feet of paws."""
    if not skeleton.bones:
        raise ValueError('SFM rig requires an exported armature')
    layout = api.resolve_rig(source, skeleton.parents)
    if layout.curls:
        raise ValueError('SFM rig: finger curl sliders have no equivalent Kinora operator')
    attach_names = {item['name'].casefold() for item in attachments}
    toe_bones = {name: bone for name, bone, _, _ in layout.fk}
    # Handle of the foot: the frame and the foot of a paw.
    feet = {limb[2]: _paw_foot(skeleton, vertices, source.pelvis, limb[6], toe_bones[limb[7]])
            for chain, limb in zip(source.chains, layout.limbs, strict=True) if any(chain is paw for paw in paws)}
    # The paw itself turns the toe, so what hangs from the toe control of the leg hangs from the bone.
    stand_in = {limb[7]: ('bone', toe_bones[limb[7]]) for limb in layout.limbs if limb[2] in feet}
    stand_in.update({name: ('bone', bone) for name, bone in layout.helpers
                     if any(limb[6] == bone and limb[2] in feet for limb in layout.limbs)})
    for limb in layout.limbs:
        if limb[2] not in feet and source.foot_roll and limb[10].casefold() in attach_names:
            raise ValueError(f'SFM rig: foot roll on {limb[2]!r} has no verified Kinora mapping')

    bind = skeleton.bind
    frames = {'rig_root': np.eye(4), 'rig_hips': bind[source.pelvis]}
    frames.update({handle: bind[bone] for handle, bone, _, _ in layout.fk})
    frames.update({handle: bind[bone] for handle, bone in layout.helpers})
    explicit_poles = {name: skeleton.point(point) for name, _, point in layout.poles}
    for _, _, handle, pole, start, middle, end, *_ in layout.limbs:
        frames[handle] = bind[end]
        point = explicit_poles.get(pole)
        joints = [bind[name][:3, 3] for name in (start, middle, end)]
        point = _pole(*joints) if point is None else _straightened(point, *joints)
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
    shown.update({name: frame for name, (frame, _) in feet.items()})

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
    exported = skeleton.export_name

    def handle(name, parent, group, shape, size, side='middle'):
        kind, target = stand_in.get(parent[1], parent)
        parent_frame = shown[target] if kind == 'handle' else bind[target] if kind == 'bone' else np.eye(4)
        loc = np.linalg.solve(parent_frame, shown[name])
        handles.append(dict(id=name, name=name, group=group,
                            parent=_ref(kind, exported(target) if kind == 'bone' else target), spaces=[],
                            position=loc[:3, 3].tolist(), orientation=xyzw(loc[:3, :3]),
                            shape=shape, size=size, color={'side': side}))

    def target(ref, follower, keep_offset=False, weight=1.0):
        kind, name = stand_in.get(ref[1], ref)
        matrix = shown[name] if kind == 'handle' else bind[name]
        # Without an offset the bone takes the frame that the handle has in SFM, not the turned one.
        rest = bind[follower] if keep_offset else frames[name] if kind == 'handle' else matrix
        offset = np.linalg.solve(matrix, rest)
        return dict(object=_ref(kind, exported(name) if kind == 'bone' else name), weight=weight,
                    position=offset[:3, 3].tolist(),
                    orientation=xyzw(offset[:3, :3]), scale=1.0)

    def constraint(operator_id, kind, follower, targets, name):
        operations.append(dict(id=operator_id, name=name, enabled=True,
                               kind='constraint', type=kind, follower=exported(follower), targets=targets,
                               settings=_SETTINGS, weight=1.0))

    handle('rig_root', ('root', None), 'RigBody', 'pad', 0.5 * longest)
    # At the place of the pelvis: wider, so that both can be clicked.
    handle('rig_hips', ('handle', 'rig_pelvis'), 'RigBody', 'ring', 1.25 * ring_size('rig_pelvis'))
    toes = {limb[7] for limb in layout.limbs if limb[7]}
    toe_handles = {toe_bones[name]: name for name in toes}
    after_paws = []
    for name, bone, parent, group in layout.fk:
        if name in stand_in:
            continue
        handle(name, ('handle', parent), group, 'ring', ring_size(name))
        if name not in toes:
            driver = 'rig_hips' if name == 'rig_pelvis' else name
            constraint(_operator_id('fk', layout.node_ids.get(name), bone), 'parent', bone,
                       [target(('handle', driver), bone)], name)
            above = skeleton.parents[bone]
            while above is not None and stand_in.get(toe_handles.get(above)) is None:
                above = skeleton.parents[above]
            if above is not None:
                after_paws.append(operations.pop())
    for name, bone in layout.helpers:
        if name in stand_in:
            continue
        handle(name, ('bone', bone), 'RigHelpers', 'diamond', 0.03 * longest)
    for kind, limb, name, pole, start, middle, end, toe, pole_parent, group, _ in layout.limbs:
        side = {'L': 'left', 'R': 'right'}.get(limb, 'middle')
        handle(name, ('handle', 'rig_root'), group, 'pad' if kind == 'leg' else 'ring', 0.25 * reach[name], side)
        handle(pole, ('handle', pole_parent), group, 'diamond', 0.06 * reach[name], side)
        if name in feet:
            operations.append(dict(id=_operator_id('paw', layout.node_ids.get(name)), name=name, enabled=True,
                                   kind='paw', bones=tuple(map(exported, (start, middle, end, toe_bones[toe]))),
                                   handle=name,
                                   pole={'handle': pole}, soft=0.05, foot=feet[name][1], weight=1.0, fk_ik=1.0,
                                   knee=0.0, heel=0.0))
            continue
        operations.append(dict(id=_operator_id('ik', layout.node_ids.get(name)), name=name,
                               enabled=True, kind='two_bone_ik',
                               bones=tuple(map(exported, (start, middle, end))), handle=name,
                               pole={'handle': pole}, soft=0.0,
                               foot=None, weight=1.0, fk_ik=1.0, knee=0.0))
        if toe:
            bone = next(bone for name, bone, _, _ in layout.fk if name == toe)
            constraint(_operator_id('toe', layout.node_ids.get(toe)), 'parent', bone,
                       [target(('handle', toe), bone)], toe)
    operations.extend(after_paws)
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
                overrides=[dict(bone=exported(bone), hidden=True, name=None, group=None) for bone in sorted(hidden)])
