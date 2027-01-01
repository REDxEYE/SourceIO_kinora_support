"""Source 1 flexes as a Kinora face, as studiomdl compiles them (AddCombination, AddBodyFlexFetchRule, write.cpp)."""

import ast

import numpy as np

from .correctives import Transform


_BINARY = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div'}


class Face:
    def __init__(self, api, captures, entries, advanced, correctives, specs):
        """``captures``: geometry key to its capture, with the shapes that the flex rules derive."""
        self.api = api
        self.controllers = []
        self.controls = []
        self.descs = []
        self.rules = []
        self.morphs = []
        self.pose_inputs = []
        self._pose_places = {}
        self._correctives = correctives
        self._specs = specs
        self._places = {}
        self._descs = {}
        self._setups = {key: api.flex_setup(capture, entries.get(key), advanced.get(key))
                        for key, capture in captures.items()}
        # Eyelids look for the up-down controller of the eyes in the whole model, so all controllers come first.
        for key, setup in self._setups.items():
            if setup is None:
                continue
            rules = correctives.get(key, {})
            replaced, required = set(), set()
            if rules:
                remaining = {shape.name.casefold() for mesh in captures[key].meshes for shape in mesh.shapes
                             if (mesh.name, shape.name) not in rules}
                overridden = {shape.casefold() for _, shape in rules} - remaining
                if setup.rules:
                    for kind, flex, expr in setup.rules:
                        places = replaced if flex.casefold() in overridden else required
                        if kind == 'expression':
                            places.update((match[1] or match[2]).casefold() for match in api.FLEX_REFERENCE.finditer(expr))
                        elif kind != 'local':
                            places.add(flex.casefold())
                else:
                    replaced = overridden
                    required = remaining | {part for shape in remaining for part in shape.split('_')}
            for control in setup.controls:
                if replaced:
                    slots = {control.name.casefold(), *(raw.casefold() for raw in control.raw)}
                    if slots & replaced and not slots & required:
                        continue
                if setup.rules:
                    self._controller(control.name, control.minimum, control.maximum, 'default')
                else:
                    self._remapped(control)

    def add_eye_controllers(self):
        """The sliders that turn the eyes, in degrees; 45 is the range that SourceIO gives them."""
        for name in ('eyes_updown', 'eyes_rightleft'):
            if name not in self._places:
                self._controller(name, -45.0, 45.0, 'eyes')

    def _controller(self, name, low, high, kind):
        place = self._places.setdefault(name.casefold(), len(self.controllers))
        if place == len(self.controllers):
            self.controllers.append(dict(name=name, kind=kind, min=low, max=high))
        elif (self.controllers[place]['min'], self.controllers[place]['max']) != (low, high):
            raise ValueError(f'Flex controller {name!r} has different ranges in two meshes of the model; '
                             'use one Flex rules node for both, or rename it')
        return place

    def _remapped(self, control):
        """The controllers of a control that drives shapes by their names; its own range does not count here."""
        count = len(control.raw)
        remap = ('eyelid' if control.eyelid else 'passthrough' if count < 2 else 'two_way' if count == 2 else 'n_way')
        low = -1.0 if remap in {'two_way', 'eyelid'} else 0.0
        ui = dict(name=control.name, remap=remap, stereo=control.stereo)
        for slot, prefix in (('right', 'right_'), ('left', 'left_')) if control.stereo else (('controller', ''),):
            ui[slot] = self._controller(prefix + control.name, low, 1.0, prefix + control.name)
        if remap in {'n_way', 'eyelid'}:
            ui['value'] = self._controller('multi_' + control.name, -1.0, 1.0, 'multi_' + control.name)
        if remap == 'eyelid':
            self._controller('blink', 0.0, 1.0, 'blink')
        if ui not in self.controls:
            self.controls.append(ui)

    def _desc(self, name, ops):
        """Meshes share a flex only when they drive it alike; studiomdl lets the last rule of a name win for all."""
        key = name.casefold(), repr(ops)
        if key not in self._descs:
            self._descs[key] = len(self.descs)
            self.rules.append(dict(flex=len(self.descs), ops=ops))
            self.descs.append(name)
        return self._descs[key]

    def _expression(self, flex, expression):
        names = []

        def token(match):
            names.append(match[1] or match[2])
            return f' _{len(names) - 1} '

        def compiled(node):
            if isinstance(node, ast.Constant):
                return [{'const': float(node.value)}]
            if isinstance(node, ast.Name):
                return [{'fetch1': self._places[names[int(node.id[1:])].casefold()]}]
            if isinstance(node, ast.UnaryOp):
                return compiled(node.operand) + (['neg'] if isinstance(node.op, ast.USub) else [])
            if isinstance(node, ast.BinOp):
                return [*compiled(node.left), *compiled(node.right), _BINARY[type(node.op)]]
            if isinstance(node, ast.Call) and len(node.args) == 2 and not node.keywords:
                return [*compiled(node.args[0]), *compiled(node.args[1]), node.func.id]
            raise ValueError(f'Flex {flex!r}: min and max take two values in {expression!r}')

        # flex_setup has checked the names, functions and operators.
        return compiled(ast.parse(self.api.FLEX_REFERENCE.sub(token, expression).strip(), mode='eval').body)

    def _fetch(self, control, local, side):
        place = self._places[((side if control.stereo else '') + control.name).casefold()]
        count = len(control.raw)
        if control.eyelid:
            updown = self._places.get((control.eyes_up_down or 'eyes_updown').casefold(), -1)
            return [{'const': float(updown)}, {'const': float(self._places['blink'])}, {'const': float(place)},
                    {'dme_upper_eyelid' if local else 'dme_lower_eyelid':
                     self._places[f'multi_{control.name}'.casefold()]}]
        if count == 1:
            return [{'fetch1': place}]
        if count == 2:
            return [{'two_way1' if local else 'two_way0': place}]
        step = 2 / (count - 1)
        peak = local * step - 1
        ramp = [-11.0 if local == 0 else peak - step, -10.0 if local == 0 else peak,
                10.0 if local == count - 1 else peak, 11.0 if local == count - 1 else peak + step]
        return [*({'const': value} for value in ramp),
                {'const': float(self._places[f'multi_{control.name}'.casefold()])}, {'n_way': place}]

    def _combination(self, setup, shape):
        """The descriptor of a shape such as A_B, driven by the product of its parts, and its right side if stereo;
        None for a shape that no control drives."""
        raws = {raw: (control, local) for control in setup.controls for local, raw in enumerate(control.raw)}
        parts = shape.split('_')
        if any(part not in raws for part in parts):
            return None

        def ops(side):
            result = [op for part in parts for op in self._fetch(*raws[part], side)]
            if len(parts) > 1:
                result.append({'combo': len(parts)})
            for dominators, suppressed in setup.dominators:
                if (dominators and suppressed and set(suppressed) <= set(parts)
                        and all(raw in raws for raw in dominators)):
                    result += [op for raw in dominators for op in self._fetch(*raws[raw], side)]
                    result.append({'dominate': len(dominators)})
            return result

        if any(raws[part][0].stereo for part in parts):
            return self._desc(shape + 'L', ops('left_')), self._desc(shape + 'R', ops('right_'))
        return self._desc(shape, ops('')), None

    def _ruled(self, setup, shape):
        for kind, flex, expression in setup.rules:
            if flex.casefold() == shape.casefold() and kind != 'local':
                if kind == 'expression':
                    return self._desc(shape, self._expression(flex, expression)), None
                if flex.casefold() not in self._places:
                    raise ValueError(f'Flex {flex!r} passes through a controller that does not exist')
                return self._desc(shape, [{'fetch1': self._places[flex.casefold()]}]), None
        return None

    def _pose_ops(self, rule):
        for op in rule:
            if isinstance(op, Transform):
                place = self._pose_places.get(op)
                if place is None:
                    payload = self._specs[op]
                    token = tuple(payload.values())
                    place = self._pose_places.get(token)
                    if place is None:
                        place = self._pose_places[token] = len(self.pose_inputs)
                        self.pose_inputs.append(payload)
                    self._pose_places[op] = place
                yield {'fetch_pose': place}
            else:
                yield op

    def add_mesh(self, key, mesh, deltas):
        """Add the morphs of a mesh; ``deltas(shape)`` gives the moved vertices, their source vertices and changes."""
        setup = self._setups[key]
        for shape in mesh.shapes:
            rule = self._correctives.get(key, {}).get((mesh.name, shape.name))
            descs = (self._ruled if setup.rules else self._combination)(setup, shape.name) if rule is None else None
            if descs is None and rule is None:
                raise ValueError(f'{mesh.name}: no flex controller or rule drives shape key {shape.name!r}; '
                                 'add one, or mute the shape key')
            vertices, sources, positions, normals = deltas(shape)
            if not len(vertices):
                continue
            desc, pair = descs if rule is None else (self._desc(shape.name, list(self._pose_ops(rule))), None)
            morph = dict(flex_desc=desc, vertices=vertices, positions=positions, normals=normals)
            if pair is not None:
                morph['pair'] = pair
                morph['sides'] = np.rint(np.asarray(self.api.stereo_balance(mesh))[sources] * 255).astype(np.uint8)
            if wrinkle := setup.wrinkle_scales.get((mesh.name, shape.name)):
                lengths = np.linalg.norm(positions, axis=1)
                morph['wrinkles'] = np.asarray(lengths * wrinkle / max(lengths.max(), 1e-12), dtype=np.float32)
            self.morphs.append(morph)

    def payload(self):
        """The face, or None without flexes. Controllers that no control sets yet get sliders, left_X with right_X
        as one stereo slider X."""
        if not self.controllers and not self.rules:
            return None
        used = {control[slot] for control in self.controls for slot in ('controller', 'left', 'right', 'value')
                if slot in control}
        taken = {control['name'].casefold() for control in self.controls} | self._places.keys()
        controls = list(self.controls)
        for place, controller in enumerate(self.controllers):
            if place in used:
                continue
            used.add(place)
            side, _, stem = controller['name'].partition('_')
            other = {'left': 'right', 'right': 'left'}.get(side)
            partner = self._places.get(f'{other}_{stem}'.casefold())
            if stem and partner is not None and partner not in used and stem.casefold() not in taken:
                used.add(partner)
                taken.add(stem.casefold())
                controls.append({'name': stem, 'remap': 'passthrough', 'stereo': True, side: place, other: partner})
            else:
                controls.append(dict(name=controller['name'], remap='passthrough', stereo=False, controller=place))
        return dict(flex_descs=self.descs, controllers=self.controllers, controls=controls, rules=self.rules,
                    morphs=self.morphs, **({'pose_inputs': self.pose_inputs} if self.pose_inputs else {}))
