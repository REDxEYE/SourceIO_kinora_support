from dataclasses import dataclass
from filecmp import cmp
from hashlib import file_digest, sha256
from pathlib import Path
from uuid import UUID

import bpy
import numpy as np

from .bake import BakedMap, Baker


MAPS = (
    ('Base color', 'base_color', 'color'),
    ('Metallic', 'metallic', 'channel'),
    ('Roughness', 'roughness', 'channel'),
    ('Normal', 'normal', 'normal'),
    ('Occlusion', 'occlusion', 'channel'),
    ('Emission', 'emission_color', 'color'),
    ('Alpha', 'alpha', 'channel'),
    ('Transmission', 'transmission_weight', 'channel'),
    ('Thickness (m)', 'thickness', 'channel'),
)
# The same for the EyeRefract shader. An iris and a cornea are laid over the middle of the eye, once.
EYE_MAPS = (
    ('Iris', '$iris', 'iris'),
    ('Cornea', '$corneatexture', 'cornea'),
    ('Occlusion', '$ambientoccltexture', 'color'),
)
_WRITER_ROLES = {'iris': 'color', 'cornea': 'numbers'}


@dataclass(frozen=True, slots=True)
class KinoraMaterial:
    material: object
    params: dict
    textures: tuple
    resource_id: str
    shader: str | None = None  # None is PBR.


class Materials:
    def __init__(self, api, recipes, parent, writer, stage, source=None):
        """``source``: the linked parts of the model, for the materials that are baked."""
        self.api = api
        self.baker = Baker(source)
        self.bakes = None
        self.parent = parent
        self.writer = writer
        self.stage = stage
        self.records = []
        self.artifacts = []
        self.unresolved = set()
        self.bindings = {}
        self.lookup = {}
        self.slots_by_key = {}
        self.shaders = {}  # Record: the shader of its linked material.
        self.textures = set()
        self.texture_names = {}
        self._existing = {}
        for file in (parent / 'materials').glob('*.kmat2'):
            name = file.stem.casefold()
            self._existing[name] = file.stem if name not in self._existing else None
        ids = set()
        for row in recipes:
            if row.resource_id in ids:
                raise ValueError('Duplicate Kinora material resource ID; recreate the duplicate material node')
            ids.add(row.resource_id)
            material = row.material
            key = api.material_key(material)
            if key in self.bindings:
                raise ValueError(f'Multiple Kinora material nodes for {material.name!r}')
            self.bindings[key] = row
            self.lookup.setdefault(material.name.casefold(), []).append(key)
        # The first of the maps that share a texture, by ID, names it: computed pixels have no source node, and an
        # image node of an old file gets its ID only at the export, which a file that is not saved forgets.
        for row in sorted(self.bindings.values(), key=lambda row: row.resource_id):
            for field, role, value in row.textures:
                value, axes = self._unwrap(value, role)
                self.texture_names.setdefault((id(value), role, axes),
                                              f'tex_{UUID(row.resource_id).hex}_{field.lstrip("$")}')

    def _stage_material(self, base, payload):
        # The name stays the same, so that a model already exported shows the new version.
        relative = Path('materials', base + '.kmat2')
        staged = self.stage / relative
        staged.parent.mkdir(exist_ok=True)
        self.writer.write_material(staged, payload)
        existing = self.parent / relative
        if not existing.is_file() or not cmp(staged, existing, shallow=False):
            self.artifacts.append(relative)
        return base

    def _stage_baked(self, stem, value):
        fingerprint = f'{self.writer.__version__}:{sha256(self.baker.digest(value).encode()).hexdigest()}'
        relative = Path('textures', stem + '.ktx2')
        if self.writer.texture_fingerprint(self.parent / relative) == fingerprint:
            return
        staged = self.stage / relative
        staged.parent.mkdir(exist_ok=True)
        self.writer.write_texture(staged, dict(role=value.role, fingerprint=fingerprint,
                                               source=self._computed(self.bakes.pixels(value), value.role)))
        self.artifacts.append(relative)

    def _stage_texture(self, stem, role, source, axes):
        # The file tells what it was made from, so that an unchanged texture is not compressed again.
        digest = sha256(repr((role, axes, sorted((name, item) for name, item in source.items()
                                                 if name not in {'pixels', 'path'}))).encode())
        if source['kind'] == 'png':
            with source['path'].open('rb') as stream:
                digest.update(file_digest(stream, 'sha256').digest())
        else:
            digest.update(np.ascontiguousarray(source['pixels']).ravel())
        fingerprint = f'{self.writer.__version__}:{digest.hexdigest()}'
        relative = Path('textures', stem + '.ktx2')
        if self.writer.texture_fingerprint(self.parent / relative) == fingerprint:
            return
        payload = dict(role=_WRITER_ROLES.get(role, role), source=source, fingerprint=fingerprint)
        if axes:
            payload['clamp'] = axes
        staged = self.stage / relative
        staged.parent.mkdir(exist_ok=True)
        self.writer.write_texture(staged, payload)
        self.artifacts.append(relative)

    def _computed(self, value, role):
        """The pixels that texture nodes give."""
        if isinstance(value, self.api.ProceduralTexture):
            value = value.bake()
        if role == 'channel':
            if not isinstance(value, np.ndarray) or value.ndim != 2:
                raise ValueError('A grey input of a Kinora PBR Material takes one channel; '
                                 'put a Split Channels node before it, and before its Texture Clamp node')
            value = value[..., None]
        elif not isinstance(value, np.ndarray) or value.ndim != 3:
            raise ValueError('A color or Normal input of a Kinora material takes a texture; '
                             'put a Combine Channels node before a single channel')
        if not np.isfinite(value).all():
            raise ValueError('A computed texture contains invalid numbers')
        height, width, channels = value.shape
        # Equal bytes in RGB give BC4; floats would give an uncompressed 16-bit texture.
        pixels = np.full((height, width, 4), 255, dtype=np.uint8)
        pixels[..., :4 if channels == 4 else 3] = np.rint(np.clip(value, 0, 1) * 255)
        if role == 'iris' and (pixels[..., 3] == pixels[0, 0, 3]).all():
            pixels[..., 3] = 0  # The alpha is the noise of the cornea; a plain picture has none.
        # SourceIO's texture nodes work on the stored values of images, which are sRGB for colors.
        return dict(kind='rgba', width=width, height=height, pixels=pixels, dtype='u8', rows='bottom_up',
                    color_space='srgb' if role in {'color', 'iris'} else 'linear', alpha='straight')

    def _unwrap(self, value, role):
        """The texture and the axes that it is clamped on."""
        axes = ''
        if isinstance(value, self.api.ClampedTexture):
            value, axes = value.value, 'u' * value.clamp_u + 'v' * value.clamp_v
        return value, 'uv' if role in _WRITER_ROLES else axes

    def _texture(self, value, role):
        value, axes = self._unwrap(value, role)
        stem = self.texture_names[id(value), role, axes]
        if stem in self.textures:
            return stem
        if isinstance(value, BakedMap):
            self._stage_baked(stem, value)
            self.textures.add(stem)
            return stem
        plain = isinstance(value, (self.api.ImageSourceRecipe, self.api.ExternalTextureSourceRecipe))
        if plain and role in _WRITER_ROLES:
            source = self._computed(self.api.texture_pixels(value), role)
        elif role == 'channel' or not plain:
            source = self._computed(value, role)
        elif isinstance(value, self.api.ExternalTextureSourceRecipe):
            path = Path(bpy.path.abspath(value.path)).resolve(strict=True)
            if path.suffix.lower() != '.png' or not path.is_file():
                raise ValueError(f'{path}: external Kinora textures must be PNG files')
            source = dict(kind='png', path=path)
        else:
            image = value.image
            if image.source not in {'FILE', 'GENERATED'} or image.type not in {'IMAGE', 'UV_TEST'}:
                raise ValueError(f'{image.name}: expected an ordinary 2D Blender image')
            pixels = self.api.image_pixels(image)
            height, width = pixels.shape[:2]
            colorspace = image.colorspace_settings
            if role == 'color' and not (colorspace.is_data or colorspace.name in {'sRGB', 'Linear', 'Linear Rec.709'}):
                raise ValueError(f'{image.name}: export a PNG or use sRGB or Linear Rec.709 for color maps')
            if role != 'color' and image.is_float and colorspace.name == 'sRGB':
                raise ValueError(f'{image.name}: use Non-Color for float data and normal maps')
            if image.alpha_mode == 'NONE':
                pixels[..., 3] = 1
            source = dict(kind='rgba', width=width, height=height, pixels=pixels, dtype='f32', rows='bottom_up',
                          color_space='srgb' if role == 'color' and not image.is_float and colorspace.name == 'sRGB'
                          else 'linear', alpha='premultiplied' if image.alpha_mode == 'PREMUL' else 'straight')
        self._stage_texture(stem, role, source, axes)
        self.textures.add(stem)
        return stem

    def update_exported(self):
        """Stage the materials that the exported model has. Returns the names of the others."""
        skipped = []
        for key, row in self.bindings.items():
            if (self.parent / 'materials' / f'mat_{UUID(row.resource_id).hex}.kmat2').is_file():
                self.slot(row.material.name, key)
            else:
                skipped.append(row.material.name)
        return skipped

    def slot(self, name, key=None):
        if name is None:
            identity = None
        elif key is not None:
            identity = key
        else:
            linked = self.lookup.get(name.casefold(), ())
            if len(linked) > 1:
                raise ValueError(f'Skin material name {name!r} is ambiguous across Blender libraries')
            identity = linked[0] if linked else name.casefold()
        if identity in self.slots_by_key:
            return self.slots_by_key[identity]
        record = dict(name=name or 'Unassigned')
        recipe = self.bindings.get(identity)
        if recipe is not None:
            base = f'mat_{UUID(recipe.resource_id).hex}'
            params = recipe.params.copy()
            payload = dict(path=f'materials/{base}.vmt', params=params)
            if recipe.shader is not None:
                payload['shader'] = recipe.shader
            with self.baker.session([value for _, _, value in recipe.textures
                                     if isinstance(value, BakedMap)]) as self.bakes:
                for field, role, source in recipe.textures:
                    params[field if recipe.shader else field + '_map'] = dict(file=self._texture(source, role))
            stem = self._stage_material(base, payload)
            # The studio lists and watches only the materials of slots with a path.
            record.update(file=stem, path=payload['path'], requires_tangents=bool(
                params.keys() & {'normal_map', 'coat_normal_map', 'anisotropic_map'} or params.get('anisotropic')))
            self.shaders[len(self.records)] = recipe.shader
        elif name:
            stem = self._existing.get(name.casefold())
            if stem is None and name.casefold() in self._existing:
                raise ValueError(f'Ambiguous existing Kinora material {name!r}')
            stem = stem or name
            needs_tangents = (None if stem in {'.', '..'} or any(c in stem for c in '/\\:')
                              else self.writer.material_requires_tangents(self.parent, stem))
            if needs_tangents is None:
                self.unresolved.add(name)
            else:
                record.update(file=stem, requires_tangents=needs_tangents)
        index = len(self.records)
        self.records.append(record)
        self.slots_by_key[identity] = index
        return index

    def skins(self, slots, families):
        base = list(slots)
        if not families:
            return [base]
        keys = [name.casefold() for name in families[0].materials]
        if len(set(keys)) != len(keys):
            raise ValueError('The default skin family contains duplicate names')
        slot_by_name = {}
        for number, record in enumerate(base):
            name = self.records[record]['name'].casefold()
            if name in keys and name in slot_by_name:
                raise ValueError(f'Skin base material {name!r} matches multiple mesh slots')
            if name in slot_by_name:
                slot_by_name[name] = None
            else:
                slot_by_name[name] = number
        if missing := set(keys) - slot_by_name.keys():
            raise ValueError(f'Skin family names unused base slots: {", ".join(sorted(missing))}')
        skins = []
        for family in families:
            row = base.copy()
            for key, replacement in zip(keys, family.materials):
                folded = replacement.casefold()
                existing = slot_by_name.get(folded)
                if existing is None and folded in slot_by_name:
                    raise ValueError(f'Skin replacement {replacement!r} matches multiple mesh slots')
                row[slot_by_name[key]] = base[existing] if existing is not None else self.slot(replacement)
            skins.append(row)
        return skins
