from dataclasses import dataclass, replace
from filecmp import cmp
from hashlib import blake2b, file_digest
from pathlib import Path
from shutil import copyfile
from uuid import UUID, uuid5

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
    def __init__(self, api, recipes, parent, writer, stage, source=None, imported=None):
        """``source``: the linked parts of the model, for the materials that are baked. ``imported``: the digest of each
        texture that came from a file of Kinora to that file and its fingerprint."""
        self.api = api
        self.baker = Baker(source)
        self.imported = imported or {}
        self.bakes = None
        self.parent = parent
        self.writer = writer
        self.stage = stage
        self.records = []
        self.artifacts = []
        self.unresolved = set()
        self.bindings = {}
        self.whole = {}  # Material key of a split material: its resource ID.
        self.origins = {}  # Record of a tile: the name of the whole material and the tile.
        self.udims = {}  # Material key: the tiles that it is split into, and the name for each.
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
            if key in self.bindings or key in self.udims:
                raise ValueError(f'Multiple Kinora material nodes for {material.name!r}')
            self.lookup.setdefault(material.name.casefold(), []).append(key)
            udims = self.baker.udims(material) if any(isinstance(value, BakedMap) for *_, value in row.textures) else ()
            if not udims:
                self.bindings[key] = row
                continue
            # Kinora has no UDIMs: each tile gets a material of its own.
            self.whole[key] = row.resource_id
            self.udims[key] = {udim: f'{material.name}_{udim}' for udim in udims}
            for udim in udims:
                self.bindings[key, udim] = replace(
                    row, resource_id=uuid5(UUID(row.resource_id), str(udim)).hex,
                    textures=tuple((field, role, value.on(udim) if isinstance(value, BakedMap) else value)
                                   for field, role, value in row.textures))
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
        fingerprint = f'{self.writer.__version__}:{blake2b(self.baker.digest(value).encode(), digest_size=32).hexdigest()}'
        relative = Path('textures', stem + '.ktx2')
        if self.writer.texture_fingerprint(self.parent / relative) == fingerprint:
            return
        staged = self.stage / relative
        staged.parent.mkdir(exist_ok=True)
        if found := self.baker.image(value):
            image, channel, _ = found
            pixels = self.api.texture_pixels(self.api.ImageSourceRecipe(image))
            if channel is not None:
                pixels = (pixels[..., :3] @ np.float32((0.2126, 0.7152, 0.0722)) if channel == 'grey'
                          else pixels[..., channel])
            source = self._computed(pixels, value.role)
        else:
            source = self._computed(self.bakes.pixels(value), value.role)
        self.writer.write_texture(staged, dict(role=value.role, fingerprint=fingerprint, source=source))
        self.artifacts.append(relative)

    @staticmethod
    def _digest(role, source, axes):
        """What a texture is made from."""
        # BLAKE2b: the pixels of a 4K texture are hundreds of MB, which Blender's SHA-256 reads at ~60 MB/s. 256 bits:
        # the writer takes fingerprints of at most 128 characters.
        digest = blake2b(repr((role, axes, sorted((name, item) for name, item in source.items()
                                                 if name not in {'pixels', 'path'}))).encode(), digest_size=32)
        if source['kind'] == 'png':
            with source['path'].open('rb') as stream:
                digest.update(file_digest(stream, 'blake2b').digest())
        else:
            digest.update(np.ascontiguousarray(source['pixels']).ravel())
        return digest.hexdigest()

    def texture_digest(self, value, role):
        value, axes = self._unwrap(value, role)
        return self._digest(role, self._source(value, role), axes)

    def _keep_imported(self, relative, digest):
        """Use the file that an unchanged texture was imported from: to compress it again would make it worse."""
        path, fingerprint = self.imported.get(digest, (None, None))
        if path is None or not Path(path).is_file() or self.writer.texture_fingerprint(path) != fingerprint:
            return False
        target = self.parent / relative
        if not target.is_file() or not cmp(path, target, shallow=False):
            staged = self.stage / relative
            staged.parent.mkdir(exist_ok=True)
            copyfile(path, staged)
            self.artifacts.append(relative)
        return True

    def _stage_texture(self, stem, role, source, axes):
        # The file tells what it was made from, so that an unchanged texture is not compressed again.
        digest = self._digest(role, source, axes)
        fingerprint = f'{self.writer.__version__}:{digest}'
        relative = Path('textures', stem + '.ktx2')
        if self._keep_imported(relative, digest):
            return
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
        else:
            self._stage_texture(stem, role, self._source(value, role), axes)
        self.textures.add(stem)
        return stem

    def _source(self, value, role):
        """The picture of a linked texture, as the writer takes it."""
        plain = isinstance(value, (self.api.ImageSourceRecipe, self.api.ExternalTextureSourceRecipe))
        if plain and role in _WRITER_ROLES:
            return self._computed(self.api.texture_pixels(value), role)
        if role == 'channel' or not plain:
            return self._computed(value, role)
        if isinstance(value, self.api.ExternalTextureSourceRecipe):
            path = Path(bpy.path.abspath(value.path)).resolve(strict=True)
            if path.suffix.lower() != '.png' or not path.is_file():
                raise ValueError(f'{path}: external Kinora textures must be PNG files')
            return dict(kind='png', path=path)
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
        return dict(kind='rgba', width=width, height=height, pixels=pixels, dtype='f32', rows='bottom_up',
                    color_space='srgb' if role == 'color' and not image.is_float and colorspace.name == 'sRGB'
                    else 'linear', alpha='premultiplied' if image.alpha_mode == 'PREMUL' else 'straight')

    def split_names(self):
        """The resource ID of each material that is split by its tiles: the name and the resource ID of each part."""
        result = {}
        for key, names in self.udims.items():
            result[self.whole[key]] = [(name, self.bindings[key, udim].resource_id) for udim, name in names.items()]
        return result

    def _name(self, key):
        if isinstance(key, tuple) and key[0] in self.udims:
            return self.udims[key[0]][key[1]]
        return self.bindings[key].material.name

    def update_exported(self):
        """Stage the materials that the exported model has. Returns the names of the others."""
        skipped = []
        for key, row in self.bindings.items():
            if (self.parent / 'materials' / f'mat_{UUID(row.resource_id).hex}.kmat2').is_file():
                self.slot(self._name(key), key)
            else:
                skipped.append(self._name(key))
        return skipped

    def slot(self, name, key=None, udim=None):
        """The record of a material: by its key, or by its name with the tile of the faces for one with UDIMs."""
        if name is None:
            identity = None
        elif key is not None:
            identity = key
        else:
            linked = self.lookup.get(name.casefold(), ())
            if len(linked) > 1:
                raise ValueError(f'Skin material name {name!r} is ambiguous across Blender libraries')
            identity = linked[0] if linked else name.casefold()
            if identity in self.udims:
                if udim not in self.udims[identity]:
                    raise ValueError(f'{name}: this skin has no UDIM tile {udim or 1001} for the faces that it is put on')
                identity = identity, udim
                name = self._name(identity)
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
                    if field == 'normal' and isinstance(source, BakedMap) and (found := self.baker.image(source)):
                        params['normal_strength'] = found[2]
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
        if recipe is not None and isinstance(identity, tuple) and identity[0] in self.udims:
            self.origins[index] = recipe.material.name, identity[1]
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
        # A material with UDIMs has a slot for each tile.
        places = {}
        for number, record in enumerate(base):
            name, udim = self.origins.get(record, (self.records[record]['name'], None))
            own = places.setdefault(name.casefold(), {})
            if name.casefold() in keys and udim in own:
                raise ValueError(f'Skin base material {name!r} matches multiple mesh slots')
            own[udim] = None if udim in own else number
        if missing := set(keys) - places.keys():
            raise ValueError(f'Skin family names unused base slots: {", ".join(sorted(missing))}')
        skins = []
        for family in families:
            row = base.copy()
            for key, replacement in zip(keys, family.materials):
                there = places.get(replacement.casefold(), {})
                for udim, number in places[key].items():
                    if udim in there and there[udim] is None:
                        raise ValueError(f'Skin replacement {replacement!r} matches multiple mesh slots')
                    row[number] = base[there[udim]] if udim in there else self.slot(replacement, udim=udim)
            skins.append(row)
        return skins
