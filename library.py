"""Where Kinora keeps its library, by the rules of its `kinora_folder.rs`, `discovery.rs` and `roots.rs`."""

from functools import cache
import json
import os
from pathlib import Path
import re
import sys

import bpy


SUFFIX = '.kmodel2'
_LABEL = 'kinora-root.json'
_OWN_ROOT = 'My models'


def _config_folder():
    if folder := os.environ.get('KINORA_CONFIG_DIR'):
        return Path(folder)
    if sys.platform == 'win32' and (folder := os.environ.get('APPDATA')):
        return Path(folder, 'Kinora')
    if folder := os.environ.get('XDG_CONFIG_HOME'):
        return Path(folder, 'kinora')
    return Path.home() / '.config' / 'kinora'


def _documents_folder():
    if sys.platform != 'win32':
        return Path.home() / 'Documents'
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                        r'Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders') as key:
        return Path(winreg.QueryValueEx(key, 'Personal')[0])


def _read_json(path):
    # Kinora falls back to its defaults for a file that it cannot read, too.
    try:
        data = json.loads(path.read_text('utf-8'))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _kinora_folder():
    if (folder := os.environ.get('KINORA_FOLDER', '')).strip():
        return Path(folder)
    folder = _read_json(_config_folder() / 'settings.json').get('kinora_folder')
    if isinstance(folder, str) and folder.strip():
        return Path(folder.strip())
    return _documents_folder() / 'Kinora'


@cache  # The node draws it on every redraw; the operators clear it.
def models_folder():
    """The `models` folder of the library root for a person's own models, which may not exist yet."""
    library = _kinora_folder() / 'Library'
    if not (library / _OWN_ROOT / _LABEL).is_file():
        for label in sorted(library.glob(f'*/{_LABEL}'), key=lambda file: file.parent.name.casefold()):
            data = _read_json(label)
            if data.get('format') == 1 and data.get('source') is None:
                return label.parent / 'models'
    return library / _OWN_ROOT / 'models'


def ensure_root(path):
    """Label the default root of the model `path`: without the label Kinora does not look into it."""
    models = models_folder()
    if path.is_relative_to(models):
        try:
            with open(models.parent / _LABEL, 'x', encoding='utf-8') as file:
                file.write('{"format":1}')
        except FileExistsError:
            pass


def destination(model):
    """The model file for the text of the node: a full path, or a name in the default library."""
    model = model.strip()
    if not model:
        raise ValueError('Enter a model name, or choose a .kmodel2 file')
    if model.startswith('//') or os.path.isabs(model):
        path = Path(bpy.path.abspath(model)).absolute()
        if path.suffix != SUFFIX:
            raise ValueError('The destination must use the .kmodel2 extension')
    else:
        parts = model.replace('\\', '/').removesuffix(SUFFIX).split('/')
        if any(not part.strip('. ') or part != part.strip() or part.endswith('.')
               or re.search(r'[<>:"|?*\x00-\x1f]', part) for part in parts):
            raise ValueError(f'{model!r} is not a model name; use a name such as "props/lamp", or a full path')
        path = models_folder().joinpath(*parts, parts[-1] + SUFFIX)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError('The destination file and model folder must not be symlinks')
    return path


def shorten(path):
    """The text of the node for a chosen file: its name if that leads into the default library."""
    models = models_folder()
    if path.is_relative_to(models):
        folder = path.parent if path.parent.name == path.stem else path.parent / path.stem
        # A file directly in `models` gets its own folder, as each model of a library has one.
        if path.parent in (models, folder):
            return folder.relative_to(models).as_posix()
    return str(path)
