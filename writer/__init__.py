"""Kinora's native asset writer (`crates/kinora-model-writer`), one CPython 3.11+ stable ABI module per platform."""

import platform
import sys


if sys.platform not in {'linux', 'win32'} or platform.machine().lower() not in {'x86_64', 'amd64'}:
    raise ImportError(f'there is no Kinora writer for {sys.platform} {platform.machine()}')
if sys.platform == 'win32':
    from .windows._native import *
else:
    from .linux._native import *
