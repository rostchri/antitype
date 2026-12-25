"""Pytest bootstrap: stub macOS/MLX-only modules so the suite runs on Linux (CI, containers).

On macOS (the real target) nothing is stubbed. On any other platform the pyobjc and MLX
packages cannot be installed, so their imports are replaced by MagicMock modules. Tests that
need real MLX/Quartz behaviour must not rely on these stubs.
"""

from __future__ import annotations

import sys
import types
from unittest import mock

_STUBBED_MODULES = (
    "AppKit",
    "ApplicationServices",
    "Quartz",
    "mlx",
    "mlx.core",
    "mlx_whisper",
    "mlx_whisper.audio",
    "mlx_whisper.decoding",
    "mlx_whisper.transcribe",
    "mlx_audio",
    "mlx_audio.tts",
    "mlx_audio.tts.utils",
)


def _install_stubs() -> list[str]:
    installed: list[str] = []
    for name in _STUBBED_MODULES:
        if name in sys.modules:
            continue
        try:
            __import__(name)
            continue
        except ImportError:
            pass
        module = types.ModuleType(name)
        module.__path__ = []  # type: ignore[attr-defined]  # behave like a package
        module.__getattr__ = lambda attr, _n=name: mock.MagicMock(name=f"{_n}.{attr}")  # type: ignore[attr-defined]
        sys.modules[name] = module
        installed.append(name)
    return installed


if sys.platform != "darwin":
    STUBBED = _install_stubs()
else:
    STUBBED = []
