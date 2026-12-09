"""Pytest session bootstrap for Windows DLL load-order safety.

On Windows, importing ``pyarrow`` / ``lance`` before ``mujoco`` avoids occasional
native DLL initialization conflicts when pytest collects tests in arbitrary order.
"""

from __future__ import annotations

try:
    import pyarrow  # noqa: F401
except Exception:
    pass

try:
    import lance  # noqa: F401
except Exception:
    pass
