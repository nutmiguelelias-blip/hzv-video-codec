"""Console entry points for the HZV Video Codec (`hzv` and `hzv-studio`).

Co-Creator & Orchestrator: Miguel Elías Flores
License: Apache-2.0
"""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = pathlib.Path(__file__).resolve().parent
_ROOT_DIR = _SRC_DIR.parent


def _ensure_paths() -> None:
    root_s = str(_ROOT_DIR)
    src_s = str(_SRC_DIR)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    if src_s not in sys.path:
        sys.path.insert(0, src_s)


def main_cli() -> int:
    """Delegate `hzv` CLI invocations to `hzv_engine.main()`."""
    _ensure_paths()
    import hzv_engine  # noqa: PLC0415

    return int(hzv_engine.main())


def main_gui() -> int:
    """Delegate `hzv-studio` invocations to `hzv_gui.main()`."""
    _ensure_paths()
    import hzv_gui  # noqa: PLC0415

    return int(hzv_gui.main())


if __name__ == "__main__":
    raise SystemExit(main_cli())
