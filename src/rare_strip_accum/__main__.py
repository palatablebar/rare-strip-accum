"""Package execution entrypoint for `python3 -m rare_strip_accum`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main


def _resolve_default_args(argv: Sequence[str] | None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw:
        return raw
    default_cmd = os.environ.get("RARE_STRIP_DEFAULT_CMD", "demo").strip()
    if default_cmd in {"demo", "bench", "fault-replay", "warning-replay", "serve"}:
        return [default_cmd]
    return ["demo"]


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Normalize exit code and invoke the CLI dispatcher cleanly."""
    args = _resolve_default_args(argv)
    try:
        return int(main(args))
    except KeyboardInterrupt:
        return 130
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
