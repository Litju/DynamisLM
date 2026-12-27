"""Module entrypoint for ``python -m projects.football``."""

from __future__ import annotations

from projects.football.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
