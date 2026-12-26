"""Allow `python -m genre.cli <command>` execution."""

from __future__ import annotations

from . import main

raise SystemExit(main())
