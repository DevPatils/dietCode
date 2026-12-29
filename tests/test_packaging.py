"""What ends up in the wheel.

The rest of the suite imports from the checkout, so it cannot notice a package
that was never shipped. 0.7.0 went out that way and could not start.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_every_package_on_disk_is_shipped():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    listed = set(config["tool"]["setuptools"]["packages"])
    on_disk = {
        ".".join(init.parent.relative_to(ROOT).parts)
        for top in ("agent", "adapters")
        for init in (ROOT / top).rglob("__init__.py")
    }
    assert on_disk == listed
