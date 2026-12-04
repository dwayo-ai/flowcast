from __future__ import annotations

import json
from importlib import resources
from typing import Optional


def load_prices(path: Optional[str] = None) -> dict:
    """Return {model: {input, output, ttft_ms, tps}}. A custom file replaces the bundled one."""
    if path:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(resources.files("flowcast").joinpath("prices.json").read_text(encoding="utf-8"))
    return data["models"]
