"""Load project environment settings with selected .env values taking priority."""

import os
from pathlib import Path
from typing import Iterable, Optional


ENV_FILE_AUTHORITATIVE_KEYS = frozenset({"RUN_ID", "USE_DP"})


def load_environment_file(candidates: Iterable[Path]) -> Optional[Path]:
    """Load the first existing env file, overriding stale run/DP shell values."""
    for candidate in candidates:
        if not candidate.is_file():
            continue
        with candidate.open(encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                name = key.strip()
                if name not in os.environ or name in ENV_FILE_AUTHORITATIVE_KEYS:
                    os.environ[name] = value.strip()
        return candidate
    return None
