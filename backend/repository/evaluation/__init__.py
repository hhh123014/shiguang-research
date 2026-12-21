"""固定题集和检索实验数据。"""

import json
from pathlib import Path

from backend.paths import PROJECT_ROOT

FIXED_SET_PATH = Path(__file__).with_name("evaluation_set.json")


def load_fixed_set(path=None) -> list[dict]:
    return json.loads(Path(path or FIXED_SET_PATH).read_text(encoding="utf-8"))


def load_experiment() -> dict:
    path = PROJECT_ROOT / "reports" / "quality-experiment.json"
    if not path.exists():
        path = Path(__file__).with_name("quality-experiment.json")
    return json.loads(path.read_text(encoding="utf-8"))
