from pathlib import Path

import yaml


def load_config(path="configs/base.yaml"):
    with open(Path(path)) as f:
        return yaml.safe_load(f)
