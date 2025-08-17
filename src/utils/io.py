from pathlib import Path
import yaml

def load_config(p: Path):
    with open(p, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
