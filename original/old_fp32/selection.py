import json
from pathlib import Path

def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)
