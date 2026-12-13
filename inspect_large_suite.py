"""Read compact state without importing numerical packages or touching GPUs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def inspect(out: Path) -> dict:
    result = {}
    for name in ("status", "summary"):
        path = out/f"{name}.json"
        if path.exists():
            result[name] = json.loads(path.read_text())
    workers = []
    for path in sorted(out.glob("gpu*_worker.log")):
        with path.open("rb") as stream:
            stream.seek(max(0,path.stat().st_size-65536))
            lines=stream.read().decode(errors="replace").splitlines()
        record=None
        for line in reversed(lines):
            if line.startswith('{'):
                try:
                    record=json.loads(line)
                    break
                except ValueError:
                    pass
        workers.append(dict(worker=path.stem,latest=record,
                            last_line=lines[-1] if lines else "starting"))
    result["workers"]=workers
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    print(json.dumps(inspect(args.out)))
