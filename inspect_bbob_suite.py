"""Print compact progress for the eight-GPU BBOB suite without touching workers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary_path = args.output / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        print(json.dumps({k: v for k, v in summary.items() if k != "per_function"}, indent=2))
        if summary["complete"]:
            return
    status = json.loads((args.output / "status.json").read_text())
    running = []
    for job in status["running"]:
        log = args.output / "problems" / f"f{job['function']:02}" / "worker.log"
        lines = log.read_text().splitlines()
        events = []
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
        stage = events[-1] if events else {"event": "importing_or_loading"}
        running.append({**job, "last_event": stage})
    print(json.dumps(dict(elapsed_seconds=status["elapsed_seconds"],
                         completed=sum(r["status"] == "completed" for r in status["finished"]),
                         failed=[r for r in status["finished"] if r["status"] != "completed"],
                         pending=len(status["pending"]), running=running), indent=2))


if __name__ == "__main__":
    main()
