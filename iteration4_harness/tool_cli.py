"""CLI wrapper for single-genre business tools, invoked by both Standard and PTC harnesses."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tools  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-genre MovieLens evaluation tool.")
    parser.add_argument("tool", choices=["evaluate_dim_reduction", "evaluate_clustering"])
    parser.add_argument("genre", help="Single MovieLens genre name")
    parser.add_argument("output_dir", help="Directory to persist full reports")
    parser.add_argument("--call-log", default="", help="Optional JSONL path to record tool calls")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.tool == "evaluate_dim_reduction":
        result = tools.evaluate_dim_reduction(args.genre, out_dir)
    else:
        result = tools.evaluate_clustering(args.genre, out_dir)

    if args.call_log:
        log_path = Path(args.call_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": args.tool,
            "genre": args.genre,
            "status": result.get("status"),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))


if __name__ == "__main__":
    main()
