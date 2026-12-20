"""Verify consistency across all 8 controlled experiments and export summary_metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
OUTPUTS_ROOT = WORK_DIR / "outputs"
TARGET_10_GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Drama",
    "Horror",
    "Romance",
    "Sci-Fi",
    "Thriller",
]


def compare_reports(task_id: str) -> dict:
    std_dir = OUTPUTS_ROOT / "standard" / task_id / "reports"
    ptc_dir = OUTPUTS_ROOT / "ptc" / task_id / "reports"
    prefix = "dim_reduction" if task_id.startswith("2.") else "clustering"
    genres = ["Action"] if task_id.endswith(".1") else TARGET_10_GENRES

    mismatches = []
    genre_summaries = []
    for g in genres:
        sp = std_dir / f"{prefix}_{g}.json"
        pp = ptc_dir / f"{prefix}_{g}.json"
        if not sp.exists():
            mismatches.append(f"Missing standard report for {g}")
            continue
        if not pp.exists():
            mismatches.append(f"Missing ptc report for {g}")
            continue
        s_data = json.loads(sp.read_text(encoding="utf-8"))
        p_data = json.loads(pp.read_text(encoding="utf-8"))
        if s_data != p_data:
            mismatches.append(f"Report mismatch for {g}")
        genre_summaries.append(s_data)

    return {
        "task_id": task_id,
        "expected_genres": len(genres),
        "verified_genres": len(genre_summaries),
        "all_reports_identical": len(mismatches) == 0 and len(genre_summaries) == len(genres),
        "mismatches": mismatches,
        "reports": genre_summaries,
    }


def main() -> None:
    tasks = ["2.1", "2.2", "3.1", "3.2"]
    summary = {"experiments": [], "consistency": []}

    all_ok = True
    for t in tasks:
        for m in ("standard", "ptc"):
            mp = OUTPUTS_ROOT / m / t / "metrics.json"
            data = json.loads(mp.read_text(encoding="utf-8"))
            calls_ok = data["actual_business_tool_calls"] == data["expected_business_tool_calls"]
            if not calls_ok:
                all_ok = False
            print(
                f"[{t} | {m:8s}] llm_calls={data['llm_calls']:2d} | "
                f"model_tools={data['model_tool_calls']:2d} | "
                f"biz_calls={data['actual_business_tool_calls']:2d}/{data['expected_business_tool_calls']:2d} | "
                f"prompt={data['prompt_tokens']:6d} | comp={data['completion_tokens']:5d} | "
                f"total={data['total_tokens']:6d} | time={data['wall_seconds']:.2f}s"
            )
            summary["experiments"].append({k: v for k, v in data.items() if k != "final_reply"})

        comp = compare_reports(t)
        if not comp["all_reports_identical"]:
            all_ok = False
        print(
            f"  Consistency {t}: identical={comp['all_reports_identical']} "
            f"({comp['verified_genres']}/{comp['expected_genres']}) mismatches={comp['mismatches']}"
        )
        summary["consistency"].append({
            "task_id": t,
            "all_reports_identical": comp["all_reports_identical"],
            "mismatches": comp["mismatches"],
            "reports": comp["reports"],
        })

    out_path = OUTPUTS_ROOT / "summary_metrics.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved consolidated summary to {out_path} | ALL_OK={all_ok}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
