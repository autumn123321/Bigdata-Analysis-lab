"""Dual-mode (Standard vs PTC) Harness for Assignment 4 controlled experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

WORK_DIR = Path(__file__).resolve().parent
LAB_ROOT = WORK_DIR.parent
ENV_PATH = LAB_ROOT / ".env"
TOOL_CLI = WORK_DIR / "tool_cli.py"
OUTPUTS_ROOT = WORK_DIR / "outputs"

MODEL = "deepseek-v4-flash"
TEMPERATURE = 0.0
MAX_TOKENS = 4096

GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

TASK_PROMPTS: dict[str, dict[str, Any]] = {
    "2.1": {
        "family": "dim_reduction",
        "title": "专项降维 (Action)",
        "expected_calls": 1,
        "prompt": (
            "请仅针对 Action（动作片）偏好用户，完成 PCA 降维与近邻检索保留评估（任务 2.1）。\n"
            "请调用单类降维评估工具处理 Action，并严格依据工具返回结果输出：\n"
            "1. 拟合（fit）、验证（val）、测试（test）三组人数；\n"
            "2. 6 个候选维数（2, 4, 6, 8, 10, 12）的累计解释方差比、验证保留率与重构 RMSE；\n"
            "3. 最终推荐维数 d、压缩比例（1 - d/18）、全测试集保留率、测试重构 RMSE 与验收状态；\n"
            "4. 等距抽查人数、回退候选数（保留近邻 < 8 人）、最差用户编号与保留数（如有异常须说明原因）。"
        ),
    },
    "2.2": {
        "family": "dim_reduction",
        "title": "批量降维 (10 类)",
        "expected_calls": 10,
        "prompt": (
            "请依次针对以下 10 种电影类型偏好用户完成 PCA 降维与近邻检索保留评估（任务 2.2）：\n"
            "Action, Adventure, Animation, Comedy, Crime, Drama, Horror, Romance, Sci-Fi, Thriller。\n"
            "必须对每种类型逐一调用单类降维评估工具（共 10 次），不得跳过任何类型。\n"
            "最后请输出一张统一的 Markdown 汇总表格，每类一行，包含：电影类型、状态、fit/val/test 人数、"
            "推荐维数 d、压缩比例、测试保留率、测试重构 RMSE、验收状态、回退候选数、抽查人数、最差用户编号与保留数"
            "（若某类型异常或样本不足，须在表中保留原因，不得跳过）。"
        ),
    },
    "3.1": {
        "family": "clustering",
        "title": "专项聚类 (Action)",
        "expected_calls": 1,
        "prompt": (
            "请仅针对 Action（动作片）偏好用户，完成 K-Means 聚类与边界用户核查（任务 3.1）。\n"
            "请调用单类聚类评估工具处理 Action，并严格依据工具返回结果输出：\n"
            "1. 拟合（fit）、验证（val）、测试（test）三组人数；\n"
            "2. 候选簇数 K=2,3,4,5,6 对应的验证集平均轮廓系数及最终选定 K；\n"
            "3. 全测试集平均轮廓系数、平均平方簇心距离，以及各簇测试人数、占比和拟合簇心权重最高的 3 个偏好类型与权重；\n"
            "4. 等距抽查人数、需核查人数（个人轮廓系数 < 0）、最差抽查用户编号及其轮廓系数（如有异常须说明原因）。"
        ),
    },
    "3.2": {
        "family": "clustering",
        "title": "批量聚类 (10 类)",
        "expected_calls": 10,
        "prompt": (
            "请依次针对以下 10 种电影类型偏好用户完成 K-Means 聚类与边界用户核查（任务 3.2）：\n"
            "Action, Adventure, Animation, Comedy, Crime, Drama, Horror, Romance, Sci-Fi, Thriller。\n"
            "必须对每种类型逐一调用单类聚类评估工具（共 10 次），不得跳过任何类型。\n"
            "最后请输出一张统一的 Markdown 汇总表格，每类一行，包含：电影类型、状态、拟合/验证/测试人数、"
            "选定 K、验证集平均轮廓系数、测试集平均轮廓系数、测试集平均平方簇心距离、需核查人数、抽查人数、"
            "最差抽查用户编号及其轮廓系数（若某类型异常或样本不足，须在表中保留原因，不得跳过）。"
        ),
    },
}

STANDARD_SYSTEM = (
    "你是 MovieLens 数据分析助手。请严格调用给定的单类评估工具获取真实结果，"
    "严禁编造或推测任何未由工具返回的数字。所有结论和汇总表必须完全忠实于工具返回的字段。"
)

PTC_SYSTEM_DIM = """你是 MovieLens 数据分析助手（PTC 编程工具调用模式）。
你仅拥有一个工具 `run_typescript`，用于在本地 Node.js TypeScript 运行环境中执行程序。
你可以在脚本中通过 ESM 导入同目录下的 SDK：
```ts
import { evaluateDimReduction } from "./ptc_sdk.ts";
```
函数签名与返回结构：
`await evaluateDimReduction(genre: string)` 每次只接收 1 种电影类型（例如 "Action"），内部会自动将完整报告和 32 人明细落盘，并返回结构化对象：
```ts
{
  task_type: "dim_reduction",
  genre: string,
  status: "completed" | "unavailable",
  reason: string,
  counts: { fit: number, val: number, test: number },
  candidates: Array<{ d: number, cum_explained_variance: number, val_retention: number, val_rmse: number, meets_80_threshold: boolean }>,
  selected_d?: number,
  compression_ratio?: number,
  test_metrics?: { test_retention: number, test_rmse: number, acceptance_status: string },
  spot_check?: { sampled_count: number, fallback_count: number, worst_user: { user_id: number, kept_count: number }, sampled_users: Array<any> }
}
```
请编写 TypeScript 脚本循环调用 `await evaluateDimReduction(genre)`（对于 10 类任务须在循环中逐一调用 10 次），在脚本内过滤、提取和聚合摘要所需的精简字段，并用 `console.log(JSON.stringify(summary))` 仅打印精简汇总结果（不要打印 `sampled_users` 的完整明细数组），随后基于脚本输出用中文给出清晰完整的最终答复。严禁编造数据。"""

PTC_SYSTEM_CLU = """你是 MovieLens 数据分析助手（PTC 编程工具调用模式）。
你仅拥有一个工具 `run_typescript`，用于在本地 Node.js TypeScript 运行环境中执行程序。
你可以在脚本中通过 ESM 导入同目录下的 SDK：
```ts
import { evaluateClustering } from "./ptc_sdk.ts";
```
函数签名与返回结构：
`await evaluateClustering(genre: string)` 每次只接收 1 种电影类型（例如 "Action"），内部会自动将完整报告、模型和明细落盘，并返回结构化对象：
```ts
{
  task_type: "clustering",
  genre: string,
  status: "completed" | "unavailable",
  reason: string,
  counts: { fit: number, val: number, test: number },
  candidates: Array<{ k: number, val_unique_clusters: number, val_silhouette: number | null }>,
  selected_k?: number,
  val_silhouette?: number,
  test_metrics?: { test_silhouette: number, mean_sq_centroid_dist: number },
  cluster_profiles?: Array<{ cluster: number, test_count: number, test_ratio: number, top3_genres: Array<{ genre: string, weight: number }> }>,
  spot_check?: { sampled_count: number, review_count: number, worst_user: { user_id: number, silhouette: number }, sampled_users: Array<any> }
}
```
请编写 TypeScript 脚本循环调用 `await evaluateClustering(genre)`（对于 10 类任务须在循环中逐一调用 10 次），在脚本内过滤、提取和聚合摘要所需的精简字段，并用 `console.log(JSON.stringify(summary))` 仅打印精简汇总结果（不要打印 `sampled_users` 的完整明细数组），随后基于脚本输出用中文给出清晰完整的最终答复。严禁编造数据。"""


def load_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip().strip('"').strip("'")
    base_url = os.environ.get("LLM_BASE_URL") or values.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY") or values.get("LLM_API_KEY", "")
    if not base_url or not api_key:
        raise RuntimeError("未找到 LLM_BASE_URL 或 LLM_API_KEY")
    return {"base_url": base_url.rstrip("/"), "api_key": api_key}


def call_llm(
    cfg: dict[str, str],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str = "auto",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "thinking": {"type": "disabled"},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{cfg['base_url']}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {e.code}: {err_body}") from None


def standard_tool_schema(family: str) -> list[dict[str, Any]]:
    if family == "dim_reduction":
        name = "evaluate_dim_reduction"
        desc = "对单个电影类型偏好用户执行 PCA 降维与 Top-10 近邻保留评估（每次只能传入一种类型）"
    else:
        name = "evaluate_clustering"
        desc = "对单个电影类型偏好用户执行 K-Means 聚类与 32 人边界核查（每次只能传入一种类型）"
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "genre": {
                            "type": "string",
                            "enum": GENRES,
                            "description": "单个 MovieLens 英文电影类型，例如 Action",
                        }
                    },
                    "required": ["genre"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def ptc_tool_schema() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "run_typescript",
                "description": "在本地 Node.js TypeScript 环境执行一段 TypeScript 代码，并返回标准输出内容",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "要执行的完整 TypeScript 代码（支持顶层 await 与 import）",
                        }
                    },
                    "required": ["code"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def execute_standard_tool(tool_name: str, args: dict[str, Any], out_dir: Path, call_log: Path) -> str:
    genre = str(args["genre"])
    proc = subprocess.run(
        ["python", str(TOOL_CLI), tool_name, genre, str(out_dir), "--call-log", str(call_log)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if proc.returncode != 0:
        return json.dumps({"status": "error", "stderr": proc.stderr}, ensure_ascii=False)
    return proc.stdout


def execute_ptc_code(code: str, out_dir: Path, call_log: Path) -> str:
    env = os.environ.copy()
    env["PTC_OUTPUT_DIR"] = str(out_dir)
    env["PTC_CALL_LOG"] = str(call_log)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".ts",
        prefix="_ptc_run_",
        dir=WORK_DIR,
        encoding="utf-8",
        delete=False,
    ) as tf:
        tf.write(code)
        temp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            ["node", str(temp_path)],
            cwd=str(WORK_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
        if proc.returncode != 0:
            return json.dumps(
                {
                    "ok": False,
                    "returncode": proc.returncode,
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                },
                ensure_ascii=False,
            )
        return proc.stdout.strip() or "(script completed with empty stdout)"
    finally:
        temp_path.unlink(missing_ok=True)


def run_experiment(task_id: str, mode: str, cfg: dict[str, str]) -> dict[str, Any]:
    spec = TASK_PROMPTS[task_id]
    family = spec["family"]
    exp_dir = OUTPUTS_ROOT / mode / task_id
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    reports_dir = exp_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    call_log = exp_dir / "call_log.jsonl"

    if mode == "standard":
        sys_prompt = STANDARD_SYSTEM
        tools_schema = standard_tool_schema(family)
        max_turns = 25
    elif mode == "ptc":
        sys_prompt = PTC_SYSTEM_DIM if family == "dim_reduction" else PTC_SYSTEM_CLU
        tools_schema = ptc_tool_schema()
        max_turns = 10
    else:
        raise ValueError(f"Unknown mode: {mode}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": spec["prompt"]},
    ]

    t0 = time.perf_counter()
    llm_calls = 0
    model_tool_calls = 0
    total_prompt = 0
    total_completion = 0
    total_tokens = 0
    per_turn: list[dict[str, Any]] = []
    tool_traces: list[dict[str, Any]] = []
    final_reply = ""

    for turn in range(1, max_turns + 1):
        choice = "none" if turn == max_turns else "auto"
        resp = call_llm(cfg, messages, tools_schema, tool_choice=choice)
        llm_calls += 1
        usage = resp.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        t_tok = int(usage.get("total_tokens", p_tok + c_tok))
        total_prompt += p_tok
        total_completion += c_tok
        total_tokens += t_tok
        per_turn.append({
            "turn": turn,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": t_tok,
        })

        msg = resp["choices"][0]["message"]
        clean_msg = {k: msg[k] for k in ("role", "content", "tool_calls") if k in msg}
        messages.append(clean_msg)

        calls = msg.get("tool_calls") or []
        if not calls:
            final_reply = msg.get("content") or ""
            break

        for call in calls:
            model_tool_calls += 1
            fn_name = call["function"]["name"]
            raw_args = call["function"]["arguments"] or "{}"
            args = json.loads(raw_args)
            if mode == "standard":
                tool_out = execute_standard_tool(fn_name, args, reports_dir, call_log)
            else:
                if fn_name != "run_typescript":
                    tool_out = json.dumps({"error": f"Unknown PTC tool {fn_name}"}, ensure_ascii=False)
                else:
                    tool_out = execute_ptc_code(args["code"], reports_dir, call_log)

            tool_traces.append({
                "turn": turn,
                "tool": fn_name,
                "arguments": args,
                "output_chars": len(tool_out),
                "output_preview": tool_out[:1200],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": tool_out,
            })

    wall_seconds = round(time.perf_counter() - t0, 3)
    actual_calls: list[dict[str, Any]] = []
    if call_log.exists():
        actual_calls = [
            json.loads(line)
            for line in call_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    metrics = {
        "task_id": task_id,
        "title": spec["title"],
        "family": family,
        "mode": mode,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "prompt": spec["prompt"],
        "llm_calls": llm_calls,
        "model_tool_calls": model_tool_calls,
        "actual_business_tool_calls": len(actual_calls),
        "expected_business_tool_calls": spec["expected_calls"],
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": total_tokens,
        "wall_seconds": wall_seconds,
        "per_turn_usage": per_turn,
        "actual_call_genres": [c["genre"] for c in actual_calls],
        "final_reply": final_reply,
    }
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (exp_dir / "trace.json").write_text(
        json.dumps({"messages": messages, "tool_traces": tool_traces}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics


def smoke_test(cfg: dict[str, str]) -> None:
    resp = call_llm(
        cfg,
        [{"role": "user", "content": "请回复 OK"}],
        tools=standard_tool_schema("dim_reduction"),
        tool_choice="none",
    )
    msg = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage")
    print(f"Smoke test OK | model={resp.get('model')} | reply={msg!r} | usage={usage}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Assignment 4 Standard vs PTC experiments.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--task", choices=list(TASK_PROMPTS.keys()))
    parser.add_argument("--mode", choices=["standard", "ptc"])
    args = parser.parse_args()

    cfg = load_env()
    if args.smoke_test:
        smoke_test(cfg)
        return

    if args.run_all:
        pairs = [(t, m) for t in ("2.1", "2.2", "3.1", "3.2") for m in ("standard", "ptc")]
    elif args.task and args.mode:
        pairs = [(args.task, args.mode)]
    else:
        parser.error("Specify --smoke-test, --run-all, or both --task and --mode")
        return

    summary = []
    for t_id, m_name in pairs:
        print(f"Running task={t_id} mode={m_name} ...", flush=True)
        res = run_experiment(t_id, m_name, cfg)
        print(
            f"  Done: llm_calls={res['llm_calls']} model_tools={res['model_tool_calls']} "
            f"biz_calls={res['actual_business_tool_calls']}/{res['expected_business_tool_calls']} "
            f"prompt={res['prompt_tokens']} comp={res['completion_tokens']} total={res['total_tokens']} "
            f"({res['wall_seconds']}s)",
            flush=True,
        )
        summary.append(res)


if __name__ == "__main__":
    main()
