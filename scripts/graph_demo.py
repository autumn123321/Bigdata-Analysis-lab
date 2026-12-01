"""Build the registered graph, replay the video queries and optionally package evidence."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import graph_api
import graph_tasks
import movie_graph


def replay(rebuild=False):
    status = movie_graph.build(force=True) if rebuild else graph_api.invoke("build_graph", {})
    if status["state"] != "ready":
        raise SystemExit(status["reason"])
    results = {}
    for name in graph_tasks.NAMES:
        if name in graph_tasks.RECOMMEND:
            args = {"user_id":344, "exclude_genres":["Horror"], "limit":10}
        elif name in graph_tasks.COMMUNITY:
            args = {"n_clusters":8}
        else:
            args = {"limit":10}
        result = graph_api.invoke(name, args)
        if result["state"] != "completed" or result["graph_version"] != status["graph_version"]:
            raise RuntimeError(f"{name}: {result.get('reason', '版本不一致')}")
        results[name] = result
    evidence = {"graph":status, "neighborhood":graph_api.invoke("explore_graph", {"kind":"user","value":"344"}),
                "results":results}
    path = movie_graph.DIRECTORY / "demo" / status["graph_version"] / "evidence.json"
    movie_graph.registry.dump(path, evidence)
    print(path)
    return path, status


def package(evidence, status):
    directory = ROOT / "deliverables"
    directory.mkdir(exist_ok=True)
    target = directory / ("MovieLens-iteration3-" + status["graph_version"] + ".zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("README.md","完整演示操作指南.md","compose.yaml","Dockerfile",".dockerignore",".env.example"):
            archive.write(ROOT/name,name)
        for name in ("app","scripts","tests","config","hadoop","docs"):
            for p in sorted((ROOT/name).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    archive.write(p,p.relative_to(ROOT))
        archive.write(evidence,"results/iteration3.json")
        run = ROOT / "runtime" / "runs" / status["clean_task_id"]
        for name in ("manifest.json","report.json"):
            archive.write(run/name,"results/clean/"+name)
        archive.write(movie_graph.registry.analysis_dir()/"report.json","results/analysis/report.json")
    with zipfile.ZipFile(target) as archive:
        if archive.testzip():
            raise RuntimeError("压缩包校验失败")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package",action="store_true",help="同时打包源码、文档与本次真实结果")
    parser.add_argument("--rebuild",action="store_true",help="重新计算图投影与训练画像，重新核验上游快照")
    args = parser.parse_args()
    evidence, status = replay(args.rebuild)
    if args.package:
        package(evidence,status)
