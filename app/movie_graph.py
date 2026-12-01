"""MovieLens training graph, input lineage and atomic snapshot publication."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from ml import registry
from ml.data import GENRES, load_clean, split_mask
from ml.features import build_train_stats

DIRECTORY = registry.ROOT / "runtime" / "graph"
LOCK = threading.Lock()
SCHEMA = "training-graph-v2"
NEIGHBORS = 20
MIN_COMMON = 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=160)
def _digest(path, size, modified):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(path):
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns)


def inputs():
    directory = registry.analysis_dir()
    report = read(directory / "report.json")
    require(report["state"] == "ready", "迭代二分析尚未就绪")
    task = report["clean_task_id"]
    folder = registry.RUNS / task
    manifest = read(folder / "manifest.json")
    quality = read(folder / "report.json")
    require(read(folder / "status.json")["state"] == "completed", "清洗任务未完成")
    for key in ("clean_version", "T1", "T2", "rules_version"):
        require(manifest[key] == report[key] == quality["manifest"][key], f"前两轮版本不一致：{key}")
    require(task == quality["task_id"] == manifest["task_id"], "清洗任务标识不一致")
    require(manifest["T1"] < manifest["T2"], "训练与验证时间边界无效")
    files = [directory / "report.json", directory / "profiles.joblib", folder / "manifest.json", folder / "report.json"]
    for group, prefix, suffix, names in [
        ("classification", "clf_", ".joblib", ["decision_tree", "logistic_regression"]),
        ("clustering", "clu_", "_labels.json", ["kmeans", "agglomerative"]),
        ("reduction", "red_", "_coords.json", ["pca", "truncated_svd"]),
    ]:
        for name in names:
            record = report[group][name]
            require(record["model_version"] == report["analysis_version"] + "-" + name and record["params"],
                    f"模型登记不一致：{name}")
            files.append(directory / (prefix + name + suffix))
    for name in registry.CLEAN_FILES:
        path = folder / "clean" / name
        require(digest(path) == manifest["clean_sha256"][name], f"清洗表摘要不符：{name}")
        files.append(path)
    hashes = {p.relative_to(registry.ROOT).as_posix(): digest(p) for p in files}
    token = hashlib.sha256(json.dumps([SCHEMA, NEIGHBORS, MIN_COMMON, hashes], sort_keys=True).encode()).hexdigest()
    return "kg-" + token[:16], folder, report, quality, hashes


def projection(likes):
    """Union of top-k positive cosine neighbours. Ties use ascending movie ID."""
    common = (likes.T @ likes).tocsr()
    counts = np.asarray(likes.sum(axis=0)).ravel()
    rows, cols, values = [], [], []
    for i in range(common.shape[0]):
        row = common.getrow(i)
        mask = (row.indices != i) & (row.data >= MIN_COMMON)
        candidates, overlaps = row.indices[mask], row.data[mask]
        scores = overlaps / np.sqrt(counts[i] * counts[candidates])
        keep = np.lexsort((candidates, -scores))[:NEIGHBORS]
        rows.extend([i] * len(keep))
        cols.extend(candidates[keep])
        values.extend(scores[keep])
    edges = sparse.csr_matrix((values, (rows, cols)), shape=common.shape)
    edges = edges.maximum(edges.T).tocsr()
    edges.sort_indices()
    return edges


def build(force=False):
    from graph_tasks import evaluate_recommendations
    with LOCK:
        start = time.perf_counter()
        version, folder, report, quality, hashes = inputs()
        destination = DIRECTORY / (version + ".joblib")
        if not force and destination.exists() and status().get("graph_version") == version:
            return status()
        source = load_clean(folder / "clean")
        train, valid, test = split_mask(source["timestamps"], report["T1"], report["T2"])
        uid, mid, val, ts = (source[key][train] for key in ("user_ids", "movie_ids", "ratings", "timestamps"))
        users, ui = np.unique(uid, return_inverse=True)
        movies, mi = np.unique(mid, return_inverse=True)
        shape = (len(users), len(movies))
        require(len(uid) and np.all((val >= 1) & (val <= 5)), "训练评分越界或为空")
        # Keep all event facts. The task projection takes the latest rating per pair.
        order = np.lexsort((ts, mi, ui))
        same_pair = (ui[order[1:]] == ui[order[:-1]]) & (mi[order[1:]] == mi[order[:-1]])
        require(not np.any(same_pair & (ts[order[1:]] == ts[order[:-1]])), "同一用户、电影和时刻出现重复训练事件")
        latest = order[np.r_[~same_pair, True]]
        ratings = sparse.csr_matrix((val[latest], (ui[latest], mi[latest])), shape=shape)
        timestamps = sparse.csr_matrix((ts[latest], (ui[latest], mi[latest])), shape=shape)
        require(set(users) <= source["users"].keys() and set(movies) <= source["movies"].keys(), "训练评分存在悬空端点")
        likes = ratings.copy()
        likes.data = (likes.data >= 4).astype(np.float32)
        likes.eliminate_zeros()
        genres = np.array([source["movies"][m]["genre_vec"] for m in movies])
        require(np.all(genres.sum(axis=1) > 0), "电影类型缺失")
        edges = projection(likes)
        require(edges.nnz > 0, "电影共喜欢投影为空")
        active_genres = [g for g, count in zip(GENRES, genres.sum(axis=0)) if count]
        profiles = joblib.load(registry.analysis_dir() / "profiles.joblib")
        profile_ids = list(map(int, profiles["user_ids"]))
        require(set(profile_ids) <= set(users) and len(set(profile_ids)) == len(profile_ids) == len(profiles["X"])
                == report["n_profile_users"] and np.isfinite(profiles["X"]).all(), "画像与训练用户或维度不一致")
        stats = build_train_stats(source, train)
        eligible = {u for u,p in stats["profiles"].items() if p["rating_count"] >= 5}
        require(set(profile_ids) == eligible and list(profiles["dim_names"]) == list(stats["dim_names"])
                and np.allclose(profiles["X"], np.stack([stats["profiles"][u]["vector"] for u in profile_ids])),
                "登记画像与当前训练期重算结果不一致")
        derived = {u: {"profile": dict(zip(profiles["dim_names"], map(float, vector)))} for u, vector in zip(profile_ids, profiles["X"])}
        for group, prefix, suffix, field in [
            ("clustering", "clu_", "_labels.json", "labels"), ("reduction", "red_", "_coords.json", "coords_2d")
        ]:
            for algo in report[group]:
                data = read(registry.analysis_dir() / (prefix + algo + suffix))
                require(data["model_version"] == report[group][algo]["model_version"] and
                        set(map(int, data[field])) == set(profile_ids), f"派生数据成员或版本不一致：{algo}")
                for u in profile_ids:
                    derived[u][algo] = data[field][str(u)]
        for algo, record in report["classification"].items():
            model = joblib.load(registry.analysis_dir() / ("clf_" + algo + ".joblib"))
            require(model["model_version"] == record["model_version"] and model["params"] == record["params"]
                    and model["metrics_validation"] == record["metrics_validation"], "分类模型与报告不一致")
        counts = quality["after"]["tables"]["ratings"]
        for key, mask in [("train", train), ("validation", valid), ("test", test)]:
            require(int(mask.sum()) == counts[key], "评分分区计数与清洗报告不一致：" + key)
        graph = dict(user_ids=users, movie_ids=movies, user_index={int(u): i for i,u in enumerate(users)},
                     movie_index={int(m): i for i,m in enumerate(movies)}, ratings=ratings, timestamps=timestamps,
                     likes=likes, liked_by=likes.T.tocsr(), edges=edges, genres=genres, unit_genres=normalize(genres),
                     titles=[source["movies"][m]["title"] for m in movies], users={int(u):source["users"][u] for u in users},
                     derived=derived, catalog_users=set(source["users"]), catalog_movies=set(source["movies"]))
        meta = dict(state="ready", graph_version=version, clean_version=report["clean_version"],
                    analysis_version=report["analysis_version"], clean_task_id=report["clean_task_id"], T1=report["T1"], T2=report["T2"],
                    entities={"users":len(users),"movies":len(movies),"genres":len(active_genres)},
                    relations={"rated":len(uid),"has_genre":int(genres.sum())},
                    coverage={"clean_users":len(source["users"]),"clean_movies":len(source["movies"]),"profiles":len(derived),
                              "validation_ratings":int(valid.sum()),"test_ratings":int(test.sum()),
                              "connected_movies":int(np.count_nonzero(edges.getnnz(axis=1)))},
                    projection={"edges":edges.nnz//2, "neighbors":NEIGHBORS, "minimum_common_likes":MIN_COMMON,"like_rating":4},
                    validation={"max_train_timestamp":int(ts.max()),"duplicate_training_events":0,"later_ratings_of_same_pair":int(same_pair.sum()),"dangling_endpoints":0,
                                "source_hashes_verified":True,"split_counts_verified":True,"derived_versions_verified":True,
                                "training_profiles_verified":True},
                    provenance={"user":"clean/users.dat","movie":"clean/movies.dat","genre":"clean/movies.dat",
                                "rated":"clean/ratings.dat","has_genre":"clean/movies.dat",
                                "derived":"analysis/current/profiles.joblib, clu_*_labels.json, red_*_coords.json"},
                    upstream_models={group:{a:r["model_version"] for a,r in report[group].items()}
                                     for group in ("classification","clustering","reduction")},input_sha256=hashes)
        graph["rating_events"] = {"user_id":uid,"movie_id":mid,"rating":val,"timestamp":ts}
        graph["meta"] = meta
        meta["recommendation_evaluation"] = {name:evaluate_recommendations(graph, source, mask) for name,mask in
                                              [("validation",valid),("test",test)]}
        meta["build_seconds"] = round(time.perf_counter()-start,3)
        require(inputs()[0] == version, "构建期间前置快照发生变化，请重建")
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DIRECTORY) as tmp:
            artifact = Path(tmp) / "graph.joblib"
            joblib.dump(graph, artifact, compress=2)
            pointer = Path(tmp) / "current.json"
            pointer.write_text(json.dumps({"graph_version":version,"sha256":digest(artifact)}, indent=2), encoding="utf8")
            artifact.replace(destination)
            pointer.replace(DIRECTORY / "current.json")
        return meta


@lru_cache(maxsize=1)
def _load(path, checksum):
    require(digest(path) == checksum, "图谱文件摘要不一致，请重建")
    return joblib.load(path)


def current():
    version = inputs()[0]
    pointer = DIRECTORY / "current.json"
    require(pointer.is_file(), "尚未构建图谱，请先构建并校验")
    record = read(pointer)
    require(version == record["graph_version"], "前置版本已变化，请重新构建图谱")
    path = DIRECTORY / (version + ".joblib")
    require(digest(path) == record["sha256"], "图谱文件摘要不一致，请重建")
    graph = _load(path, record["sha256"])
    require(graph["meta"]["graph_version"] == version, "图谱版本不一致")
    return graph


def status():
    try:
        return current()["meta"]
    except (OSError, ValueError, KeyError, EOFError) as error:
        return {"state":"unavailable","reason":str(error)}
