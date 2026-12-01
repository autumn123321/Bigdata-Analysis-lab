"""Registered recommendation, community discovery and link analysis on one graph."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import time
import uuid

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import movie_graph as kg
from ml.data import GENRES

RECOMMEND = ("recommend_content", "recommend_item_cf")
COMMUNITY = ("community_kmeans", "community_ward")
LINK = ("link_pagerank", "link_random_walk")
NAMES = RECOMMEND + COMMUNITY + LINK


def movie(g, i):
    return {"movie_id":int(g["movie_ids"][i]),"title":g["titles"][i]}


def genres(g, i):
    return [GENRES[j] for j in np.flatnonzero(g["genres"][i])]


def position(g, kind, value):
    idx = g[kind + "_index"].get(int(value))
    if idx is None:
        exists = int(value) in g["catalog_" + kind + "s"]
        raise ValueError(f"{kind} {value} " + ("没有训练期评分历史" if exists else "不存在"))
    return idx


def bounded(value, low, high, name):
    kg.require(isinstance(value, (int, np.integer)) and not isinstance(value, bool) and low <= value <= high,
               f"{name} 应为 {low}～{high} 的整数")
    return int(value)


def genre_id(value):
    lookup = {name.lower():i for i,name in enumerate(GENRES)}
    kg.require(isinstance(value,str) and value.lower() in lookup, "未知电影类型：" + str(value))
    return lookup[value.lower()]


def scores(g, u, algo):
    history = g["likes"].getrow(u).indices
    kg.require(len(history), "训练期没有 4 分及以上的喜欢记录")
    if algo == RECOMMEND[0]:
        profile = g["unit_genres"][history].sum(axis=0)
        result = (g["unit_genres"] * (profile / np.linalg.norm(profile))).sum(axis=1)
    else:
        result = np.asarray(g["edges"][history].sum(axis=0)).ravel() / len(history)
    result[g["ratings"].getrow(u).indices] = 0
    return result


def top(values, limit):
    candidates = np.flatnonzero(values > 0)
    return candidates[np.lexsort((candidates, -values[candidates]))[:limit]]


def evaluate_recommendations(g, source, mask):
    """Held-out labels enter this evaluator only. Fixed cohort, same for both algorithms."""
    relevant = defaultdict(set)
    for uid, mid in zip(source["user_ids"][mask & (source["ratings"] >= 4)], source["movie_ids"][mask & (source["ratings"] >= 4)]):
        u = g["user_index"].get(int(uid))
        m = g["movie_index"].get(int(mid))
        if u is not None and m is not None:
            relevant[u].add(m)
    eligible = sorted(u for u, mids in relevant.items() if g["likes"].indptr[u+1] > g["likes"].indptr[u]
                      and mids.difference(g["ratings"].getrow(u).indices))
    selected = np.random.default_rng(42).choice(eligible, min(200,len(eligible)), replace=False)
    metrics = {}
    for algo in RECOMMEND:
        recalls, ndcgs = [], []
        for u in selected:
            truth = relevant[u].difference(g["ratings"].getrow(u).indices)
            rank = top(scores(g,u,algo),10)
            hits = [int(m in truth) for m in rank]
            recalls.append(sum(hits)/len(truth))
            ideal = sum(1/math.log2(i+2) for i in range(min(10,len(truth))))
            ndcgs.append(sum(hit/math.log2(i+2) for i,hit in enumerate(hits))/ideal)
        metrics[algo] = {"Recall@10":float(np.mean(recalls)) if recalls else None,
                         "NDCG@10":float(np.mean(ndcgs)) if ndcgs else None}
    return {"eligible_users":len(eligible),"evaluated_users":len(selected),"seed":42,"metrics":metrics}


def recommendation(g, algo, user_id, limit=10, exclude_genres=(), exclude_movies=()):
    u = position(g,"user",user_id)
    limit = bounded(limit,1,50,"返回数")
    values = scores(g,u,algo)
    for genre in exclude_genres:
        values[g["genres"][:,genre_id(genre)] > 0] = 0
    for m in exclude_movies:
        if int(m) in g["movie_index"]:
            values[g["movie_index"][int(m)]] = 0
    liked = g["likes"].getrow(u).indices
    rows = []
    for rank, m in enumerate(top(values, limit),1):
        if algo == RECOMMEND[0]:
            strength = g["unit_genres"][liked] @ g["unit_genres"][m]
            h = liked[np.argmax(strength)]
            evidence = {"shared_genres":sorted(set(genres(g,h)) & set(genres(g,m)))}
        else:
            strengths = g["edges"][liked,m].toarray().ravel()
            h = liked[np.argmax(strengths)]
            common = np.intersect1d(g["liked_by"].getrow(h).indices,g["liked_by"].getrow(m).indices)
            witness = common[0]
            evidence = {"common_likes":len(common),"cosine":float(strengths.max()),"witness_user":int(g["user_ids"][witness]),
                        "witness_ratings":[float(g["ratings"][witness,h]),float(g["ratings"][witness,m])]}
        evidence.update(user_id=int(user_id),history_movie=movie(g,h),rating=float(g["ratings"][u,h]),
                        timestamp=int(g["timestamps"][u,h]),sources=["clean/ratings.dat","clean/movies.dat"])
        rows.append({**movie(g,m),"rank":rank,"score":float(values[m]),"genres":genres(g,m),"evidence":evidence})
    return {"state":"completed" if len(rows)==limit else "partial","reason":"" if len(rows)==limit else "满足排除条件且分数为正的候选不足",
            "params":{"user_id":user_id,"limit":limit,"exclude_genres":list(exclude_genres),"exclude_movies":list(exclude_movies),
                      "like_rating":4,"exclude_seen":True}, "rows":rows,
            "metrics":{s:e["metrics"][algo] for s,e in g["meta"]["recommendation_evaluation"].items()},
            "evaluation_scope":"固定暖用户、无额外排除条件的离线 Top 10"}


def subprojection(g, genre=None):
    idx = np.arange(len(g["movie_ids"]))
    if genre:
        idx = np.flatnonzero(g["genres"][:,genre_id(genre)])
    sub = g["edges"][idx][:,idx]
    keep = np.flatnonzero(sub.getnnz(axis=1))
    kg.require(len(keep) >= 2, "范围内没有有效电影连接")
    return idx[keep], sub[keep][:,keep].tocsr()


@lru_cache(maxsize=16)
def partition(version, algo, k, genre):
    g = kg.current()
    kg.require(g["meta"]["graph_version"] == version, "图谱版本已更新")
    idx, edges = subprojection(g,genre)
    kg.require(k < len(idx), "簇数必须小于有连接的电影数")
    dims = min(32,len(idx)-1)
    with threadpool_limits(limits=1):
        embedding = TruncatedSVD(n_components=dims,random_state=42).fit_transform(normalize(edges))
        X = normalize(embedding)
        model = KMeans(n_clusters=k,n_init=10,random_state=42) if algo == COMMUNITY[0] else AgglomerativeClustering(n_clusters=k,linkage="ward")
        labels = model.fit_predict(X)
    return idx, edges, labels, dims


def community(g, algo, n_clusters=8, movie_id=None, community_id=None, genre=None):
    k = bounded(n_clusters,2,24,"社区数")
    idx, edges, labels, dims = partition(g["meta"]["graph_version"],algo,k,genre)
    target = None
    if movie_id is not None:
        target = position(g,"movie",movie_id)
        matches = np.flatnonzero(idx == target)
        kg.require(len(matches), "目标电影在指定投影内没有有效连接")
        group = int(labels[matches[0]])+1
        kg.require(community_id in (None,group), "目标电影不属于指定社区")
        community_id = group
    if community_id is not None:
        bounded(community_id,1,k,"社区编号")
    degrees = np.asarray(edges.sum(axis=1)).ravel()
    total = degrees.sum()
    summaries, samples = [], []
    modularity, internal = 0., 0.
    for label in range(k):
        members = np.flatnonzero(labels == label)
        sub = edges[members][:,members]
        inside = float(sub.sum())
        internal += inside
        modularity += inside/total - (degrees[members].sum()/total)**2
        if community_id is not None and label+1 != community_id:
            continue
        strength = np.asarray(sub.sum(axis=1)).ravel()
        reps = members[np.lexsort((idx[members],-strength))[:4]]
        counts = Counter(genre for j in members for genre in genres(g,idx[j]))
        summaries.append({"community":label+1,"size":len(members),"internal_edges":sub.nnz//2,
                          "density":sub.nnz/max(1,len(members)*(len(members)-1)), "genres":[list(pair) for pair in counts.most_common(3)],
                          "representatives":[movie(g,idx[j]) for j in reps]})
        # Include an actual neighbor of each representative to make visible edges verifiable.
        for j in reps[:2]:
            samples.append(j)
            neighbors = edges.getrow(j)
            within = labels[neighbors.indices] == label
            if within.any():
                samples.append(neighbors.indices[within][np.argmax(neighbors.data[within])])
    if target is not None:
        samples.append(matches[0])
    samples = np.array(sorted(set(samples)),dtype=int)
    sub = edges[samples][:,samples].tocoo()
    nodes = [{**movie(g,idx[j]),"community":int(labels[j])+1} for j in samples]
    links = [[nodes[i]["movie_id"],nodes[j]["movie_id"],round(float(v),6)] for i,j,v in zip(sub.row,sub.col,sub.data) if i<j]
    return {"params":{"n_clusters":k,"genre":genre,"movie_id":movie_id,"community_id":community_id,"embedding_dims":dims,
                      "svd_seed":42, **({"n_init":10,"kmeans_seed":42} if algo == COMMUNITY[0] else {"linkage":"ward"})},
            "target":{**movie(g,target),"community":community_id} if target is not None else None,
            "metrics":{"modularity":float(modularity),"internal_weight_fraction":float(internal/total),
                       "nodes":len(idx),"edges":edges.nnz//2,"components":int(connected_components(edges,directed=False)[0])},
            "communities":summaries,"subgraph":{"nodes":nodes,"edges":links}}


def link(g, algo, limit=10, movie_id=None, user_id=None, genre=None, damping=0.85, steps=6):
    limit = bounded(limit,1,50,"返回数")
    kg.require(sum(x is not None for x in (movie_id,user_id,genre)) <= 1,"请选择电影、用户或类型中的一个作为起点")
    idx, edges = subprojection(g)
    seed = np.ones(len(idx))
    if movie_id is not None:
        seed = idx == position(g,"movie",movie_id)
    elif user_id is not None:
        seed = np.isin(idx,g["likes"].getrow(position(g,"user",user_id)).indices)
    elif genre is not None:
        seed = g["genres"][idx,genre_id(genre)]
    kg.require(seed.sum() > 0,"指定起点没有有效连接")
    seed = seed / seed.sum()
    transition = normalize(edges,norm="l1",axis=1).T.tocsr()
    prob = seed.copy()
    params = dict(limit=limit,movie_id=movie_id,user_id=user_id,genre=genre)
    if algo == LINK[0]:
        kg.require(0 < damping < 1, "阻尼系数应在 0 与 1 之间")
        rounds = 500
        params.update(damping=damping,tolerance=1e-8,max_iter=rounds)
    else:
        rounds = bounded(steps,1,100,"游走步数")
        params.update(steps=rounds)
    for iteration in range(1,rounds+1):
        nxt = transition @ prob
        if algo == LINK[0]:
            nxt = damping*nxt + (1-damping)*seed
        delta = float(np.abs(nxt-prob).sum())
        prob = nxt
        if algo == LINK[0] and delta < params["tolerance"]:
            break
    rows = [{**movie(g,idx[j]),"rank":i,"score":float(prob[j])} for i,j in enumerate(top(prob,limit),1)]
    reason = ""
    if algo == LINK[0] and delta >= params["tolerance"]:
        reason = "达到迭代上限，尚未收敛"
    elif len(rows)<limit:
        reason = "可达电影数少于请求数"
    return {"state":"partial" if reason else "completed","reason":reason,"params":params,"rows":rows,
            "metrics":{"iterations":iteration,"last_L1_change":delta,"probability_sum":float(prob.sum()),"nodes":len(idx),"edges":edges.nnz//2},
            "meaning":"沿共喜欢边按权重移动的访问概率。只描述网络结构与所选起点，不能推断电影质量或个人评分。"}


def run(name, args):
    start = time.perf_counter()
    version = None
    try:
        g = kg.current()
        version = g["meta"]["graph_version"]
        if name in RECOMMEND:
            result = recommendation(g,name,**args)
        elif name in COMMUNITY:
            result = community(g,name,**args)
        elif name in LINK:
            result = link(g,name,**args)
        else:
            raise ValueError("未登记的图谱算法")
        result.setdefault("state","completed")
        kg.require(kg.current()["meta"]["graph_version"] == version, "运行期间图谱版本变化，请重新执行")
        edges = g["edges"]
        projection_bytes = edges.data.nbytes + edges.indices.nbytes + edges.indptr.nbytes
        result.update(graph_version=version,algorithm=name,algorithm_version="1",T1=g["meta"]["T1"],
                      seconds=round(time.perf_counter()-start,5),projection_bytes=projection_bytes,result_id=uuid.uuid4().hex)
        registry_path = kg.DIRECTORY / "results" / version / (result["result_id"]+".json")
        kg.registry.dump(registry_path,result)
        return result
    except (TypeError, OSError, ValueError, KeyError, EOFError) as error:
        return {"state":"unavailable","algorithm":name,"graph_version":version,"reason":str(error)}
