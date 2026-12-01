"""Bounded real ego networks for inspection from the browser and Agent."""
import numpy as np

import movie_graph as kg
from graph_tasks import bounded, genre_id, genres, movie, position
from ml.data import GENRES


def explore(kind="user", value=344, min_rating=1, limit=24):
    g = kg.current()
    meta = g["meta"]
    bounded(min_rating,1,5,"最低评分")
    bounded(limit,6,60,"节点上限")
    nodes, edges = {}, {}
    stamps = dict(T1=meta["T1"], graph_version=meta["graph_version"], clean_version=meta["clean_version"])

    def node(kind, key):
        name = f"{kind}:{key}"
        if name in nodes:
            return name
        if len(nodes) >= limit:
            return None
        fields = {}
        if kind == "user":
            key = int(key)
            position(g,kind,key)
            fields = {**g["users"][key],"attribute_note":"人口属性由用户自报，未经核验"}
            if key in g["derived"]:
                fields["analysis_attributes"] = {**g["derived"][key],"source":meta["provenance"]["derived"],
                                                  "analysis_version":meta["analysis_version"],"fact_type":"算法派生"}
            label = f"用户 {key}"
        elif kind == "movie":
            i = position(g,kind,key)
            fields = {**movie(g,i),"genres":genres(g,i)}
            label = fields["title"]
        else:
            label = str(key)
        nodes[name] = dict(id=name,kind=kind,key=key,label=label,source=meta["provenance"][kind],
                           fact_type="原始事实",**stamps,**fields)
        return name

    def add(a,b,relation,**fields):
        if a and b:
            edges[(a,b)] = dict(start=a,end=b,relation=relation,source=meta["provenance"][relation],
                                 fact_type="原始事实",**stamps,**fields)

    def movie_types(i):
        m = int(g["movie_ids"][i])
        for genre in genres(g,i):
            add(node("movie",m),node("genre",genre),"has_genre")

    def rated(u,i):
        add(node("user",int(g["user_ids"][u])),node("movie",int(g["movie_ids"][i])),"rated",
            rating=float(g["ratings"][u,i]),timestamp=int(g["timestamps"][u,i]))

    kg.require(kind in ("user","movie","genre"),"未知实体类型")
    value = GENRES[genre_id(value)] if kind=="genre" else int(value)
    center = node(kind,value)
    if kind == "user":
        u = position(g,kind,value)
        history = g["ratings"].getrow(u)
        order = np.lexsort((history.indices,-history.data))
        for j in order:
            if history.data[j] < min_rating or len(nodes)>=limit:
                break
            i = history.indices[j]
            rated(u,i)
            movie_types(i)
    elif kind == "movie":
        i = position(g,kind,value)
        movie_types(i)
        history = g["ratings"][:,i].tocoo()
        for j in np.lexsort((history.row,-history.data)):
            if history.data[j] < min_rating or len(nodes)>=limit:
                break
            rated(history.row[j],i)
    else:
        for i in np.flatnonzero(g["genres"][:,genre_id(value)]):
            if len(nodes)>=limit:
                break
            add(node("movie",int(g["movie_ids"][i])),center,"has_genre")
    return dict(state="completed",center=center,nodes=list(nodes.values()),edges=list(edges.values()),
                graph_version=meta["graph_version"],limit=limit,min_rating=min_rating)
