"""Public schemas and dispatch shared by chat and the graph workbench."""
import graph_tasks as tasks
import movie_graph as kg
from graph_browser import explore
from ml.data import GENRES


def integer(description, low=1, high=None):
    prop = {"type":"integer","minimum":low,"description":description}
    if high is not None:
        prop["maximum"] = high
    return prop


USER = integer("MovieLens UserID")
MOVIE = integer("MovieLens MovieID")
LIMIT = integer("返回数量，默认 10",1,50)
GENRE = {"type":"string","enum":GENRES,"description":"MovieLens 英文类型，恐怖片为 Horror"}
REC_ARGS = dict(user_id=USER,limit=LIMIT,exclude_genres={"type":"array","items":GENRE},
                exclude_movies={"type":"array","items":MOVIE})
COMM_ARGS = dict(n_clusters=integer("社区数，默认 8",2,24),movie_id=MOVIE,
                 community_id=integer("当前算法的社区编号，从 1 开始"),genre=GENRE)
LINK_ARGS = dict(limit=LIMIT,movie_id=MOVIE,user_id=USER,genre=GENRE)


def schemas(tool):
    return [
        tool("graph_status","查询图谱校验、版本链、实体关系、覆盖和真实评价"),
        tool("build_graph","使用前两轮登记快照构建并校验训练图谱"),
        tool("explore_graph","查看一个用户、电影或类型的真实局部图，以及评分、来源和训练截止时间",
             {"kind":{"type":"string","enum":["user","movie","genre"]},"value":{"type":"string","description":"ID 数字字符串或英文类型"},
              "min_rating":integer("最低评分",1,5),"limit":integer("显示节点上限",6,60)},["kind","value"]),
        tool(tasks.RECOMMEND[0],"基于训练期喜爱电影的类型向量推荐，并返回共享类型证据",REC_ARGS,["user_id"]),
        tool(tasks.RECOMMEND[1],"用 Item-Item 协同过滤推荐，并返回共同喜欢的用户路径",REC_ARGS,["user_id"]),
        tool(tasks.COMMUNITY[0],"按电影邻接相似度用 K-Means 划分社区，可查目标社区、电影或类型子图",COMM_ARGS),
        tool(tasks.COMMUNITY[1],"用 Ward 凝聚式层次聚类划分电影社区，同样支持电影、社区和子图",COMM_ARGS),
        tool(tasks.LINK[0],"加权 PageRank 排名，可选择一种电影、用户或类型个性化起点",
             {**LINK_ARGS,"damping":{"type":"number","description":"阻尼系数，默认 0.85"}}),
        tool(tasks.LINK[1],"有限步加权随机游走排名，按转移概率精确计算",
             {**LINK_ARGS,"steps":integer("步数，默认 6",1,100)})
    ]


def invoke(name, args):
    try:
        if name == "graph_status":
            return kg.status()
        if name == "build_graph":
            return kg.build()
        if name == "explore_graph":
            return explore(**args)
        return tasks.run(name,args)
    except (KeyError, OSError, TypeError, ValueError, EOFError) as error:
        return {"state":"unavailable","reason":str(error)}


def model_view(name, result):
    """Keep the full registered result in the UI, send compact evidence to the model."""
    if name in ("graph_status","build_graph"):
        return {k:v for k,v in result.items() if k != "input_sha256"}
    if "subgraph" in result:
        return {**result,"subgraph":{"nodes":len(result["subgraph"]["nodes"]),"edges":len(result["subgraph"]["edges"])}}
    return result
