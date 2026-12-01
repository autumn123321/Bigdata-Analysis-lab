"""Iteration-three contract checks against the registered MovieLens snapshot."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import agent
import graph_api
import graph_tasks as tasks
import movie_graph as kg


class GraphGateTests(unittest.TestCase):
    def test_all_six_tools_fail_closed_on_changed_version(self):
        with patch.object(kg, "current", side_effect=ValueError("前置版本已变化")):
            for name in tasks.NAMES:
                result = agent.dispatch(name, {}, "检查状态")
                self.assertEqual(result["state"], "unavailable")
                self.assertIn("前置版本", result["reason"])
                self.assertNotIn("rows", result)

    def test_registered_as_independent_tools(self):
        registered = {t["function"]["name"] for t in agent.TOOLS}
        self.assertTrue(set(tasks.NAMES) <= registered)
        self.assertEqual(len(tasks.NAMES), 6)


@unittest.skipUnless((kg.DIRECTORY / "current.json").exists(), "先运行 scripts/graph_demo.py 构建真实图谱")
class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = kg.current()
        cls.version = cls.g["meta"]["graph_version"]

    def invoke(self, name, args):
        result = graph_api.invoke(name, args)
        self.assertEqual(result["state"], "completed", result.get("reason"))
        self.assertEqual(result["graph_version"], self.version)
        artifact = kg.DIRECTORY / "results" / self.version / (result["result_id"] + ".json")
        self.assertEqual(json.loads(artifact.read_text(encoding="utf8")), result)
        return result

    def test_split_and_noncontiguous_ids(self):
        meta = self.g["meta"]
        events = self.g["rating_events"]
        self.assertEqual(len(events["timestamp"]), meta["relations"]["rated"])
        self.assertLessEqual(events["timestamp"].max(), meta["T1"])
        self.assertEqual(set(events["movie_id"]),set(self.g["movie_index"]))
        self.assertEqual(set(events["user_id"]),set(self.g["user_index"]))
        self.assertTrue((self.g["edges"] != self.g["edges"].T).nnz == 0)
        self.assertFalse(np.any(self.g["edges"].diagonal()))

    def test_exclusions_and_evidence(self):
        g = self.g
        u = g["user_index"][344]
        for algo in tasks.RECOMMEND:
            r = self.invoke(algo, dict(user_id=344,exclude_genres=["Horror"],exclude_movies=[2571]))
            self.assertEqual(len(r["rows"]), 10)
            for row in r["rows"]:
                m = g["movie_index"][row["movie_id"]]
                self.assertNotEqual(row["movie_id"],2571)
                self.assertNotIn("Horror",row["genres"])
                self.assertEqual(g["ratings"][u,m],0)
                e = row["evidence"]
                h = g["movie_index"][e["history_movie"]["movie_id"]]
                self.assertEqual(e["rating"],g["ratings"][u,h])
                self.assertLessEqual(e["timestamp"],g["meta"]["T1"])
                if algo == tasks.RECOMMEND[0]:
                    self.assertTrue(set(e["shared_genres"]) & set(row["genres"]))
                else:
                    witness = g["user_index"][e["witness_user"]]
                    self.assertTrue(g["likes"][witness,h] and g["likes"][witness,m])

    def test_scoped_communities_and_real_subgraph(self):
        for algo in tasks.COMMUNITY:
            r = self.invoke(algo, dict(n_clusters=4, movie_id=2571,genre="Sci-Fi"))
            self.assertEqual(len(r["communities"]),1)
            self.assertEqual(r["target"]["community"],r["communities"][0]["community"])
            self.assertTrue(r["subgraph"]["edges"])
            for a,b,w in r["subgraph"]["edges"]:
                self.assertAlmostEqual(w,self.g["edges"][self.g["movie_index"][a],self.g["movie_index"][b]],places=5)

    def test_links_and_invalid_targets(self):
        for algo in tasks.LINK:
            r = self.invoke(algo, dict(genre="Sci-Fi",limit=5))
            self.assertEqual(len(r["rows"]),5)
            self.assertAlmostEqual(r["metrics"]["probability_sum"],1,places=5)
            self.assertEqual(graph_api.invoke(algo,dict(movie_id=999999))["state"],"unavailable")
        self.assertEqual(graph_api.invoke(tasks.RECOMMEND[0],{"user_id":999999})["state"],"unavailable")
        self.assertEqual(graph_api.invoke(tasks.RECOMMEND[0],{"user_id":344,"exclude_genres":kg.GENRES})["state"],"partial")

    def test_explorer(self):
        for kind,value in [("user","344"),("movie","2571"),("genre","War")]:
            r = graph_api.invoke("explore_graph",dict(kind=kind,value=value,limit=10,min_rating=4))
            ids = {node["id"] for node in r["nodes"]}
            self.assertLessEqual(len(ids),10)
            self.assertIn(r["center"],ids)
            for edge in r["edges"]:
                self.assertIn(edge["start"],ids)
                self.assertIn(edge["end"],ids)
                self.assertEqual(edge["graph_version"],self.version)
                self.assertGreaterEqual(edge.get("rating",5),4)

    def test_agent_tool_loop_uses_real_graph_and_retains_followup(self):
        from test_agent import Response
        cfg = {"LLM_BASE_URL":"https://example.invalid/v1","LLM_MODEL":"test","LLM_API_KEY":"test"}
        calls = [{"id":str(i),"type":"function","function":{"name":name,
                  "arguments":json.dumps({"user_id":344,"limit":2})}} for i,name in enumerate(tasks.RECOMMEND)]
        with patch.object(agent,"settings",return_value=cfg), patch.object(agent.urllib.request,"urlopen",side_effect=[
            Response({"role":"assistant","content":None,"tool_calls":calls}),
            Response({"role":"assistant","content":"协议测试回复"}),
            Response({"role":"assistant","content":"后续协议测试回复"})
        ]) as transport:
            result = agent.chat([],"为用户 344 推荐两部电影")
            self.assertEqual([t["tool"] for t in result["trace"]],list(tasks.RECOMMEND))
            self.assertTrue(all(t["result"]["graph_version"] == self.version for t in result["trace"]))
            agent.chat(result["messages"],"说明推荐依据")
            sent = json.loads(transport.call_args.args[0].data)["messages"]
            self.assertTrue(any(m["role"]=="tool" and self.version in m["content"] for m in sent))
