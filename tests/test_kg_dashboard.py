"""KG 工作台边界与响应契约测试；不连接数据库或调用付费模型。"""
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from starlette.requests import Request

from service.ai.kg import dashboard


def request(body=None, query="", key="test-key"):
    payload = json.dumps(body).encode() if body is not None else b""

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    headers = [(b"x-api-key", key.encode())] if key else []
    return Request({"type": "http", "method": "POST", "path": "/", "headers": headers,
                    "query_string": query.encode()}, receive)


def node(i, kind="Movie"):
    return {"id": i, "name": i, "type": kind,
            "properties": {"rating": 9.4, "embedding": [1.0], "embed_text": "hidden"}}


class DashboardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"KG_API_KEY": "test-key"})
        self.env.start()
        self.addCleanup(self.env.stop)

    async def test_auth_precedes_database_for_every_endpoint(self):
        with patch.object(dashboard, "get_driver") as driver:
            for fn in (dashboard.kg_overview_api, dashboard.kg_graph_api, dashboard.kg_answer_api):
                result, status = await fn(request(key=""))
                self.assertEqual(status, 401)
                self.assertEqual(result["code"], 401)
            driver.assert_not_called()

    async def test_invalid_graph_parameters_do_not_query(self):
        with patch.object(dashboard, "get_driver") as driver:
            for query in ("limit=oops", "limit=301", "limit=0", "entity_type=Unknown"):
                result, status = await dashboard.kg_graph_api(request(query=query))
                self.assertEqual(status, 400, query)
                self.assertEqual(result["code"], 400)
            driver.assert_not_called()

    def test_node_budget_and_edge_endpoints_and_private_properties(self):
        seeds = [node("movie")]
        rows = [{"neighbor": node(f"person{i}", "Person"), "id": f"e{i}",
                 "source": "movie", "target": f"person{i}", "type": "STARRING"} for i in range(15)]
        result = dashboard.assemble_graph(seeds, rows, 10)
        self.assertEqual(len(result["nodes"]), 10)
        self.assertTrue(result["truncated"])
        ids = {n["id"] for n in result["nodes"]}
        for edge in result["edges"]:
            self.assertIn(edge["source"], ids)
            self.assertIn(edge["target"], ids)
        self.assertNotIn("embedding", json.dumps(result))
        self.assertNotIn("embed_text", json.dumps(result))

    async def test_graph_empty_result(self):
        driver = AsyncMock()
        driver.execute_query.return_value = ([], None, None)
        with patch.object(dashboard, "get_driver", return_value=driver):
            result = await dashboard.kg_graph_api(request(query="query=nothing"))
        self.assertEqual(result["data"], {"nodes": [], "edges": [], "truncated": False})

    async def test_small_graph_retains_relationships(self):
        async def query(_query, **params):
            if "seed_limit" in params:
                return [node(f"movie{i}") for i in range(params["seed_limit"])], None, None
            return [{"neighbor": node("director", "Person"), "id": f"edge{i}",
                     "source": source, "target": "director", "type": "DIRECTED_BY"}
                    for i, source in enumerate(params["ids"])], None, None

        driver = AsyncMock()
        driver.execute_query.side_effect = query
        with patch.object(dashboard, "get_driver", return_value=driver):
            result = await dashboard.kg_graph_api(request(query="limit=10"))
        self.assertLessEqual(len(result["data"]["nodes"]), 10)
        self.assertGreater(len(result["data"]["edges"]), 0)

    async def test_graph_parameters_are_bound_and_queries_are_read(self):
        driver = AsyncMock()
        driver.execute_query.side_effect = [([node("movie")], None, None), ([], None, None)]
        with patch.object(dashboard, "get_driver", return_value=driver):
            result = await dashboard.kg_graph_api(request(query="query=%27%20DELETE&limit=10"))
        self.assertEqual(len(result["data"]["nodes"]), 1)
        for call in driver.execute_query.call_args_list:
            self.assertEqual(call.kwargs["routing_"], "r")
        self.assertEqual(driver.execute_query.call_args_list[0].kwargs["query"], "' DELETE")

    async def test_overview_contract(self):
        driver = AsyncMock()
        driver.execute_query.side_effect = [
            ([{"type": "Movie", "count": 100}, {"type": "Person", "count": 900}], None, None),
            ([{"count": 2900}], None, None),
            ([{"level": 0, "count": 90}, {"level": 1, "count": 21}], None, None),
        ]
        with patch.object(dashboard, "get_driver", return_value=driver):
            result = await dashboard.kg_overview_api(request())
        data = result["data"]
        self.assertEqual((data["entities"], data["movies"], data["relations"], data["communities"]),
                         (1000, 100, 2900, 111))

    async def test_database_unavailable_is_visible(self):
        driver = AsyncMock()
        driver.execute_query.side_effect = RuntimeError("connection failed")
        with patch.object(dashboard, "get_driver", return_value=driver):
            result, status = await dashboard.kg_overview_api(request())
        self.assertEqual(status, 503)
        self.assertIn("Neo4j", result["msg"])

    async def test_empty_evidence_does_not_call_model(self):
        with patch.object(dashboard, "call_dashscope_text") as model:
            result = await dashboard.kg_answer_api(request({"question": "test", "context": {}}))
        self.assertIn("无法回答", result["data"]["answer"])
        model.assert_not_called()

    async def test_invalid_answer_input(self):
        with patch.object(dashboard, "call_dashscope_text") as model:
            for body in ([], {"question": None, "context": {}},
                         {"question": "x" * 2001, "context": {}},
                         {"question": "test", "context": "not an object"}):
                _, status = await dashboard.kg_answer_api(request(body))
                self.assertEqual(status, 400)
            model.assert_not_called()

    async def test_answer_uses_question_and_sources(self):
        context = {"items": [{"source": "cypher", "text": "星际穿越：9.4"}], "communities": []}
        with patch.object(dashboard, "call_dashscope_text", return_value="星际穿越。") as model:
            result = await dashboard.kg_answer_api(request({"question": "最高评分？", "context": context}))
        self.assertEqual(result["data"]["answer"], "星际穿越。")
        self.assertIn("最高评分", model.call_args.args[0])
        self.assertIn("cypher", model.call_args.args[0])
        self.assertIn("local", model.call_args.args[2])

    async def test_model_failure_returns_actionable_error(self):
        context = {"items": [{"source": "local", "text": "a fact"}]}
        with patch.object(dashboard, "call_dashscope_text", side_effect=RuntimeError("Arrearage")):
            result, status = await dashboard.kg_answer_api(request({"question": "test", "context": context}))
        self.assertEqual(status, 502)
        self.assertIn("Arrearage", result["msg"])

    async def test_precise_evidence_survives_global_budget(self):
        context = {"items": [{"source": "global", "text": "g" * 15900},
                             {"source": "cypher", "text": "精确事实" + "f" * 200}]}
        with patch.object(dashboard, "call_dashscope_text", return_value="answer") as model:
            await dashboard.kg_answer_api(request({"question": "test", "context": context}))
        self.assertIn("精确事实", model.call_args.args[0])

    def test_answer_provider_failure_does_not_retry(self):
        from service.ai import _dashscope_common
        with patch.object(_dashscope_common.Generation, "call", side_effect=RuntimeError("provider failed")) as provider:
            with self.assertRaises(RuntimeError):
                _dashscope_common.call_dashscope_text("question", timeout_seconds=20, max_retries=0)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(provider.call_args.kwargs["request_timeout"], 20)

    async def test_merge_preserves_precise_source_when_text_duplicates(self):
        from service.ai.kg import all_search
        def ranked(_question, docs, _limit):
            return [{**doc, "score": 1.0} for doc in docs]
        with patch.object(all_search, "_rerank", side_effect=ranked):
            merged = await all_search.merge_results("question", {},
                {"facts": [{"text": "same fact"}]}, {"points": [{"text": "same fact"}]})
        self.assertEqual(len(merged["items"]), 1)
        self.assertEqual(merged["items"][0]["source"], "local")


if __name__ == "__main__":
    unittest.main()
