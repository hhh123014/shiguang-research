"""通过本机接口运行真实的 LangGraph 工作流，拦截所有外部模型请求。"""

import json
import unittest
from unittest.mock import patch

import httpx2

from server import app


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        transport = httpx2.ASGITransport(app=app)
        self.client = httpx2.AsyncClient(transport=transport, base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.key = self.enterContext(patch("deepseek_client.read_api_key", return_value="test-only"))
        self.send = self.enterContext(patch.object(httpx2.HTTPTransport, "handle_request"))

    async def run_graph(self, **fields):
        response = await self.client.post("/research/workflow", json={"topic": " 咖啡价格 ", **fields})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def test_no_questions_loops_three_times(self):
        result = await self.run_graph()
        self.assertEqual(result["topic"], "咖啡价格")
        self.assertEqual(result["rounds"], 3)
        self.assertEqual(len(set(result["questions"])), 3)
        self.assertEqual(len(result["steps"]), 9)
        self.assertEqual(sum(s.startswith("检查") for s in result["steps"]), 4)
        self.assertTrue(result["preview"])
        self.key.assert_not_called()
        self.send.assert_not_called()

    async def test_remove_duplicates_and_skip_existing_candidate(self):
        first = (await self.run_graph())["questions"][0]
        result = await self.run_graph(questions=[" 标价？ ", "标价？", " ", first])
        self.assertEqual(result["questions"][:2], ["标价？", first])
        self.assertEqual(len(set(result["questions"])), 3)
        self.assertEqual(result["rounds"], 1)
        self.assertEqual(len(result["steps"]), 5)
        self.send.assert_not_called()

    async def test_enough_questions_skip_loop_without_state_leak(self):
        for count in (3, 4):
            questions = ["标价？", "实付价？", "配送费？", "会员价？"][:count]
            result = await self.run_graph(questions=questions, confirm_cost=False)
            self.assertEqual(result["rounds"], 0)
            self.assertEqual(result["questions"], questions)
            self.assertEqual(len(result["steps"]), 3)
        self.key.assert_not_called()
        self.send.assert_not_called()

    async def test_bad_input_never_reaches_provider(self):
        for data in ({"topic": " "}, {"topic": "咖啡", "questions": [123]},
                     {"topic": "咖啡", "confirm_cost": "true"}):
            response = await self.client.post("/research/workflow", json=data)
            self.assertEqual(response.status_code, 422)
        self.send.assert_not_called()

    async def test_confirmed_path_calls_model_once_after_all_rounds(self):
        preview = await self.run_graph()
        self.send.return_value = httpx2.Response(200, json={
            "id": "offline", "object": "chat.completion", "model": "deepseek-flash", "created": 1,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "应比较哪些规格？"}}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100},
        })
        result = await self.run_graph(confirm_cost=True)
        self.assertFalse(result["preview"])
        self.assertEqual(result["rounds"], 3)
        self.assertEqual(result["plan"], "应比较哪些规格？")
        self.assertEqual(result["usage"]["total_tokens"], 100)
        self.send.assert_called_once()
        sent = json.loads(self.send.call_args.args[0].content)
        self.assertEqual(sent["messages"], preview["messages"])
        for question in result["questions"]:
            self.assertIn(question, sent["messages"][1]["content"])

    async def test_timeout_does_not_restart_graph(self):
        self.send.side_effect = httpx2.ReadTimeout("test-only")
        response = await self.client.post("/research/workflow", json={
            "topic": "咖啡价格", "confirm_cost": True,
        })
        self.assertEqual(response.status_code, 504)
        self.assertNotIn("test-only", response.text)
        self.send.assert_called_once()
