"""保留真实的 LangChain 调用链，拦截发到网络前的最后一步。"""

import json
import unittest
from unittest.mock import patch

import httpx2

from server import app


class PlanTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        transport = httpx2.ASGITransport(app=app)
        self.client = httpx2.AsyncClient(transport=transport, base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.key = self.enterContext(patch("deepseek_client.read_api_key", return_value="test-only"))
        self.send = self.enterContext(patch.object(httpx2.HTTPTransport, "handle_request"))
        self.body = {"topic": "  咖啡价格  ", "confirm_cost": True}

    async def submit(self):
        return await self.client.post("/research/plan", json=self.body)

    async def test_preview_and_echo_never_send(self):
        body = {"topic": "咖啡价格"}
        echo = await self.client.post("/research", json=body)
        self.assertEqual(echo.json()["topic"], "咖啡价格")
        for payload in (body, {**body, "confirm_cost": False}):
            result = (await self.client.post("/research/plan", json=payload)).json()
            self.assertTrue(result["preview"])
            self.assertEqual(result["messages"][0]["role"], "system")
            self.assertEqual(result["messages"][1], {"role": "user", "content": "咖啡价格"})
        self.key.assert_not_called()
        self.send.assert_not_called()

    async def test_reject_invalid_input_before_call(self):
        for body in ({"topic": "  ", "confirm_cost": True}, {"topic": "价格", "confirm_cost": "true"}):
            response = await self.client.post("/research/plan", json=body)
            self.assertEqual(response.status_code, 422)
        self.send.assert_not_called()

    async def test_no_key(self):
        self.key.return_value = ""
        self.assertEqual((await self.submit()).status_code, 503)
        self.send.assert_not_called()

    async def test_success_and_request_matches_preview(self):
        self.body["topic"] = "  咖啡{价格}  "
        preview = await self.client.post("/research/plan", json={"topic": self.body["topic"]})
        usage = {
            "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
            "prompt_cache_hit_tokens": 30, "prompt_cache_miss_tokens": 70,
            "prompt_tokens_details": {"cached_tokens": 30},
        }
        self.send.return_value = httpx2.Response(200, json={
            "id": "offline", "object": "chat.completion", "model": "deepseek-flash", "created": 1,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "  怎么比较同款饮品？  ",
            }}],
            "usage": usage,
        })
        response = await self.submit()
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertFalse(result["preview"])
        self.assertEqual(result["topic"], "咖啡{价格}")
        self.assertEqual(result["plan"], "怎么比较同款饮品？")
        self.assertEqual(result["usage"], usage)
        self.assertNotIn("test-only", response.text)

        self.send.assert_called_once()
        request = self.send.call_args.args[0]
        self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
        self.assertEqual(request.headers["Authorization"], "Bearer test-only")
        payload = json.loads(request.content)
        self.assertEqual(payload["messages"], preview.json()["messages"])
        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(payload["max_tokens"], 512)
        self.assertFalse(payload["stream"])
        self.assertNotIn("test-only", str(payload))

    async def test_errors_do_not_reveal_credentials(self):
        for status, message in [(401, "密钥"), (402, "余额"), (429, "频繁"), (500, "暂时")]:
            self.send.return_value = httpx2.Response(status, json={"error": {"message": "test-only"}})
            response = await self.submit()
            self.assertEqual(response.status_code, 502)
            self.assertIn(message, response.json()["detail"])
            self.assertNotIn("test-only", response.text)
        self.assertEqual(self.send.call_count, 4)

    async def test_timeout_no_retry(self):
        self.send.side_effect = httpx2.ReadTimeout("test-only")
        response = await self.submit()
        self.assertEqual(response.status_code, 504)
        self.assertNotIn("test-only", response.text)
        self.send.assert_called_once()

    async def test_incomplete_response(self):
        for reason, text in (("length", "未完成"), ("stop", " ")):
            self.send.return_value = httpx2.Response(200, json={
                "choices": [{"index": 0, "finish_reason": reason,
                             "message": {"role": "assistant", "content": text}}],
            })
            self.assertEqual((await self.submit()).status_code, 502)

    async def test_empty_choices(self):
        self.send.return_value = httpx2.Response(200, json={"choices": []})
        self.assertEqual((await self.submit()).status_code, 502)

    async def test_network_failure(self):
        self.send.side_effect = httpx2.ConnectError("test-only")
        response = await self.submit()
        self.assertEqual(response.status_code, 502)
        self.assertIn("网络", response.json()["detail"])
        self.assertNotIn("test-only", response.text)
        self.send.assert_called_once()
