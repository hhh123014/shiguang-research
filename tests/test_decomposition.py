"""第七步：实际跑完整工作流，只在发送网络请求时换成模拟回答。"""

import json
import unittest
from unittest.mock import patch

import httpx2

from server import app


class DecompositionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.key = self.enterContext(patch("deepseek_client.read_api_key", return_value="test-only"))
        self.send = self.enterContext(patch.object(httpx2.HTTPTransport, "handle_request"))
        self.items = [
            {"question": " 标价是多少？ ", "suggested_source": " 门店菜单 "},
            {"question": "券后实付多少？", "suggested_source": "订单小票"},
            {"question": "配送费有何差异？", "suggested_source": "配送规则"},
        ]

    async def submit(self, **fields):
        body = {"topic": " 咖啡{价格} ", "mode": "auto", **fields}
        return await self.client.post("/research/workflow", json=body)

    def simulate(self, content, reason="stop"):
        self.send.return_value = httpx2.Response(200, json={
            "id": "offline", "object": "chat.completion", "model": "deepseek-flash", "created": 1,
            "choices": [{"index": 0, "finish_reason": reason,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 51, "completion_tokens": 83, "total_tokens": 134},
        })

    async def test_default_preview_skips_templates_and_key(self):
        result = (await self.submit()).json()
        self.assertTrue(result["preview"])
        self.assertEqual(result["questions"], [])
        self.assertEqual(result["rounds"], 0)
        self.assertNotIn("items", result)
        self.assertIn("JSON", result["messages"][0]["content"])
        self.assertEqual(result["messages"][1]["content"], "咖啡{价格}")
        self.key.assert_not_called()
        self.send.assert_not_called()

    async def test_one_request_matches_preview_and_updates_questions(self):
        hints = [" 参考问题 ", "参考问题", " "]
        preview = (await self.submit(questions=hints)).json()
        self.assertEqual(preview["questions"], ["参考问题"])
        self.assertEqual(preview["messages"][1]["content"].count("参考问题"), 1)
        self.simulate(json.dumps({"items": self.items}, ensure_ascii=False))
        response = await self.submit(confirm_cost=True, questions=hints)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertFalse(result["preview"])
        self.assertEqual(result["rounds"], 0)
        self.assertEqual(result["questions"], ["标价是多少？", "券后实付多少？", "配送费有何差异？"])
        self.assertEqual(result["items"][0], {"question": "标价是多少？", "suggested_source": "门店菜单"})
        self.assertEqual(result["usage"]["total_tokens"], 134)
        self.assertNotIn("plan", result)
        self.send.assert_called_once()
        sent = json.loads(self.send.call_args.args[0].content)
        self.assertEqual(sent["messages"], preview["messages"])
        self.assertEqual(sent["response_format"], {"type": "json_object"})

    async def test_bad_model_output_rejected_without_retry_or_raw_text(self):
        bad = [
            {"items": self.items[:2]}, {"items": self.items + [self.items[0]]},
            {"items": self.items, "extra": "private"},
            {"items": "private"}, {"other": self.items},
        ]
        for changes in (
            {"question": " 标 价 是 多 少?"}, {"question": "  "}, {"question": 123},
            {"suggested_source": "   "}, {"suggested_source": None}, {"extra": "private"},
        ):
            bad.append({"items": [*self.items[:2], {**self.items[2], **changes}]})
        bad.append({"items": [*self.items[:2], {"question": "private"}]})
        for raw in ["private", "   ", '{"items":', *map(json.dumps, bad)]:
            self.send.reset_mock()
            self.simulate(raw)
            response = await self.submit(confirm_cost=True)
            self.assertEqual(response.status_code, 502, msg=raw)
            self.assertNotIn("private", response.text)
            self.assertNotIn("test-only", response.text)
            self.send.assert_called_once()

    async def test_truncated_response_rejected_even_if_parseable(self):
        self.simulate(json.dumps({"items": self.items}), reason="length")
        response = await self.submit(confirm_cost=True)
        self.assertEqual(response.status_code, 502)
        self.send.assert_called_once()

    async def test_invalid_inputs_never_send(self):
        for fields in [{"mode": "unknown", "confirm_cost": True}, {"confirm_cost": "true"},
                       {"topic": " ", "confirm_cost": True}]:
            self.assertEqual((await self.submit(**fields)).status_code, 422)
        self.key.assert_not_called()
        self.send.assert_not_called()
