"""保留真实工作流和 Tavily 客户端，在网络发送前拦截所有请求。"""

import asyncio
import json
import unittest
from unittest.mock import Mock, patch

import httpx
import httpx2

from server import app
from source_dedup import page_key


def page(title="同城菜单", url="https://example.org/menu"):
    return {"title": title, "url": url, "content": " 菜单价格摘录 ", "score": 0.84, "raw_content": "omit"}


def response(rows):
    result = Mock(status_code=200)
    result.json.return_value = {"results": rows}
    return result


class SearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        transport = httpx2.ASGITransport(app=app)
        self.client = httpx2.AsyncClient(transport=transport, base_url="http://testserver")
        self.addAsyncCleanup(self.client.aclose)
        self.key = self.enterContext(patch("tavily_client.read_search_key", return_value="test-only"))
        self.send = self.enterContext(patch.object(httpx.AsyncClient, "send"))
        self.model = self.enterContext(patch("research_workflow.generate_plan"))
        self.items = [{"question": q, "suggested_source": "菜单"} for q in ["标价？", "券后价？", "配送费？"]]
        self.model.return_value = {
            "plan": json.dumps({"items": self.items}), "model": "offline", "usage": {"total_tokens": 51},
        }

    async def submit(self, **fields):
        body = {"mode": "search", "topic": "咖啡价格", "questions": ["标价？"], **fields}
        return await self.client.post("/research/workflow", json=body)

    async def test_preview_no_key_and_no_service(self):
        result = (await self.submit(questions=[" 标价？ ", "标价？", " ", "实付？"])).json()
        self.assertTrue(result["preview"])
        self.assertEqual(result["questions"], ["标价？", "实付？"])
        self.assertEqual(result["search_count"], 0)
        self.assertEqual(result["search_results"], [])
        self.key.assert_not_called()
        self.send.assert_not_called()
        self.model.assert_not_called()

    async def test_search_only_preserves_order_and_empty_results(self):
        self.send.side_effect = [response([page(), page(url="javascript:void(0)")]), response([])]
        result = await self.submit(questions=["标价？", "实付？", "标价？"], confirm_search=True)
        self.assertEqual(result.status_code, 200, result.text)
        data = result.json()
        self.assertFalse(data["preview"])
        self.assertEqual(data["search_count"], 2)
        groups = data["search_results"]
        self.assertEqual([g["question"] for g in groups], ["标价？", "实付？"])
        self.assertEqual(groups[1]["results"], [])
        self.assertEqual(groups[0]["results"], [{
            "title": "同城菜单", "url": "https://example.org/menu", "content": "菜单价格摘录", "score": 0.84,
        }])
        self.assertNotIn("test-only", result.text)
        self.model.assert_not_called()
        self.assertEqual(self.send.call_count, 2)
        for call, question in zip(self.send.call_args_list, data["questions"]):
            request = call.args[0]
            self.assertEqual(str(request.url), "https://api.tavily.com/search")
            self.assertEqual(request.headers["Authorization"], "Bearer test-only")
            self.assertEqual(json.loads(request.content), {
                "query": question, "search_depth": "basic", "max_results": 3,
                "auto_parameters": False, "include_answer": False, "include_raw_content": False,
            })
            self.assertEqual(request.extensions["timeout"]["read"], 15)

    async def test_auto_search_only_after_validation_and_both_confirmations(self):
        self.send.return_value = response([page()] * 4)
        auto = {"mode": "auto", "confirm_cost": True}
        plan = (await self.submit(**auto)).json()
        self.assertNotIn("search_results", plan)
        self.send.assert_not_called()
        self.model.reset_mock()
        result = (await self.submit(**auto, confirm_search=True)).json()
        self.model.assert_called_once()
        self.assertEqual(result["items"], self.items)
        self.assertEqual(result["usage"], {"total_tokens": 51})
        self.assertEqual(result["search_count"], 3)
        self.assertEqual([json.loads(c.args[0].content)["query"] for c in self.send.call_args_list],
                         [item["question"] for item in self.items])
        self.assertEqual([len(g["results"]) for g in result["search_results"]], [3, 3, 3])
        self.assertEqual(result["raw_count"], 9)
        self.assertEqual(result["source_count"], 1)
        self.assertEqual(result["sources"][0]["questions"], result["questions"])
        self.send.reset_mock()
        self.model.return_value["plan"] = '{"items":[]}'
        invalid = await self.submit(**auto, confirm_search=True)
        self.assertEqual(invalid.status_code, 502)
        self.send.assert_not_called()

    async def test_invalid_requests_stop_before_either_service(self):
        for fields in [
            {"questions": []}, {"questions": [" "]}, {"questions": ["1", "2", "3", "4"]},
            {"confirm_search": "true"}, {"confirm_cost": True}, {"mode": "template"}, {"mode": "auto"},
        ]:
            result = await self.submit(**{"confirm_search": True, **fields})
            self.assertEqual(result.status_code, 422, fields)
        self.model.assert_not_called()
        self.key.assert_not_called()
        self.send.assert_not_called()

    async def test_keyless_has_no_authorization_header(self):
        self.key.return_value = ""
        self.send.return_value = response([])
        result = await self.submit(confirm_search=True)
        self.assertEqual(result.status_code, 200)
        headers = self.send.call_args.args[0].headers
        self.assertNotIn("Authorization", headers)
        self.assertEqual(headers["X-Tavily-Access-Mode"], "keyless")

    async def test_timeout_stops_batch_without_retry(self):
        self.send.side_effect = [response([]), httpx.ReadTimeout("test-only")]
        result = await self.submit(confirm_search=True, questions=["一", "二", "三"], search_concurrency=1)
        self.assertEqual(result.status_code, 504)
        self.assertEqual(self.send.call_count, 2)
        self.assertNotIn("test-only", result.text)

    async def test_bad_response_and_limits_never_show_raw_error(self):
        for status in [400, 401, 403, 429, 500]:
            error = Mock(status_code=status)
            error.json.return_value = {"detail": {"error": "test-only"}}
            error.raise_for_status.side_effect = httpx.HTTPError("test-only")
            self.send.return_value = error
            result = await self.submit(confirm_search=True)
            self.assertEqual(result.status_code, 502)
            self.assertNotIn("test-only", result.text)
        for rows in ["test-only", [{"title": "test-only"}], None]:
            self.send.return_value = response(rows)
            result = await self.submit(confirm_search=True)
            self.assertEqual(result.status_code, 502)
            self.assertNotIn("test-only", result.text)
        self.assertEqual(self.send.call_count, 8)

    async def test_concurrency_bound_and_output_order(self):
        # 前两个请求都开始后才让第二题先返回，第三题结束后才放行第一题。
        started = []
        finished = []
        third_done = asyncio.Event()
        first_started = asyncio.Event()
        active = peak = 0

        async def delayed(request, **_):
            nonlocal active, peak
            question = json.loads(request.content)["query"]
            started.append(question)
            active += 1
            peak = max(peak, active)
            if question == "一":
                first_started.set()
                await third_done.wait()
            elif question == "二":
                await first_started.wait()
            else:
                third_done.set()
            active -= 1
            finished.append(question)
            return response([page(question)])

        self.send.side_effect = delayed
        result = await asyncio.wait_for(
            self.submit(confirm_search=True, questions=["一", "二", "三"]), timeout=5
        )
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(peak, 2)
        self.assertCountEqual(started, ["一", "二", "三"])
        self.assertEqual(finished, ["二", "三", "一"])
        data = result.json()
        self.assertEqual([g["results"][0]["title"] for g in data["search_results"]], ["一", "二", "三"])
        self.assertEqual(data["sources"][0]["questions"], ["一", "二", "三"])
        self.assertEqual(data["sources"][0]["title"], "一")

    async def test_failed_search_does_not_start_waiting_question(self):
        both_started = asyncio.Event()
        started = []

        async def delayed(request, **_):
            question = json.loads(request.content)["query"]
            started.append(question)
            if question == "一":
                await both_started.wait()
                return response([])
            both_started.set()
            raise httpx.ReadTimeout("test-only")

        self.send.side_effect = delayed
        result = await asyncio.wait_for(
            self.submit(confirm_search=True, questions=["一", "二", "三"]), timeout=5
        )
        self.assertEqual(result.status_code, 504)
        self.assertNotIn("test-only", result.text)
        self.assertCountEqual(started, ["一", "二"])

    async def test_invalid_concurrency_never_sends(self):
        for value in [0, 4, "2", True, 1.5]:
            result = await self.submit(confirm_search=True, search_concurrency=value)
            self.assertEqual(result.status_code, 422)
        self.key.assert_not_called()
        self.send.assert_not_called()

    async def test_dedup_keeps_best_row_and_all_original_evidence(self):
        first = page("早期片段", "https://example.org/menu?id=7&city=sh&utm_source=a#top")
        first.pop("score")
        best = page("更相关的片段", "https://example.org/menu?city=sh&id=7")
        other = page("另一篇", "https://example.org/menu?city=sh&id=8")
        self.send.side_effect = [response([first, first]), response([best, other])]
        reply = await self.submit(confirm_search=True, questions=["标价", "实付"])
        data = reply.json()
        self.assertEqual((data["raw_count"], data["duplicate_count"], data["source_count"]), (4, 2, 2))
        self.assertEqual(data["sources"][0]["url"], best["url"])
        self.assertEqual(data["sources"][0]["title"], best["title"])
        self.assertEqual(data["sources"][0]["questions"], ["标价", "实付"])
        self.assertEqual(data["sources"][1]["questions"], ["实付"])
        self.assertEqual(data["search_results"][0]["results"][0]["url"], first["url"])

    async def test_empty_search_produces_empty_sources(self):
        self.send.return_value = response([])
        result = (await self.submit(confirm_search=True)).json()
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["duplicate_count"], 0)
        self.assertEqual(result["source_count"], 0)

    def test_distinct_pages_stay_distinct(self):
        base = "https://example.org/menu"
        for suffix in ["/More", "/more", "#/product/1", "#/product/2", "?q=1&q=2", "?q=2&q=1"]:
            self.assertNotEqual(page_key(base), page_key(base + suffix))
        self.assertNotEqual(page_key(base + "?q=1&q=2"), page_key(base + "?q=2&q=1"))
        self.assertEqual(page_key(base + "?fbclid=x"), page_key(base + "#price"))
