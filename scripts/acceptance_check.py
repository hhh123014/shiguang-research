"""本机前后端验收。保留历史记录，未通过时返回非零退出码。"""
import json, sys, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"
checks = []

def call(method, path, body=None):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"content-type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e: return e.code, dict(e.headers), e.read()

def check(cid, name, ok, detail): checks.append({"id": cid, "name": name, "ok": bool(ok), "detail": str(detail)[:500]})

def js(raw):
    try: return json.loads(raw)
    except Exception: return None

st, hd, raw = call("GET", "/health"); j = js(raw); check("S01","/health 200 且 status=ok", st==200 and j and j.get("status")=="ok", f"{st} {j}")
st, hd, raw = call("GET", "/"); html=raw.decode("utf-8","ignore"); check("S02","/ 返回 React 构建 index", st==200 and 'id="root"' in html and "/assets/" in html, f"{st} {len(html)}B")
st2, _, raw2 = call("GET", "/ui"); check("S03","/ui 与 / 同一 React 入口", st2==200 and b'id="root"' in raw2, f"{st2}")
import re
refs=re.findall(r'/assets/[^"\s]+', html); okassets=True; det=[]
for ref in refs:
    x,_,b=call("GET",ref); okassets &= x==200 and len(b)>0; det.append(f"{ref}={x}")
check("S04","所有 Vite hashed JS/CSS 资源 200", okassets and len(refs)>=2, "; ".join(det))
st,_,_=call("GET","/docs"); check("S05","/docs 接口文档可打开", st==200, st)
st, _, raw = call("GET", "/openapi.json")
schema = js(raw) or {}
paths = schema.get("paths", {})
sys.path.insert(0, str(ROOT))
from server import app

def operations(routes):
    return {(path, method) for path, entry in routes.items() for method in entry
            if method in {"get", "post", "put", "patch", "delete"}}

expected, actual = operations(app.openapi()["paths"]), operations(paths)
check("S06", "公开接口与本机源码一致", st == 200 and actual == expected and bool(expected),
      f"公开接口 {len(actual)}，缺少 {sorted(expected - actual)}，多出 {sorted(actual - expected)}")
approval = "/research/report/full/approvals/{thread_id}/resume"
full_body = paths.get("/research/report/full", {}).get("post", {}).get("requestBody", {})
ref = full_body.get("content", {}).get("application/json", {}).get("schema", {}).get("$ref", "")
fields = schema.get("components", {}).get("schemas", {}).get(ref.split("/")[-1], {}).get("properties", {})
check("S11", "研报支持按需人工审批且默认不启用", (approval, "post") in actual and
      fields.get("require_approval", {}).get("default") is False, "检查审批开关和恢复路径")
st, _, raw = call("GET", "/research/evaluations/question-set")
cases = json.loads((ROOT / "backend/repository/evaluation/evaluation_set.json").read_text(encoding="utf-8"))
live = (js(raw) or {}).get("items", [])
case_ids = {x["case_id"] for x in cases}
check("F01", "题集逐题一致且编号唯一", st == 200 and live == cases and
      len(case_ids) == len(cases) > 0, f"接口 {len(live)} 题，本地 {len(cases)} 题")
st,_,raw=call("GET","/research/evaluation-experiment"); ev=js(raw) or {}; check("F02","质量实验指标：hit@1=1 总令牌4260", st==200 and ev.get("retrieval",{}).get("hit_rate_at_1")==1 and ev.get("generation",{}).get("total_tokens")==4260, f"hit1={ev.get('retrieval',{}).get('hit_rate_at_1')} tok={ev.get('generation',{}).get('total_tokens')}")
st,_,raw=call("GET","/research/usage"); us=js(raw) or {}; check("F03","/research/usage 返回账本 summary+recent", st==200 and "summary" in us and "recent" in us, list(us)[:4])
st,_,raw=call("GET","/research/tasks"); tl=js(raw) or {}; items=tl.get("items",[]); tid=Path(ROOT/"output/step31_acceptance_seed.txt").read_text().strip(); seed=[x for x in items if x.get("task_id")==tid]; check("F04","任务列表含第31步验收样本且 completed", st==200 and bool(seed) and seed[0].get("status")=="completed", f"{len(items)} tasks; seed={bool(seed)}")
st,_,raw=call("GET",f"/research/tasks/{tid}/report"); rep=js(raw) or {}; check("F05","完整报告视图：3节、2图、旧警告清空", st==200 and len(rep.get("sections",[]))==3 and len(rep.get("charts",[]))==2 and all(not x.get("warnings") for x in rep.get("sections",[])), f"sec={len(rep.get('sections',[]))} charts={len(rep.get('charts',[]))}")
check("F06","报告 Markdown 有图表段与两张 SVG 链接", "## 图表" in rep.get("markdown","") and "charts/C1.svg" in rep.get("markdown","") and "charts/C2.svg" in rep.get("markdown",""), "charts links")
for fmt,needle in (("markdown","## 图表"),("html","<svg"),("json", '"charts"')):
    st,_,raw=call("GET",f"/research/tasks/{tid}/export?fmt={fmt}"); check("F07_"+fmt,f"导出 {fmt} 200 且含图表", st==200 and needle in raw.decode("utf-8","ignore"), f"{st} {len(raw)}B")
st,_,raw=call("GET","/research/tasks/00000000000000000000000000000000/report"); check("F08","不存在任务报告返回404", st==404, st)
st, _, raw = call("POST", "/research/retrieve", {"question": cases[0]["question"], "top_k": 5, "strategy": "rerank"})
matches = (js(raw) or {}).get("matches", [])
first = matches[0].get("chunk_id") if matches else None
check("S07", "首题重排第一名命中预先标注的出处", st == 200 and first in cases[0]["expected_source_ids"],
      f"{st} {cases[0]['case_id']} top1={first}")
st,_,raw=call("POST","/research/answer",{"question":"咖啡教学样本里，甲店拿铁的实付价是多少？","top_k":3}); ar=js(raw) or {}; check("S08","答案接口 confirm_cost 默认 false -> preview 且 model_called=false", st==200 and ar.get("preview")==True and ar.get("model_called")==False, f"status={ar.get('status')} preview={ar.get('preview')}")
st,_,raw=call("POST","/research/report/full",{"topic":"咖啡教学样本里，甲店拿铁的实付价是多少？"}); fr=js(raw) or {}; check("S09","一体化入口默认仅免费预览：model_called=false, search_attempted=false", st==200 and fr.get("preview")==True and fr.get("model_called")==False and fr.get("search_attempted")==False, f"{fr.get('preview')} {fr.get('model_called')} {fr.get('search_attempted')}")
st,_,raw=call("POST","/research/report/full",{"topic":"咖啡教学样本里，甲店拿铁的实付价是多少？","confirm_cost":True,"confirm_search":False}); fr2=js(raw) or {}; check("S10","只开一个确认仍只预览，无外部调用", st==200 and fr2.get("preview")==True and fr2.get("model_called")==False, f"preview={fr2.get('preview')}")
st,_,raw=call("POST","/research/review-graph/start",{"topic":"第31步人工审批验收","draft":"验收草稿"}); gs=js(raw) or {}; thread=gs.get("thread_id"); check("H01","review-graph start -> interrupt 暂停", st==200 and gs.get("is_interrupted")==True and gs.get("next")==["human_gate"], f"{st} next={gs.get('next')}")
st,_,raw=call("GET",f"/research/review-graph/{thread}"); gg=js(raw) or {}; check("H02","GET thread 能读回检查点 interrupt", st==200 and gg.get("is_interrupted")==True, st)
st,_,raw=call("POST",f"/research/review-graph/{thread}/resume",{"decision":"approve","feedback":"验收通过"}); gr=js(raw) or {}; check("H03","Command(resume) approve -> completed", st==200 and gr.get("status")=="completed", f"{gr.get('status')}")
st,_,raw=call("GET","/research/review-graph/00000000000000000000000000000000"); check("H04","未知 thread 返回404", st==404, st)
st,_,raw=call("POST","/research/tasks/"+tid+"/charts",{"title":"造数测试","unit":"元","section_id":"S1","labels":["库迪","瑞幸"],"values":[11.9,99.9],"reference_ids":[3]}); check("E01","图表造数被422拒绝（原句无此数）", st==422, st)
st,hd,_=call("GET","/health"); check("E02","响应带 X-Request-ID", bool(hd.get("X-Request-ID") or hd.get("x-request-id")), hd.get("X-Request-ID") or hd.get("x-request-id"))
log=ROOT/"output/logs/app.jsonl"; oklog=log.exists() and '"event": "request_completed"' in log.read_text(encoding="utf-8")[-200000:].replace('": "', '": "') ; txt=log.read_text(encoding="utf-8") if log.exists() else ""; check("E03","JSONL 请求日志含 request_completed 与 request_id", "request_completed" in txt and "request_id" in txt, f"{len(txt)} chars")
st,_,_=call("GET","/no-such-route"); check("E04","未知路由 404", st==404, st)

passed=sum(x["ok"] for x in checks); result={"step":34,"base_url":BASE,"total":len(checks),"passed":passed,"failed":len(checks)-passed,"checks":checks}
(ROOT / "reports").mkdir(parents=True, exist_ok=True)
(ROOT/"reports/step34-acceptance.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
lines = ["# 第34步更新后的前后端验收", "", f"验收通过 {passed}/{len(checks)} 项。仅调用本机服务。", "", "| 编号 | 验收项 | 结果 | 证据 |", "| --- | --- | --- | --- |"]
for c in checks: lines.append(f"| {c['id']} | {c['name']} | {'✅' if c['ok'] else '❌'} | {c['detail'].replace('|','/').replace(chr(10),' ')} |")
lines += ["", "历史六题生成指标与当前检索题集分开核对。报告下载使用原有教学任务，审批用模拟草稿。浏览器交互、容器部署和真实模型调用另行验证。"]
(ROOT/"reports/step34-acceptance.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(json.dumps({"total":len(checks),"passed":passed,"failed":[x['id'] for x in checks if not x['ok']]}))
sys.exit(0 if passed == len(checks) else 1)
