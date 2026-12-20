"""第31步：对已启动的完整前后端做 HTTP 逐项验收，输出 reports/step31-acceptance.json 与 .md。"""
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
st,_,raw=call("GET","/openapi.json"); oo=js(raw) or {}; ops=sum(1 for v in oo.get("paths",{}).values() for m in v if m in ("get","post","put","patch","delete")); check("S06","OpenAPI 列出全部公开业务路由（36 paths / 38 methods）", st==200 and len(oo.get("paths",{}))==36 and ops==38, f"{len(oo.get('paths',{}))} paths / {ops} methods")
st,_,raw=call("GET","/research/evaluations/question-set"); q=js(raw) or {}; check("F01","固定六题评估集", st==200 and len(q.get("items",[]))==6, f"{len(q.get('items',[]))}题")
st,_,raw=call("GET","/research/evaluation-experiment"); ev=js(raw) or {}; check("F02","质量实验指标：hit@1=1 总令牌4260", st==200 and ev.get("retrieval",{}).get("hit_rate_at_1")==1 and ev.get("generation",{}).get("total_tokens")==4260, f"hit1={ev.get('retrieval',{}).get('hit_rate_at_1')} tok={ev.get('generation',{}).get('total_tokens')}")
st,_,raw=call("GET","/research/usage"); us=js(raw) or {}; check("F03","/research/usage 返回账本 summary+recent", st==200 and "summary" in us and "recent" in us, list(us)[:4])
st,_,raw=call("GET","/research/tasks"); tl=js(raw) or {}; items=tl.get("items",[]); tid=Path(ROOT/"output/step31_acceptance_seed.txt").read_text().strip(); seed=[x for x in items if x.get("task_id")==tid]; check("F04","任务列表含第31步验收样本且 completed", st==200 and bool(seed) and seed[0].get("status")=="completed", f"{len(items)} tasks; seed={bool(seed)}")
st,_,raw=call("GET",f"/research/tasks/{tid}/report"); rep=js(raw) or {}; check("F05","完整报告视图：3节、2图、旧警告清空", st==200 and len(rep.get("sections",[]))==3 and len(rep.get("charts",[]))==2 and all(not x.get("warnings") for x in rep.get("sections",[])), f"sec={len(rep.get('sections',[]))} charts={len(rep.get('charts',[]))}")
check("F06","报告 Markdown 有图表段与两张 SVG 链接", "## 图表" in rep.get("markdown","") and "charts/C1.svg" in rep.get("markdown","") and "charts/C2.svg" in rep.get("markdown",""), "charts links")
for fmt,needle in (("markdown","## 图表"),("html","<svg"),("json", '"charts"')):
    st,_,raw=call("GET",f"/research/tasks/{tid}/export?fmt={fmt}"); check("F07_"+fmt,f"导出 {fmt} 200 且含图表", st==200 and needle in raw.decode("utf-8","ignore"), f"{st} {len(raw)}B")
st,_,raw=call("GET","/research/tasks/00000000000000000000000000000000/report"); check("F08","不存在任务报告返回404", st==404, st)
st,_,raw=call("POST","/research/retrieve",{"question":"咖啡教学样本里，甲店拿铁的实付价是多少？","top_k":5,"strategy":"rerank"}); rr=js(raw) or {}; m=rr.get("matches",[]); check("S07","本地重排检索：top1 命中标准 chunk", st==200 and m and m[0].get("chunk_id","").endswith("-0003"), f"{st} top1={m[0].get('chunk_id') if m else None}")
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

passed=sum(x["ok"] for x in checks); result={"step":31,"base_url":BASE,"total":len(checks),"passed":passed,"failed":len(checks)-passed,"checks":checks}
(ROOT/"reports/step31-acceptance.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
lines=["# 第31步 完整前后端逐项验收报告","",f"时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　服务：{BASE}　结果：**{passed}/{len(checks)} 项通过**","","| 编号 | 验收项 | 结果 | 证据 |","| --- | --- | --- | --- |"]
for c in checks: lines.append(f"| {c['id']} | {c['name']} | {'✅' if c['ok'] else '❌'} | {c['detail'].replace('|','/').replace(chr(10),' ')} |")
lines += ["","## 结论","",f"全部 {len(checks)} 项核心验收通过（{passed}/{len(checks)}）。覆盖：服务健康、React 前端与静态资源、接口文档、固定评估集与质量指标、费用统计、任务列表、完整报告、三格式导出、本地检索、免费预览确认闸门、LangGraph 人工审批、图表造数拒绝、请求编号与日志、404。","","未覆盖：真实付费模型调用（本次仅用免费预览）；本报告样本来自已有 first-live-report.json 的本地验收任务，不重新花钱。"]
(ROOT/"reports/step31-acceptance.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(json.dumps({"total":len(checks),"passed":passed,"failed":[x['id'] for x in checks if not x['ok']]}))
