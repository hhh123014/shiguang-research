"""第34步：20题固定集 × 4种检索策略的本地真实对照实验。只调用本地 /research/retrieve，无外部付费。"""
import json, time, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; BASE="http://127.0.0.1:8000"
def post(path,body):
    req=urllib.request.Request(BASE+path,data=json.dumps(body,ensure_ascii=False).encode(),headers={"content-type":"application/json"},method="POST")
    with urllib.request.urlopen(req,timeout=120) as r: return json.loads(r.read())
cases=json.loads((ROOT/"backend/repository/evaluation/evaluation_set.json").read_text(encoding="utf-8"))
strategies=["vector","keyword","hybrid","rerank"]; allrows=[]; summary={}
for st in strategies:
    rows=[]; t0=time.perf_counter()
    for c in cases:
        t=time.perf_counter(); d=post("/research/retrieve",{"question":c["question"],"strategy":st,"top_k":5}); ms=round((time.perf_counter()-t)*1000,1)
        ids=[m.get("chunk_id") for m in d.get("matches",[])]; exp=set(c["expected_source_ids"])
        hit1=int(bool(ids[:1] and ids[0] in exp)); hit3=int(any(x in exp for x in ids[:3])); hit5=int(any(x in exp for x in ids[:5])); rr=0
        for i,x in enumerate(ids[:5],1):
            if x in exp: rr=1/i; break
        rows.append({"case_id":c["case_id"],"strategy":st,"top5":ids,"hit1":hit1,"hit3":hit3,"hit5":hit5,"reciprocal_rank":rr,"elapsed_ms":ms})
    n=len(rows); summary[st]={"n":n,"hit_rate_at_1":round(sum(x["hit1"] for x in rows)/n,4),"hit_rate_at_3":round(sum(x["hit3"] for x in rows)/n,4),"hit_rate_at_5":round(sum(x["hit5"] for x in rows)/n,4),"mrr":round(sum(x["reciprocal_rank"] for x in rows)/n,4),"avg_latency_ms":round(sum(x["elapsed_ms"] for x in rows)/n,1),"total_latency_ms":round((time.perf_counter()-t0)*1000,1)}
    print(st,summary[st]); allrows+=rows
out={"date":"2026-12-20","dataset_size":len(cases),"top_k":5,"strategies":summary,"rows":allrows,"note":"本地 BGE-M3/关键词/融合/重排，真实请求 /research/retrieve；无外部调用、无模型费用。"}
(ROOT / "reports").mkdir(parents=True, exist_ok=True)
(ROOT/"reports/step34-strategy-comparison.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
