import { useEffect, useState } from 'react'

async function api(path, options) {
  const response = await fetch(path, options)
  const text = await response.text()
  let data
  try { data = JSON.parse(text) } catch { data = { detail: text } }
  if (!response.ok) throw new Error(data.detail || ('HTTP ' + response.status))
  return data
}

const VIEWS = [
  ['new', '① 新建研究'],
  ['tasks', '② 任务与报告'],
  ['quality', '③ 质量评估'],
]

function Badge({ value }) {
  const tone = value === 'partial' || value === 'awaiting_usage_check' ? 'badge partial' : 'badge'
  return <span className={tone}>{value}</span>
}

function NewResearch({ onOpenTask }) {
  const [topic, setTopic] = useState('')
  const [webQuery, setWebQuery] = useState('')
  const [topK, setTopK] = useState(5)
  const [confirmCost, setConfirmCost] = useState(false)
  const [confirmSearch, setConfirmSearch] = useState(false)
  const [busy, setBusy] = useState(false)
  const [log, setLog] = useState('等待输入主题。')
  const canRun = topic.trim() && confirmCost && confirmSearch && !busy

  const payload = (preview) => {
    const body = { topic: topic.trim(), top_k: Number(topK), confirm_cost: preview ? false : confirmCost, confirm_search: preview ? false : confirmSearch }
    if (webQuery.trim()) body.web_query = webQuery.trim()
    return body
  }
  async function preview() {
    try {
      setLog('正在请求免费预览...')
      const d = await api('/research/report/full', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload(true)) })
      setLog(d.message || '这是免费预览，不会调用外部服务。')
    } catch (e) { setLog('失败：' + e.message) }
  }
  async function run() {
    if (!window.confirm('这会真实调用 DeepSeek 与 Tavily 并产生费用，继续吗？')) return
    setBusy(true); setLog('正在执行全流程，请稍候...')
    try {
      const d = await api('/research/report/full', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(payload(false)) })
      setLog('完成：' + d.status + '，任务 ' + d.task_id)
      if (d.task_id) onOpenTask(d.task_id)
    } catch (e) { setLog('失败：' + e.message) } finally { setBusy(false) }
  }
  return <section>
    <h1>从一条主题，到一份可追溯的研报</h1>
    <p className="sub">输入主题，自动拆题 → 搜索证据 → 大纲 → 逐节写作 → 存任务。</p>
    <div className="card">
      <label htmlFor="topic">研究主题</label>
      <textarea id="topic" value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="例：瑞幸咖啡和库迪咖啡的拿铁价格对比" />
      <div className="row">
        <div><label htmlFor="web_query">公开搜索词（可选，默认用主题）</label><input id="web_query" type="text" value={webQuery} onChange={(e) => setWebQuery(e.target.value)} /></div>
        <div><label htmlFor="top_k">每题最多选几段</label><input id="top_k" type="number" value={topK} min="2" max="8" onChange={(e) => setTopK(e.target.value)} /></div>
      </div>
      <div className="checks">
        <label className="checkline"><input id="confirmCost" type="checkbox" checked={confirmCost} onChange={(e) => setConfirmCost(e.target.checked)} /> 我确认调用 DeepSeek（拆题与逐节生成）会产生费用</label>
        <label className="checkline"><input id="confirmSearch" type="checkbox" checked={confirmSearch} onChange={(e) => setConfirmSearch(e.target.checked)} /> 我确认调用 Tavily（一条公开词搜索）会产生费用</label>
      </div>
      <button className="ghost" onClick={preview} disabled={busy || !topic.trim()}>免费预览（不调用）</button>
      <button className="primary" onClick={run} disabled={!canRun}>确认并生成研报</button>
      <div className="steps"><span>1 拆题</span><span>2 一次搜索</span><span>3 大纲</span><span>4 逐节生成</span><span>5 存任务</span></div>
      <div className="log">{log}</div>
    </div>
  </section>
}

function ReportReader({ report, html }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    const file = URL.createObjectURL(new Blob([html], { type: 'text/html;charset=utf-8' }))
    setUrl(file)
    return () => URL.revokeObjectURL(file)
  }, [html])

  if (!url) return null
  return <div className="reader">
    <div className="reader-tools">
      <span>报告预览 · 修订 {report.revision_history.length} 条</span>
      <a href={url} target="_blank" rel="noopener noreferrer">独立阅读 ↗</a>
      <a href={url} download={(report.title || '拾光研报') + '.html'}>下载网页版</a>
    </div>
    <iframe id="reportFrame" title="完整研报" sandbox="allow-popups allow-popups-to-escape-sandbox" src={url} />
  </div>
}

function TasksView({ focusTask }) {
  const [tasks, setTasks] = useState([])
  const [error, setError] = useState('')
  const [report, setReport] = useState(null)
  const [reportHtml, setReportHtml] = useState('')
  async function load() {
    try { const d = await api('/research/tasks'); setTasks(d.items || []); setError('') }
    catch (e) { setError(e.message) }
  }
  async function openTask(id) {
    try {
      const d = await api('/research/tasks/' + id + '/report')
      const h = await fetch('/research/tasks/' + id + '/export?fmt=html')
      if (!h.ok) throw new Error('无法加载报告预览')
      const html = await h.text()
      setError(''); setReportHtml(html); setReport(d)
    } catch (e) { setError('这个任务还没有可查看的报告：' + e.message) }
  }
  useEffect(() => { load().then(() => { if (focusTask) openTask(focusTask) }) }, [focusTask])
  return <section>
    <h1>任务与报告</h1><p className="sub">服务重启后仍可找到保存的任务与报告。</p>
    {error && <p className="err">{error}</p>}
    <div className="card">
      <button className="ghost" onClick={load}>刷新列表</button>
      <div className="task-list">
        {tasks.length === 0 ? <p className="muted">还没有任务。先去新建研究。</p> : tasks.map((t) => <button className="task" key={t.task_id} onClick={() => openTask(t.task_id)}><span><b>{t.topic}</b><br /><small>{t.task_id}</small></span><Badge value={t.status} /></button>)}
      </div>
    </div>
    {report && <ReportReader key={report.task_id} report={report} html={reportHtml} />}
  </section>
}

function QualityView() {
  const [data, setData] = useState(null)
  const [questions, setQuestions] = useState([])
  const [usage, setUsage] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => { (async () => {
    try { setData(await api('/research/evaluation-experiment')); setQuestions((await api('/research/evaluations/question-set')).items || []); setUsage(await api('/research/usage')) }
    catch (e) { setError(e.message) }
  })() }, [])
  if (error) return <section><h1>质量评估</h1><p className="err">{error}</p></section>
  if (!data) return <section><h1>质量评估</h1><p className="muted">加载中...</p></section>
  const r = data.retrieval, g = data.generation
  const kpis = [['前1名命中', Math.round(r.hit_rate_at_1 * 100) + '%'], ['有回答率', Math.round(g.answered_rate * 100) + '%'], ['标准词全对', Math.round(g.answer_accuracy * 100) + '%'], ['引用支持率', Math.round(g.citation_support_rate * 100) + '%'], ['检索均耗时', r.avg_latency_ms + ' ms'], ['生成均耗时', g.avg_latency_ms + ' ms'], ['总令牌', g.total_tokens], ['题数', r.case_count]]
  return <section><h1>质量评估</h1><p className="sub">下列指标来自第 26 步的 6 道教学题。下方题库已扩充，这组历史成绩只适用于当时的 6 道题。</p>
    <div className="kpis">{kpis.map(([k, v]) => <div className="kpi" key={k}><b>{v}</b><small>{k}</small></div>)}</div>
    <div className="card"><h2>实验说明</h2><p className="muted">六题来自咖啡教学样本；检索为真实本地 BGE-M3+Milvus 重排，生成为获授权的 6 次真实 DeepSeek 调用。</p><p className="muted">{data.notes.join('　')}</p></div>
    <div className="card"><h2>当前检索题库（{questions.length} 题）</h2><ol>{questions.map((q) => <li key={q.case_id}><b>{q.case_id}</b>　{q.question}</li>)}</ol></div>
    {usage && <div className="card"><h2>调用费用统计（本机账本）</h2><div className="kpis"><div className="kpi"><b>{usage.summary.deepseek_calls}</b><small>DeepSeek 调用</small></div><div className="kpi"><b>{usage.summary.total_tokens}</b><small>总令牌</small></div><div className="kpi"><b>¥{usage.summary.estimated_cost_cny}</b><small>估算费用（不是账单）</small></div><div className="kpi"><b>{usage.summary.tavily_calls}</b><small>Tavily 搜索次数</small></div></div><p className="muted">{usage.summary.pricing}</p></div>}
  </section>
}

export default function App() {
  const [view, setView] = useState('new')
  const [focusTask, setFocusTask] = useState(null)
  const goTask = (id) => { setFocusTask(id); setView('tasks') }
  return <div>
    <header><div className="logo">拾光<span>研报</span></div><div className="topnav"><a href="/docs" target="_blank" rel="noreferrer">接口文档</a><a href="/ui">研究台</a></div></header>
    <div className="layout">
      <aside><div className="eyebrow">STUDY REPORT WORKBENCH</div><nav>{VIEWS.map(([key, label]) => <button key={key} data-view={key} className={view === key ? 'active' : ''} onClick={() => setView(key)}>{label}</button>)}</nav><div className="tip">所有付费操作默认关闭。只有明确勾选 DeepSeek 与 Tavily 两项确认才会发生外部调用和费用。</div></aside>
      <main>{view === 'new' && <NewResearch onOpenTask={goTask} />}{view === 'tasks' && <TasksView focusTask={focusTask} />}{view === 'quality' && <QualityView />}</main>
    </div>
    <footer>拾光研报 · 本机教学项目 · 页面不收集数据</footer>
  </div>
}
