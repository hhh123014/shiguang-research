# 拾光研报

拾光研报是一个面向行业研究和竞品分析的本地应用。输入研究主题，系统将它拆成三个可核查的问题，从本地文档和公开网页中筛选证据，生成带引用的分节报告。你可以在写作前审批大纲，也可以在生成后逐条复核和修订。

## 研报预览

以瑞幸和库迪的拿铁价格对比为例，打开报告就能并排查看核心发现和价格图表。点击研究问题可跳到对应章节，点击引用编号可回查网页出处或本地文档页码。图中价格取自示例资料，仅用于展示报告样式。

![桌面版研报，展示拿铁零售价对比、资料引用和研究问题目录](assets/report-desktop.png)

<details>
<summary>查看手机端效果</summary>

<img src="assets/report-mobile.png" alt="手机端研报，核心发现和价格对比图按单栏排列" width="390">

</details>

在研究台的「任务与报告」中打开已生成的报告，选择「独立阅读」可在新标签页浏览，选择「下载网页版」可离线查看。需要 PDF 时，在独立阅读页使用浏览器的打印功能，选择 A4 纸张并保存为 PDF。

## 工作流程

```mermaid
flowchart TD
    A[研究主题] --> B[拆解研究问题]
    B --> C[本地知识库检索]
    B --> D[Tavily 网页搜索]
    C --> E[合并资料、去重与排序]
    D --> E
    E --> F[生成大纲并保存进度]
    F --> G{需要人工审批吗}
    G -->|需要| H[暂停并等待审批]
    H -->|修改| H
    H -->|批准| I[逐节撰写与引用校验]
    G -->|跳过| I
    I --> J[复核、修订与导出]
```

- **文档入库**　MinerU 提取文字、表格和图片。分块时保留来源和页码，BGE-M3 生成文本向量，Milvus Lite 存储和检索向量。
- **资料检索**　支持关键词、向量、混合检索和重排序。多个问题共用同一公开搜索词时，系统只发起一次搜索。
- **写作与复核**　通过 LangChain 调用 DeepSeek。系统检查引用编号和摘录能否对应原文，结论是否成立仍需人工判断。
- **任务管理**　SQLite 保存任务、修订和用量记录。LangGraph 保存审批进度，服务重启后可继续处理。完整报告可导出为 Markdown、HTML 或 JSON。

## 快速开始

以下命令使用 Windows PowerShell、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。仓库包含构建好的前端，首次启动无需安装 Node.js。

```powershell
git clone https://github.com/hhh123014/shiguang-research.git
cd shiguang-research
uv sync --locked
uv run --locked uvicorn server:app --host 127.0.0.1 --port 8000
```

打开 [研究台](http://127.0.0.1:8000/ui) 输入主题并选择预览。也可以在 [接口文档](http://127.0.0.1:8000/docs) 试用各个接口。

### 无密钥预览

保持服务运行，在另一个 PowerShell 窗口执行以下命令。

```powershell
$body = @{
    topic = "瑞幸咖啡和库迪咖啡的拿铁价格对比"
    confirm_cost = $false
    confirm_search = $false
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/research/report/full' -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

返回的 `preview` 为 `true`，`model_called` 和 `search_attempted` 均为 `false`。此时只查看执行计划，不调用外部服务，也无需下载本地模型。

### 启用真实研究

1. 将 [.env.example](.env.example) 复制为项目根目录的 `.env`。已有配置时直接编辑原文件。填入 `DEEPSEEK_API_KEY` 和 `TAVILY_API_KEY`。
2. 如需引用本地资料，先按下一节完成文档入库。可用 `document_id` 限定文档，用 `web_query` 指定适合公开搜索的关键词。
3. 在研究台确认执行，或向 `POST /research/report/full` 同时传入 `confirm_cost: true` 和 `confirm_search: true`。传入 `require_approval: true` 可在大纲生成后暂停。

**费用与数据边界**　真实执行会消耗模型和搜索额度。Tavily 接收搜索词，默认使用研究主题。DeepSeek 会收到研究主题以及用于写作的资料片段，其中可能包含本地文档内容。请先确认资料允许外发。应用面向本机单用户使用，请保持监听地址为 `127.0.0.1`。

### 准备本地知识库

文档解析使用独立的 Python 环境，避免 MinerU 与主服务的依赖版本冲突。在项目根目录运行以下命令，模型首次下载需要联网。

```powershell
uv sync --project tools/mineru --locked
uv run --locked python -m backend.models.prepare_bge
uv run --locked python -m backend.models.prepare_reranker
```

解析时优先使用 `tools/mineru/.venv`，未安装时继续使用已有的 `.venv-mineru`。

在接口文档中依次完成以下操作。上传文件须为带文字层的 PDF，大小不超过 10 MB，页数不超过 20 页。

| 请求 | 用途 |
| --- | --- |
| `POST /research/documents` | 上传并解析文档，取得文档编号 |
| `POST /research/documents/{doc_id}/embed` | 将文本块转换为向量 |
| `POST /research/documents/{doc_id}/index` | 将向量写入本地知识库 |
| `POST /research/retrieve` | 输入问题，检查命中的原文和出处 |

## 开发与测试

后端采用三层架构。[server.py](server.py) 创建应用并注册路由，页面代码在 [frontend/src/](frontend/src/)。

| 层次 | 职责 | 以恢复研究任务为例 |
| --- | --- | --- |
| [Controller · 控制层](backend/controller/) | 接收请求、检查参数、返回响应 | [task_controller.py](backend/controller/task_controller.py) 接收任务编号和费用确认 |
| [Service · 业务层](backend/service/) | 执行研究流程、处理业务规则 | [task_service.py](backend/service/task_service.py) 决定预览、复用结果或继续生成 |
| [Repository · 数据访问层](backend/repository/) | 读写任务、文档、向量和审批记录 | [task_store.py](backend/repository/task_store.py) 读取进度并保存执行结果 |

整篇报告从 [研报接口](backend/controller/report_controller.py) 进入 [研究流程](backend/service/workflows/integrated_report.py)，依次完成[资料检索](backend/service/retrieval/)、[写作和引用校验](backend/service/reports/)。网页导出由[排版代码](backend/service/reports/report_html.py)和[打印样式](backend/service/reports/report.css)共同生成。

[外部服务客户端](backend/clients/)与[本地模型配置](backend/models/)供各功能使用。[tests/](tests/) 包含业务测试和分层依赖检查，[scripts/](scripts/) 包含实验与发布检查。

### 管理 Python 依赖

[主服务](pyproject.toml)和 [MinerU](tools/mineru/pyproject.toml) 各自使用一份 `pyproject.toml` 声明依赖，`uv.lock` 记录实际安装的版本。在项目根目录运行命令，把 `包名` 换成需要的库。

| 目的 | 命令 |
| --- | --- |
| 首次安装或拉取更新后同步主环境 | `uv sync --locked` |
| 新增主服务依赖 | `uv add 包名` |
| 新增仅供开发或测试使用的依赖 | `uv add --dev 包名` |
| 移除主服务依赖 | `uv remove 包名` |
| 仅为文档解析环境新增依赖 | `uv add --project tools/mineru 包名` |

`uv add` 自动更新配置和锁文件，并安装依赖。`--locked` 会在配置与锁文件不一致时停止，避免启动或测试时意外改动版本。开发时可在启动命令末尾加 `--reload`，修改代码后服务会自动重启。

依赖变更后，执行对应的导出命令，连同配置和锁文件一起提交。两个 `requirements` 文件只供兼容旧安装流程使用，由 uv 生成。

```powershell
uv export --locked --no-dev --no-hashes --no-annotate -o requirements.txt
uv export --locked --no-dev --no-hashes --no-annotate --project tools/mineru -o requirements-mineru.txt
```

### 运行测试

运行离线测试及发布检查，无需真实密钥。

```powershell
uv run --locked python -B -X utf8 -m unittest discover -s tests
uv run --locked python -B -X utf8 scripts/check_release.py
```

修改前端源码后，在 `frontend/` 中执行 `npm ci` 和 `npm run build`。后端直接提供 `frontend/dist/` 中的页面和静态资源。

## 许可证

本项目使用 [MIT 许可证](LICENSE)。本地模型和第三方服务各自适用其许可与使用条款。
