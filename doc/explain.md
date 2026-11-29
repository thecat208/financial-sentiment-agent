# 快速上手说明（explain.md）

> 目标：最短时间内从"不了解"到"能跑、能改、能排错"。
> 所有结论标注来源（文件路径 + 行号/函数名）；无法确认的内容统一放在每轮末尾"待核实清单"。
> 生成日期：2026-11-19。

---

# 第一轮：全景地图

## 1. 一句话定位

一个基于 LangGraph 编排的端到端**金融舆情分析系统**：多源采集（RSS/公告/社媒）→ LLM 四维情感分析 → 两层预警（规则初筛+LLM复核）→ RAG 混合检索问答 → 日报/回测/行业热度，对外 FastAPI + Streamlit。
来源：README.md:14-20。

术语解释：
- **LangGraph**：LangChain 出品的有状态流程编排框架，用"节点+条件边"组成图（StateGraph）执行业务流程（本项目 graphs/*.py 均基于它，见 graphs/pipeline_graph.py:10）。
- **RAG**：Retrieval-Augmented Generation，先检索资料再让 LLM 生成回答（本项目为 向量+FTS5关键词 双路混合检索，见 graphs/qa_graph.py:11-12）。
- **FTS5**：SQLite 内置全文检索扩展（本项目用 jieba 预分词列建 FTS 外同步表，见 storage/db.py:26-31）。

## 2. 技术栈总览

| 类别 | 选型 | 来源 |
| --- | --- | --- |
| 语言 | Python 3.11+（镜像 python:3.11-slim） | README.md:5,134 |
| 编排 | LangChain、LangGraph | README.md:160；requirements.txt:1-7 |
| LLM 接入 | Anthropic / OpenAI 兼容接口，配置切换（.env.example:12-26 含本地 vLLM 接入示例） | README.md:161；config/settings.py:13-27 |
| 结构化存储 | SQLite（FTS5 + jieba 中文分词） | README.md:162；storage/db.py:26-31 |
| 向量存储 | ChromaDB + 本地 bge 中文嵌入 | README.md:163；requirements.txt:8-9 |
| 前端/接口 | Streamlit、FastAPI + Uvicorn | README.md:164；requirements.txt:10,24-25 |
| 可选组件 | Redis（缓存）、Neo4j（图谱）、akshare（行情）——未安装自动降级 | README.md:165；.env.example:83-85,125-135,156-158 |
| 文档处理 | pdfplumber、openpyxl、reportlab、pytesseract（OCR）、faster-whisper（ASR） | README.md:166；requirements.txt:16,23,26-29 |
| 部署 | Docker Compose（API + Streamlit 双服务） | README.md:167；docker-compose.yml:23-40 |

⚠️ **依赖版本全部未锁定**：requirements.txt:1-29 只写包名不带版本号，精确版本见"待核实清单"第 1 条。

## 3. 目录结构说明表

| 路径 | 作用 | 修改频率 |
| --- | --- | --- |
| app/streamlit_app.py | Streamlit 前端（8 个标签页） | 低频 |
| api/ | FastAPI 接口层：main.py 装配 9 个 router + 用量中间件；routers/ 下 query/ingest/companies/alerts/market/industry/usage/model_config/multimodal | 高频（加接口时） |
| graphs/ | LangGraph 编排：pipeline / qa / report / router 四条流程 + state_schemas.py 状态定义 | 高频（改流程时） |
| chains/ | LLM 调用链：analysis（情感分析，含轻量门控）/ qa（生成）/ report / intent / alert_review / query_classifier / query 改写相关 / structured_output（受控 JSON 输出）；prompts/ 存 Prompt 模板 | 高频 |
| ingestion/ | 采集层：rss_source / announcement_source / social_source / multimodal（OCR+ASR）/ scheduler / async_jobs | 低频 |
| alert/ | rules.py 规则初筛 + push.py 多渠道推送 | 低频 |
| analysis/backtest.py | 舆情-行情关联分析 + 预警信号回测 | 低频 |
| market_data/provider.py | 行情数据（akshare，取不到自动降级 mock） | 只读 |
| export/report_export.py | 日报导出 Excel/PDF | 只读 |
| knowledge_graph/ | seed_data.py（公司/行业种子库，唯一权威数据源）+ Neo4j/NetworkX 双后端 | 低频（加公司改 seed_data） |
| retrieval/ | vectorstore.py（Chroma）/ retriever.py（混合检索）/ kg_retrieve.py / query_rewrite.py / rebuild.py（索引重建） | 中频 |
| storage/ | db.py（连接管理+全部 DDL）/ repository.py（读写接口）/ usage_tracker.py / audit_log.py / fts_tokenizer.py | 中频 |
| core/ | 横切能力：cache / retry / rate_limiter / desensitize / compliance / taxonomy（受控词表）/ token_budget / faithfulness（幻觉三层校验）/ logger / task_queue / usage_context / llm_usage_callback | 中频 |
| memory/ | session_store.py + memory_manager.py：多轮对话记忆 | 只读 |
| config/settings.py | 全局配置中枢，所有环境变量统一入口 | 中频（加配置时） |
| scripts/ | 评测/基准/验收/压测脚本（30+ 个） | 低频 |
| data/ | SQLite 主库、Chroma 向量库、图谱 JSON、锚点向量等运行时产物 | 只读（自动生成） |
| doc/ | 目前为空目录 | — |
| Dockerfile / docker-compose.yml | 部署：API(8000) + Streamlit(8501)，数据卷落宿主机 | 低频 |

来源：目录列表来自实际 ls；各目录职责来自 README.md:74-96 与各文件 docstring。

## 4. 运行方式

### 4.1 安装 / 配置 / 启动 / 测试

| 步骤 | 命令 | 来源 |
| --- | --- | --- |
| 安装依赖 | `pip install -r requirements.txt` | README.md:103 |
| 配置 | `cp .env.example .env`，填 LLM Key | README.md:104 |
| 跑一轮采集+分析 | `python scripts/run_pipeline.py`（交互式输入文本，不依赖 RSS） | README.md:114；scripts/run_pipeline.py:1-5 |
| 启动 Streamlit | `streamlit run app/streamlit_app.py`（**必须在项目根目录**） | README.md:117；app/streamlit_app.py:2-3 |
| 启动 FastAPI | `uvicorn api.main:app --port 8000`，文档 http://localhost:8000/docs | README.md:120-121；api/main.py:10-14 |
| Docker 一键 | `docker compose up -d --build`，API:8000 / UI:8501 | README.md:127-131；docker-compose.yml:2-7 |
| 免 LLM 测试 | `python scripts/benchmark_full_system.py` / `test_db_concurrency.py` / `test_api.py` | README.md:139-143 |
| 需 LLM 评测 | `scripts/eval_phrasebank.py` / `eval_retrieval.py` / `eval_hallucination.py` | README.md:145-148 |
| 压测 | `locust -f scripts/locustfile.py --headless -u 10 -r 2 -t 1m` | README.md:151 |

注意：FastAPI 启动时 `@app.on_event("startup")` 会先 `init_db()` 建表/迁移（api/main.py:78-82），首次启动自动准备数据库。

### 4.2 环境变量清单（核心项，默认值以 config/settings.py 为准）

| 变量名 | 作用 | 默认值 | 来源 |
| --- | --- | --- | --- |
| LLM_PROVIDER | LLM 提供者 anthropic/openai | anthropic | settings.py:13 |
| ANTHROPIC_API_KEY / ANTHROPIC_MODEL | Anthropic 凭证/模型 | "" / claude-sonnet-4-6 | settings.py:15-16 |
| OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL | OpenAI 兼容端点（云端网关或本地 vLLM） | "" / deepseek-v4-flash / ""（官方端点） | settings.py:18-23；.env.example:12-26 |
| LLM_STRUCTURED_METHOD | 结构化输出方式 | auto（json_schema 失败自动降 json_mode） | settings.py:24-27 |
| EMBEDDING_PROVIDER / LOCAL_EMBEDDING_MODEL | 嵌入方案 | local / BAAI/bge-small-zh-v1.5 | settings.py:30-31 |
| SQLITE_DB_PATH | SQLite 路径 | ./data/sentiment.db | settings.py:36-38（db.py:18 同义） |
| RETRIEVE_TOP_K / MIN_DOCS / MAX_RETRY | 检索条数/不足触发放宽的重试 | 5 / 2 / 2 | settings.py:38-40 |
| MODEL_CONTEXT_LIMIT | 模型上下文窗口；0=按模型名自动判断 | 0（用本地 vLLM 时必须改为与 --max-model-len 一致，如 8192） | settings.py:80；.env.example:26 |
| REDIS_URL | Redis；不装自动降级进程内缓存 | redis://localhost:6379/0 | settings.py:70 |
| KG_PROVIDER | 图谱后端 auto/neo4j/networkx | auto | settings.py:107 |
| ENABLE_LIGHTWEIGHT_PREFILTER / LIGHTWEIGHT_CONFIDENCE_THRESHOLD | 轻量前置筛选总开关/置信度阈值 | true / 0.6 | settings.py:159,167 |
| QUERY_CLASSIFIER_ENABLED | 前置领域分流总开关（关闭=行为与分流前一致） | true | settings.py:171 |
| REWRITE_ON_RETRY / REWRITE_USE_LLM / REWRITE_SKIP_EXACT_TERM | 查询改写（retry 轮次触发） | true / true / true | settings.py:185-189 |
| API_HOST / API_PORT / API_KEY / API_CORS_ORIGINS | FastAPI 监听与鉴权（API_KEY 留空=不校验） | 0.0.0.0 / 8000 / "" / "*" | settings.py:149-155 |
| LLM_TIMEOUT / LLM_MAX_RETRIES / RETRY_BASE_DELAY | LLM 超时与指数退避 | 60 / 3 / 1.0 | settings.py:89-91 |
| RATE_LIMIT_GLOBAL_QPS / BURST / USER_* | 全局令牌桶与单用户限流 | 20 / 40 / 2s / 1次 | settings.py:97-103 |

其余（多模态 OCR/ASR、对话记忆、Token 预算、任务队列、日报时间、预警推送渠道凭证、回测参数等）见 .env.example 全量注释（1-245 行），每项均有用途说明；推送凭证在 alert/push.py 内直接 os.getenv 读取（settings.py:192-193 注释说明）。

## 5. 核心模块清单

| 模块 | 职责 | 对外接口 | 依赖谁 |
| --- | --- | --- | --- |
| graphs/pipeline_graph.py | 舆情处理主流程：清洗→分析→向量化→落库→预警初筛→LLM复核→推送 | `process()` / `process_async()`（pipeline_graph.py:245,290）；图构建 `build_pipeline_graph()`(:121) | processing.cleaner、chains.analysis_chain.analyze_text_gated、chains.alert_review_chain.review_alert、alert.rules.rule_triggered、alert.push.push_alert、storage.repository、retrieval.vectorstore.add_documents（导入见 :12-20） |
| graphs/qa_graph.py | RAG 问答流程：领域分流→混合检索（放宽重试）→生成→幻觉校验 | `ask()`（streamlit_app.py:22 导入；函数行号待核实） | retrieval.retriever.hybrid_retrieve、retrieval.kg_retrieve、retrieval.query_rewrite、chains.qa_chain.generate_answer、chains.query_classifier.classify_domain、core.faithfulness、memory.memory_manager、core.token_budget、core.rate_limiter、core.compliance（导入见 qa_graph.py:21-32） |
| graphs/router_graph.py | /query 总路由：意图识别 + 领域预判（domain_preflight）后分发 | `handle_query()`（streamlit_app.py:23 导入） | chains.intent_chain、qa_graph 等 |
| graphs/report_graph.py | 每日简报生成流程 | `generate_report()`（README.md:53 提及；行号待核实） | chains.report_chain |
| api/main.py | FastAPI 装配：9 个 router + CORS + 用量中间件 + /health + Web 控制台静态页 | `app`（uvicorn 入口 api.main:app）；router 挂载 :45-53；用量中间件 :56-75 | api.routers.*、storage.db.init_db、storage.usage_tracker.record_api_call |
| api/routers/*.py | REST 端点实现（query/ingest/companies/alerts/market/industry/usage/model_config/multimodal） | 各 router 的 APIRouter | graphs/*、storage/* |
| chains/* | 所有 LLM 调用：情感分析（含轻量门控）、问答生成、日报、意图识别、预警复核、领域分类、结构化输出 | analyze_text_gated / generate_answer / classify_domain / classify_intent / review_alert 等 | core.cache、core.retry、chains.structured_output、chains.prompts |
| retrieval/* | 向量库（Chroma）、FTS5+向量混合检索、KG 检索、查询改写、索引重建 | hybrid_retrieve / add_documents / rewrite_query / kg_retrieve_docs | storage.db（FTS）、core.cache、config.settings |
| storage/db.py | SQLite 连接（单连接+RLock+WAL）与全部建表 DDL/迁移 | `init_db()`、`get_conn()`（db.py docstring :1-12） | os/sqlite3，无内部依赖 |
| storage/repository.py | 舆情记录读写、统计查询（趋势/预警/行业热度等） | insert_record、update_alert_review、mark_pushed、get_all_companies、get_company_daily_trend、get_alert_stats 等（streamlit_app.py:25-35 导入清单） | storage.db |
| core/* | 缓存/重试/限流/脱敏/合规/受控词表/Token 预算/幻觉三层校验/日志/用量记账 | 各自函数（如 faithfulness.verify_answer、rate_limiter.allow） | config.settings |
| memory/* | 多轮对话短期窗口 + 长期摘要 | build_context / record_turn / get_status / clear_memory（qa_graph.py:28、streamlit_app.py:24） | storage、core.cache |
| ingestion/* | RSS/公告/社媒采集 + 多模态（OCR/ASR）归一化 + 定时调度 | 各 source 模块；multimodal/normalizer 转 text 后调 pipeline_graph.process | processing.cleaner、market_data |
| knowledge_graph/* | 公司/行业种子库 + Neo4j/NetworkX 图谱 | builder / graph_manager；seed_data.py 为唯一权威数据源（README.md:171） | config.settings |
| alert/* | 规则初筛 + 微信/钉钉/飞书/企微/Slack/邮件推送 | rule_triggered / push_alert | core.taxonomy |
| app/streamlit_app.py | 可视化前端 8 标签页 + 租户选择 | Streamlit 页面 | graphs、storage、analysis、export、memory（导入 :22-39） |

依赖方向（单向，无循环）：入口层 app/api → 编排层 graphs → 业务层 chains/alert/analysis/export → 基础层 storage/retrieval/market_data/knowledge_graph → 横切层 core/config/settings/storage.db。来源 README.md:46-60。

## 待核实清单（第一轮）

1. **依赖精确版本**：requirements.txt 全部未锁版本号；项目内 venv 是 Python 3.13 的残缺环境，不代表实际运行环境。此前约定你用 D:\miniconda\envs\ctm_kg 跑评测——实际解释器与版本清单待你确认（可用 `pip list` 输出回填）。
2. **.env 当前实际取值**：读取被拦截（含密钥）。按此前约定 LLM 应已切本地 vLLM（http://localhost:8000/v1，Qwen3-8B-AWQ）、embedding 指向 D:\test_model\bge-large-zh-v1.5（docker-compose.yml:20 有该路径挂载佐证），但 .env 内实际值待核实。
3. `graphs/qa_graph.py` 中 `ask()` 函数与 `generate_answer_node/verify_node` 的准确行号（本轮只读了前 80 行，第二轮补齐）。
4. `graphs/report_graph.py` 对外函数名/行号（README.md:53 提及 generate_report，未直接读该文件）。
5. `QA_VERIFY` 开关：qa_graph.py:17 提及"开关：QA_VERIFY（默认开）"，但 config/settings.py 全文未见该变量，推测在 core/faithfulness.py 用 os.getenv 定义——待核实。
6. API 端点总数（README.md:77 称"20+ 端点"）未逐一统计，第二轮补。
7. Dockerfile 内容未直接读取（python:3.11-slim、ffmpeg、tesseract 均转引自 README.md:134）。

## 建议优先看的 3 个文件

1. **graphs/qa_graph.py** — 最复杂的业务流程（分流/检索/重试/校验全在这），文件头 docstring（1-18 行）就是一张流程图，看懂它等于看懂半个系统。
2. **graphs/pipeline_graph.py** — 采集→分析→预警主链路，对外入口 `process()` 一目了然，且 docstring 写明了"analyze 必须在 embed 之前"这类关键约束（:6-7）。
3. **config/settings.py + .env.example** — 所有可调参数的唯一入口，改任何行为前先来这里确认有没有现成开关。
