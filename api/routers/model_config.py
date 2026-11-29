"""
模型配置接口：让管理员在 Web 控制台直接查看/修改 LLM 配置，无需改 .env 再重启。

生效原理：
- chains/qa_chain.get_llm() 每次调用都会比对"Key/接入地址/模型名"指纹，任一变化自动
  重建客户端（设计上就支持运行时换Key），所以这里改 settings 属性 + os.environ 后，
  下一次 LLM 调用自动用新配置，不用重启进程。
- 少数 chain 对"prompt|llm"做了模块级缓存（report_chain._report_llm_chain、
  qa_chain._combine_chains），这里一并清空缓存强制重建。
- 同时尽力把改动写回 .env（原子写），重启后配置不丢；.env 写入失败（如文件被占用）
  不影响本次运行时生效，接口会返回 persisted=false 提示。

安全说明：
- GET 返回的 API Key 永远打码（只留末4位）；PUT 时留空/打码占位符表示"不修改"。
- 本接口走和业务接口相同的 X-API-Key 校验 + 审计日志（action=model_config_update）。
"""
import os
import re
import time
from pathlib import Path

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from api.deps import get_tenant_id, require_api_key
from config.settings import settings
from storage.audit_log import record_audit

router = APIRouter(prefix="/api/v1/model-config", tags=["模型配置"],
                   dependencies=[Depends(require_api_key)])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

VALID_PROVIDERS = ("openai", "anthropic")
VALID_STRUCTURED_METHODS = ("auto", "json_schema", "json_mode", "function_calling")

# Key被前端打码后的占位符前缀——PUT时以此开头/为空的值一律视为"保持不变"
MASK_PREFIX = "••••"


def _mask(key: str) -> str:
    if not key:
        return ""
    return MASK_PREFIX + key[-4:] if len(key) > 4 else MASK_PREFIX


class ModelConfigUpdate(BaseModel):
    """全部字段可选，只更新显式传入的字段。API Key留空/打码=不修改。"""
    llm_provider: str | None = Field(None, description="openai / anthropic")
    openai_base_url: str | None = Field(None, description="OpenAI兼容接入地址，留空=官方端点")
    openai_model: str | None = None
    openai_api_key: str | None = Field(None, description="留空或打码占位符=保持现有Key")
    anthropic_model: str | None = None
    anthropic_api_key: str | None = Field(None, description="留空或打码占位符=保持现有Key")
    llm_timeout: int | None = Field(None, ge=5, le=600, description="单次LLM调用超时（秒）")
    llm_structured_method: str | None = Field(None, description="auto / json_schema / json_mode / function_calling")


def _current_config() -> dict:
    return {
        "llm_provider": settings.LLM_PROVIDER,
        "openai_base_url": settings.OPENAI_BASE_URL,
        "openai_model": settings.OPENAI_MODEL,
        "openai_api_key_masked": _mask(os.getenv("OPENAI_API_KEY", "")),
        "anthropic_model": settings.ANTHROPIC_MODEL,
        "anthropic_api_key_masked": _mask(os.getenv("ANTHROPIC_API_KEY", "")),
        "llm_timeout": settings.LLM_TIMEOUT,
        "llm_structured_method": settings.LLM_STRUCTURED_METHOD,
        "env_path": str(ENV_PATH),
    }


def _reset_llm_caches() -> None:
    """清空所有持有旧LLM客户端的缓存，下一次调用按新配置重建。"""
    from chains import qa_chain, report_chain
    qa_chain._llm = None
    qa_chain._llm_key = None
    qa_chain.reset_chains()
    report_chain._report_llm_chain = None


def _persist_env(updates: dict[str, str]) -> bool:
    """
    把改动写回 .env：已有的键原地替换（保留注释和行序），没有的键追加到文件末尾。
    原子写（临时文件+replace），任何异常都不抛出——写不进去只影响"重启后是否保留"，
    不该打断已经生效的运行时修改。
    """
    try:
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
        pending = dict(updates)
        out = []
        for line in lines:
            m = re.match(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
            if m and m.group(2) in pending:
                out.append(f"{m.group(2)}={pending.pop(m.group(2))}")
            else:
                out.append(line)
        if pending:
            out.append("")
            out.append("# ---- 以下由Web控制台的模型配置界面写入 ----")
            for k, v in pending.items():
                out.append(f"{k}={v}")
        tmp = Path(str(ENV_PATH) + ".tmp")
        tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
        os.replace(tmp, ENV_PATH)
        return True
    except Exception:
        return False


def _quote_env_value(v: str) -> str:
    # 值里有空格/#/引号时用双引号包住，dotenv解析才不会截断
    if v and re.search(r"[\s#\"']", v):
        return '"' + v.replace('\\', '\\\\').replace('"', '\\"') + '"'
    return v


@router.get("", summary="查看当前模型配置（API Key打码）")
def get_model_config(tenant_id: str = Depends(get_tenant_id)):
    return _current_config()


@router.put("", summary="修改模型配置（即时生效，并尽力写回.env持久化）")
def update_model_config(req: ModelConfigUpdate, tenant_id: str = Depends(get_tenant_id)):
    changed: list[str] = []
    env_updates: dict[str, str] = {}

    if req.llm_provider is not None:
        p = req.llm_provider.strip().lower()
        if p not in VALID_PROVIDERS:
            from fastapi import HTTPException
            raise HTTPException(status_code=400, detail=f"llm_provider 只支持 {'/'.join(VALID_PROVIDERS)}")
        if p != settings.LLM_PROVIDER:
            settings.LLM_PROVIDER = p
            changed.append(f"LLM_PROVIDER={p}")
            env_updates["LLM_PROVIDER"] = p

    if req.openai_base_url is not None:
        v = req.openai_base_url.strip()
        if v != settings.OPENAI_BASE_URL:
            settings.OPENAI_BASE_URL = v
            changed.append(f"OPENAI_BASE_URL={v or '(空)'}")
            env_updates["OPENAI_BASE_URL"] = v

    if req.openai_model is not None and req.openai_model.strip() and req.openai_model.strip() != settings.OPENAI_MODEL:
        v = req.openai_model.strip()
        settings.OPENAI_MODEL = v
        changed.append(f"OPENAI_MODEL={v}")
        env_updates["OPENAI_MODEL"] = v

    if req.anthropic_model is not None and req.anthropic_model.strip() and req.anthropic_model.strip() != settings.ANTHROPIC_MODEL:
        v = req.anthropic_model.strip()
        settings.ANTHROPIC_MODEL = v
        changed.append(f"ANTHROPIC_MODEL={v}")
        env_updates["ANTHROPIC_MODEL"] = v

    # API Key：只接受"看起来是新Key"的值；留空/打码占位符=不动
    for field, env_key, attr in (("openai_api_key", "OPENAI_API_KEY", None),
                                 ("anthropic_api_key", "ANTHROPIC_API_KEY", None)):
        v = getattr(req, field)
        if v is None:
            continue
        v = v.strip()
        if not v or v.startswith(MASK_PREFIX):
            continue
        if v == os.getenv(env_key, ""):
            continue
        os.environ[env_key] = v
        changed.append(f"{env_key}=***（已更新，末4位 {v[-4:]}）")
        env_updates[env_key] = _quote_env_value(v)

    if req.llm_timeout is not None and req.llm_timeout != settings.LLM_TIMEOUT:
        settings.LLM_TIMEOUT = req.llm_timeout
        changed.append(f"LLM_TIMEOUT={req.llm_timeout}")
        env_updates["LLM_TIMEOUT"] = str(req.llm_timeout)

    if req.llm_structured_method is not None:
        m = req.llm_structured_method.strip().lower()
        if m not in VALID_STRUCTURED_METHODS:
            from fastapi import HTTPException
            raise HTTPException(status_code=400,
                                detail=f"llm_structured_method 只支持 {'/'.join(VALID_STRUCTURED_METHODS)}")
        if m != settings.LLM_STRUCTURED_METHOD:
            settings.LLM_STRUCTURED_METHOD = m
            changed.append(f"LLM_STRUCTURED_METHOD={m}")
            env_updates["LLM_STRUCTURED_METHOD"] = m

    persisted = None
    if env_updates:
        persisted = _persist_env(env_updates)
        _reset_llm_caches()
        try:
            record_audit(
                tenant_id=tenant_id, action="model_config_update",
                target_type="model_config",
                detail="修改：" + "；".join(changed) + ("" if persisted else "（.env写入失败，仅本次运行生效）"),
            )
        except Exception:
            pass  # 审计失败不影响配置生效

    return {
        "changed": changed,
        "persisted": persisted,          # None=没有需要写盘的改动；True/False=写盘结果
        "applied_immediately": True,
        "config": _current_config(),
    }


@router.post("/test", summary="测试当前模型配置能否正常调用（发一条最小测试消息）")
async def test_model_config(tenant_id: str = Depends(get_tenant_id)):
    from chains.qa_chain import get_llm
    start = time.monotonic()
    try:
        resp = await get_llm().ainvoke("请只回复两个字：正常")
        latency = int((time.monotonic() - start) * 1000)
        text = (resp.content if hasattr(resp, "content") else str(resp) or "").strip()
        return {
            "ok": True,
            "latency_ms": latency,
            "provider": settings.LLM_PROVIDER,
            "model": settings.OPENAI_MODEL if settings.LLM_PROVIDER == "openai" else settings.ANTHROPIC_MODEL,
            "base_url": settings.OPENAI_BASE_URL or "(官方端点)",
            "reply": text[:80],
        }
    except Exception as e:
        latency = int((time.monotonic() - start) * 1000)
        return {
            "ok": False,
            "latency_ms": latency,
            "provider": settings.LLM_PROVIDER,
            "model": settings.OPENAI_MODEL if settings.LLM_PROVIDER == "openai" else settings.ANTHROPIC_MODEL,
            "base_url": settings.OPENAI_BASE_URL or "(官方端点)",
            "error": f"{type(e).__name__}: {e}"[:500],
        }


# ============================================================================
# 系统配置（按 .env.example 全量整理）。schema驱动的通用读取/修改接口。
# 本组接口是"配置生成器"模式：GET 读取 .env.example 模板作为底稿（不读取现有.env，
# 不会暴露真实密钥）；PUT 不改动运行中的服务和现有 .env，而是把填写结果另存为
# .env.new——确认无误后手动重命名为 .env 并重启服务即可生效。
# runtime=True/False 标记的是"该键写入 .env 后是否需要重启才生效"（供界面提示）。
# ============================================================================
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
ENV_NEW_PATH = PROJECT_ROOT / ".env.new"
F = lambda **kw: kw  # 字段快捷构造

CONFIG_SCHEMA = [
    {"group": "LLM 模型", "test": True, "fields": [
        F(key="LLM_PROVIDER", label="供应商", type="select", options=["openai", "anthropic"], runtime=True),
        F(key="OPENAI_BASE_URL", label="OpenAI兼容接入地址（空=官方端点）", type="str", wide=True, runtime=True),
        F(key="OPENAI_MODEL", label="OpenAI兼容模型名", type="str", runtime=True),
        F(key="OPENAI_API_KEY", label="OpenAI兼容 API Key", type="password", runtime=True),
        F(key="ANTHROPIC_BASE_URL", label="Anthropic接入地址（预留）", type="str", wide=True, runtime=False),
        F(key="ANTHROPIC_MODEL", label="Anthropic模型名", type="str", runtime=True),
        F(key="ANTHROPIC_API_KEY", label="Anthropic API Key", type="password", runtime=True),
        F(key="LLM_STRUCTURED_METHOD", label="结构化输出方式", type="select",
          options=["auto", "json_schema", "json_mode", "function_calling"], runtime=True),
        F(key="LLM_TIMEOUT", label="单次调用超时（秒）", type="int", min=5, max=600, runtime=True),
        F(key="LLM_MAX_RETRIES", label="失败重试次数", type="int", min=0, max=10, runtime=True),
        F(key="RETRY_BASE_DELAY", label="重试退避基础间隔（秒）", type="float", min=0, max=60, runtime=True),
    ]},
    {"group": "Token 与成本控制", "fields": [
        F(key="MODEL_CONTEXT_LIMIT", label="模型上下文窗口（0=按模型名自动）", type="int", min=0, max=2000000, runtime=True),
        F(key="TOKEN_BUDGET_RATIO", label="输入预算占上下文比例", type="float", min=0.1, max=1, runtime=True),
        F(key="TOKEN_SYSTEM_RESERVED", label="系统提示词token预留", type="int", min=0, max=100000, runtime=True),
        F(key="TOKEN_CONV_SHARE", label="对话历史占预算比例（其余给RAG文档）", type="float", min=0, max=1, runtime=True),
    ]},
    {"group": "Embedding 与向量库", "fields": [
        F(key="EMBEDDING_PROVIDER", label="Embedding方案", type="select", options=["local", "openai"], runtime=False),
        F(key="LOCAL_EMBEDDING_MODEL", label="本地Embedding模型名/路径", type="str", wide=True, runtime=False),
        F(key="CHROMA_PERSIST_DIR", label="向量库持久化目录", type="str", wide=True, runtime=False),
        F(key="CHROMA_COLLECTION_NAME", label="向量集合名", type="str", runtime=False),
        F(key="CHROMA_ACTIVE_POINTER", label="活跃集合指针文件", type="str", wide=True, runtime=False),
        F(key="VECTOR_REBUILD_HOUR", label="每日重建时间（小时）", type="int", min=0, max=23, runtime=False),
    ]},
    {"group": "检索参数", "fields": [
        F(key="RETRIEVE_TOP_K", label="检索条数 Top-K", type="int", min=1, max=50, runtime=True),
        F(key="RETRIEVE_MIN_DOCS", label="最少文档数（不足则放宽重试）", type="int", min=1, max=20, runtime=True),
        F(key="RETRIEVE_MAX_RETRY", label="放宽重试次数上限", type="int", min=0, max=10, runtime=True),
    ]},
    {"group": "存储 / 租户 / 日报", "fields": [
        F(key="SQLITE_DB_PATH", label="SQLite数据库路径", type="str", wide=True, runtime=False),
        F(key="DEFAULT_TENANT_ID", label="默认租户ID", type="str", runtime=True),
        F(key="REPORTS_DIR", label="日报输出目录", type="str", wide=True, runtime=False),
        F(key="REPORT_HOUR", label="日报自动生成时间（时）", type="int", min=0, max=23, runtime=False),
        F(key="REPORT_MINUTE", label="日报自动生成时间（分）", type="int", min=0, max=59, runtime=False),
        F(key="EXPORT_DIR", label="导出文件目录", type="str", wide=True, runtime=False),
    ]},
    {"group": "多模态（OCR / ASR）", "fields": [
        F(key="OCR_LANG", label="OCR语言包", type="str", runtime=False),
        F(key="VIDEO_FRAME_INTERVAL", label="视频关键帧间隔（秒）", type="int", min=1, max=600, runtime=False),
        F(key="ASR_PROVIDER", label="ASR方案", type="select", options=["local", "cloud"], runtime=True),
        F(key="ASR_LANGUAGE", label="ASR转写语言（zh/auto）", type="str", runtime=True),
        F(key="ASR_WHISPER_MODEL_SIZE", label="Whisper模型规模", type="select",
          options=["tiny", "base", "small", "medium", "large-v3"], runtime=False),
        F(key="ASR_WHISPER_DEVICE", label="Whisper运行设备", type="select", options=["auto", "cpu", "cuda"], runtime=False),
    ]},
    {"group": "对话记忆", "fields": [
        F(key="MEMORY_CONTEXT_RECENT_TURNS", label="短期窗口轮数", type="int", min=0, max=50, runtime=True),
        F(key="MEMORY_SUMMARY_TRIGGER_TURNS", label="长期摘要触发轮数", type="int", min=2, max=200, runtime=True),
        F(key="MEMORY_TRIM_KEEP_TURNS", label="压缩后保留轮数", type="int", min=0, max=50, runtime=True),
    ]},
    {"group": "缓存与 Redis", "fields": [
        F(key="REDIS_URL", label="Redis地址（不装自动降级进程内）", type="str", wide=True, runtime=False),
        F(key="CACHE_TTL_RETRIEVE", label="检索缓存时长（秒）", type="int", min=0, max=86400, runtime=True),
        F(key="CACHE_TTL_LLM", label="LLM结果缓存时长（秒）", type="int", min=0, max=86400, runtime=True),
        F(key="SESSION_TTL_HOT", label="热会话TTL（秒）", type="int", min=60, max=86400, runtime=True),
    ]},
    {"group": "限流与任务队列", "fields": [
        F(key="RATE_LIMIT_GLOBAL_QPS", label="全局QPS上限", type="float", min=0.1, max=1000, runtime=False),
        F(key="RATE_LIMIT_GLOBAL_BURST", label="令牌桶突发容量", type="int", min=1, max=10000, runtime=False),
        F(key="RATE_LIMIT_USER_WINDOW_SEC", label="单用户限流窗口（秒）", type="int", min=1, max=3600, runtime=True),
        F(key="RATE_LIMIT_USER_MAX", label="窗口内最大请求数", type="int", min=1, max=1000, runtime=True),
        F(key="TASK_QUEUE_CONCURRENCY", label="后台worker并发数", type="int", min=1, max=32, runtime=False),
        F(key="TASK_QUEUE_NAME", label="Redis队列key", type="str", runtime=False),
    ]},
    {"group": "知识图谱", "fields": [
        F(key="KG_PROVIDER", label="图谱后端", type="select", options=["auto", "neo4j", "networkx"], runtime=False),
        F(key="NEO4J_URI", label="Neo4j地址", type="str", wide=True, runtime=False),
        F(key="NEO4J_USER", label="Neo4j用户名", type="str", runtime=False),
        F(key="NEO4J_PASSWORD", label="Neo4j密码", type="password", runtime=False),
        F(key="KG_FILE_PATH", label="NetworkX持久化文件", type="str", wide=True, runtime=False),
        F(key="KG_LOAD_SEED", label="加载内置种子金融知识库", type="bool", runtime=False),
    ]},
    {"group": "安全 / 合规 / API服务", "fields": [
        F(key="API_KEY", label="接口访问凭证（X-API-Key）", type="password", runtime=True),
        F(key="API_HOST", label="API监听地址", type="str", runtime=False),
        F(key="API_PORT", label="API端口", type="int", min=1, max=65535, runtime=False),
        F(key="API_CORS_ORIGINS", label="CORS允许来源（逗号分隔）", type="str", wide=True, runtime=False),
        F(key="SENSITIVE_WORDS_FILE", label="敏感词清单文件", type="str", wide=True, runtime=True),
        F(key="ENABLE_SENSITIVE_FILTER", label="启用敏感词过滤", type="bool", runtime=True),
        F(key="ENABLE_DISCLAIMER", label="强制拼接免责声明", type="bool", runtime=True),
    ]},
    {"group": "行情联动与回测", "fields": [
        F(key="MARKET_DATA_PROVIDER", label="行情数据源", type="select", options=["akshare", "mock"], runtime=True),
        F(key="MARKET_DATA_CACHE_TTL", label="行情缓存时长（秒）", type="int", min=0, max=86400, runtime=True),
        F(key="BACKTEST_DEFAULT_HOLDING_DAYS", label="回测默认持有交易日", type="int", min=1, max=60, runtime=True),
        F(key="BACKTEST_MIN_SAMPLES", label="回测最少样本数", type="int", min=1, max=1000, runtime=True),
        F(key="ANNOUNCEMENT_LOOKBACK_DAYS", label="公告采集回溯天数", type="int", min=1, max=90, runtime=True),
        F(key="ANNOUNCEMENT_FETCH_FULLTEXT", label="公告PDF抽取全文", type="bool", runtime=True),
        F(key="ANNOUNCEMENT_FULLTEXT_MAX_CHARS", label="公告全文截断字数", type="int", min=100, max=50000, runtime=True),
    ]},
    {"group": "轻量模型前置筛选", "fields": [
        F(key="ENABLE_LIGHTWEIGHT_PREFILTER", label="启用前置筛选", type="bool", runtime=False),
        F(key="LIGHTWEIGHT_SENTIMENT_BACKEND", label="轻量后端", type="select",
          options=["auto", "transformer", "lexicon"], runtime=False),
        F(key="LIGHTWEIGHT_HF_MODEL", label="HuggingFace模型", type="str", wide=True, runtime=False),
        F(key="LIGHTWEIGHT_CONFIDENCE_THRESHOLD", label="置信度阈值", type="float", min=0, max=1, runtime=False),
        F(key="HF_ENDPOINT", label="HuggingFace镜像（国内加速）", type="str", wide=True, runtime=False),
    ]},
    {"group": "预警推送渠道", "fields": [
        F(key="ALERT_PUSH_CHANNELS", label="启用渠道（逗号分隔：wechat/dingtalk/feishu/wecom/slack/email）", type="str", wide=True, runtime=True),
        F(key="SERVERCHAN_KEY", label="Server酱 Key", type="password", runtime=True),
        F(key="DINGTALK_WEBHOOK", label="钉钉 Webhook", type="str", wide=True, runtime=True),
        F(key="DINGTALK_SECRET", label="钉钉加签 Secret", type="password", runtime=True),
        F(key="FEISHU_WEBHOOK", label="飞书 Webhook", type="str", wide=True, runtime=True),
        F(key="FEISHU_SECRET", label="飞书加签 Secret", type="password", runtime=True),
        F(key="WECOM_WEBHOOK", label="企业微信 Webhook", type="str", wide=True, runtime=True),
        F(key="SLACK_WEBHOOK", label="Slack Webhook", type="str", wide=True, runtime=True),
        F(key="EMAIL_SMTP_HOST", label="SMTP主机", type="str", runtime=True),
        F(key="EMAIL_SMTP_PORT", label="SMTP端口", type="int", min=1, max=65535, runtime=True),
        F(key="EMAIL_SMTP_USER", label="SMTP用户名", type="str", runtime=True),
        F(key="EMAIL_SMTP_PASSWORD", label="SMTP密码", type="password", runtime=True),
        F(key="EMAIL_FROM", label="发件邮箱", type="str", runtime=True),
        F(key="EMAIL_TO", label="收件邮箱（多个逗号分隔）", type="str", wide=True, runtime=True),
        F(key="EMAIL_USE_SSL", label="SMTP使用SSL", type="bool", runtime=True),
    ]},
]

# 改这些键后要重建LLM客户端缓存
LLM_CACHE_KEYS = {"LLM_PROVIDER", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL",
                  "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "LLM_TIMEOUT"}

_ALL_FIELDS = {f["key"]: f for g in CONFIG_SCHEMA for f in g["fields"]}


def _convert(field, raw: str):
    """按schema类型转换输入值，返回(值, 写入.env的字符串)。失败抛ValueError。"""
    t = field["type"]
    if t == "bool":
        if isinstance(raw, bool):
            return raw, "true" if raw else "false"
        v = str(raw).strip().lower()
        if v in ("true", "1", "yes", "on"): return True, "true"
        if v in ("false", "0", "no", "off", ""): return False, "false"
        raise ValueError(f"{field['key']} 需为 true/false")
    if t == "int":
        v = int(str(raw).strip())
        if "min" in field and v < field["min"]: raise ValueError(f"{field['key']} 不能小于 {field['min']}")
        if "max" in field and v > field["max"]: raise ValueError(f"{field['key']} 不能大于 {field['max']}")
        return v, str(v)
    if t == "float":
        v = float(str(raw).strip())
        if "min" in field and v < field["min"]: raise ValueError(f"{field['key']} 不能小于 {field['min']}")
        if "max" in field and v > field["max"]: raise ValueError(f"{field['key']} 不能大于 {field['max']}")
        return v, repr(v)
    # str / password / select
    v = str(raw).strip()
    if field["type"] == "select" and v and v not in field["options"]:
        raise ValueError(f"{field['key']} 只支持 {'/'.join(field['options'])}")
    return v, v


def _read_template() -> dict:
    """解析 .env.example 为 KEY->value 字典（模板里没有真实密钥，无需打码）。"""
    values = {}
    if ENV_EXAMPLE_PATH.exists():
        for line in ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
            if m:
                v = m.group(2).strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                values[m.group(1)] = v
    return values


@router.get("/system", summary="以.env.example模板为底稿读取系统配置（不读取现有.env，无真实密钥）")
def get_system_config(tenant_id: str = Depends(get_tenant_id)):
    template = _read_template()
    values = {key: template.get(key, "") for key in _ALL_FIELDS}
    return {"groups": CONFIG_SCHEMA, "values": values, "mode": "template",
            "template_path": str(ENV_EXAMPLE_PATH)}


class SystemConfigUpdate(BaseModel):
    updates: dict[str, str] = Field(..., description="KEY -> 新值（留空/打码=不修改）")


@router.put("/system", summary="把填写结果另存为 .env.new（不改动运行中的服务和现有.env）")
def update_system_config(req: SystemConfigUpdate, tenant_id: str = Depends(get_tenant_id)):
    template = _read_template()
    updates: dict[str, str] = {}

    for key, raw in req.updates.items():
        f = _ALL_FIELDS.get(key)
        if f is None:
            from fastapi import HTTPException
            raise HTTPException(status_code=400, detail=f"不支持的配置项：{key}")
        # 密码：留空/打码/与模板占位符一致 = 不修改
        if f["type"] == "password" and (not raw or str(raw).startswith(MASK_PREFIX)
                                        or str(raw) == template.get(key, "")):
            continue
        try:
            value, env_str = _convert(f, raw)
        except ValueError as e:
            from fastapi import HTTPException
            raise HTTPException(status_code=400, detail=str(e))
        if env_str == template.get(key, ""):
            continue  # 与模板一致，不写入
        updates[key] = env_str

    if not updates:
        return {"saved": False, "saved_path": None, "count": 0,
                "message": "填写内容与模板无差异，未生成文件"}

    # 以模板为底稿生成新env：保留模板的全部注释与行序，命中的键原地替换（注释行会被启用），其余追加
    lines = (ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()
             if ENV_EXAMPLE_PATH.exists() else [])
    pending = dict(updates)
    out = []
    for line in lines:
        m = re.match(r"^(\s*)(#\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if m and m.group(3) in pending:
            out.append(f"{m.group(3)}={pending.pop(m.group(3))}")
        else:
            out.append(line)
    if pending:
        out += ["", "# ==== Web控制台新增配置 ===="] + [f"{k}={v}" for k, v in pending.items()]

    try:
        ENV_NEW_PATH.write_text("\n".join(out) + "\n", encoding="utf-8")
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"写入 {ENV_NEW_PATH.name} 失败：{e}")

    try:
        record_audit(
            tenant_id=tenant_id, action="system_config_export", target_type="system_config",
            detail=f"基于.env.example模板生成 {ENV_NEW_PATH.name}（{len(updates)} 项与模板不同）",
        )
    except Exception:
        pass

    return {"saved": True, "saved_path": str(ENV_NEW_PATH), "count": len(updates),
            "changed_keys": list(updates)}
