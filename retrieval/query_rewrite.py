"""
查询改写（retry 轮次触发，retrieval 侧的检索查询优化）。

设计约束：
- 不做每问必改：qa_graph 只在 retry>=1（第一轮检索不足）时调用本模块；
- needs_rewrite() 规则前置：含股票代码/公司实体/超短的精确类查询跳过改写
  （FTS5 对精确词足够，LLM 改写反而引入噪声）；
- 改写失败/结果与原查询相同 → done=False，调用方退化用原查询重试，不阻塞流程。
"""
import re

from chains.prompts.rewrite_prompt import rewrite_prompt, RewriteResult
from chains.structured_output import invoke_structured
from core.cache import cached, hash_part
from core.logger import get_logger
from core.retry import with_retry, with_retry_async
from config.settings import settings

logger = get_logger("chain.rewrite")

# 客套/口语修饰：规则清洗级改写直接剥掉（不调LLM的降级路径）。
# 长词组在前，避免"请问"被"请"先匹配吃掉只剥一半
_POLITE_PREFIX_RE = re.compile(
    r"^(帮我看看|帮我查下|帮我查查|帮我|我想知道|我想了解|想知道|想了解|请问|请|麻烦|帮忙|告诉我|看看|查一下|查下)+"
)
_TONE_SUFFIX_RE = re.compile(r"[吗呢吧啊嘛呗？?]+$")
_MAX_REWRITE_LEN = 60  # 改写结果明显超长视为异常输出，放弃改写


def needs_rewrite(query: str) -> bool:
    """规则前置：精确类查询跳过改写。

    - 含股票代码或公司实体 → False（FTS5 侧重，实体词面已足够精确）；
    - 长度<=4 的超短查询 → False（改写没有信息增益）；
    - 其余（口语化语义查询）→ True。
    """
    if not query or not query.strip():
        return False
    if settings.REWRITE_SKIP_EXACT_TERM:
        from core.token_budget import _COMPANY_RE, _STOCK_RE
        if _STOCK_RE.search(query) or _COMPANY_RE.search(query):
            return False
    if len(query.strip()) <= 4:
        return False
    return True


def _rule_clean(query: str) -> str:
    """规则清洗级改写：剥掉客套前缀与语气词尾，其余保持原样。"""
    cleaned = _POLITE_PREFIX_RE.sub("", query.strip())
    cleaned = _TONE_SUFFIX_RE.sub("", cleaned).strip()
    return cleaned or query


def _normalize_result(query: str, raw: dict) -> dict:
    """校验LLM改写结果：为空/与原查询相同/明显超长 → done=False 退化原查询。"""
    rewritten = (raw.get("rewritten_query") or "").strip()
    if not rewritten or rewritten == query or len(rewritten) > _MAX_REWRITE_LEN:
        return {"rewritten": query, "done": False, "backend": "llm"}
    return {"rewritten": rewritten, "done": True, "backend": "llm"}


@with_retry()
@cached(
    "llm:rewrite", settings.CACHE_TTL_LLM,
    key_parts_fn=lambda query, retry_desc="": (hash_part(query), hash_part(retry_desc)),
)
def _rewrite_uncached(query: str, retry_desc: str = "") -> dict:
    """实际LLM改写。返回空结果视为失败（抛异常），避免缓存异常结果"""
    output = invoke_structured(RewriteResult, rewrite_prompt.format(query=query, retry_desc=retry_desc))
    raw = output.dict() if hasattr(output, "dict") else dict(output)
    rewritten = (raw.get("rewritten_query") or "").strip()
    if not rewritten:
        raise ValueError("查询改写返回空结果")
    return _normalize_result(query, raw)


def rewrite_query(query: str, retry_desc: str = "") -> dict:
    """
    返回 {"rewritten": str, "done": bool, "backend": "llm"|"rule"|"off"}。

    - 开关关闭 → {"rewritten": query, "done": False, "backend": "off"}；
    - needs_rewrite=False → 不改写（done=False）；
    - REWRITE_USE_LLM=False → 仅规则清洗（backend=rule）；
    - LLM 路径失败 → 退化规则清洗，保证调用方总能拿到可用查询。
    """
    if not settings.REWRITE_ON_RETRY:
        return {"rewritten": query, "done": False, "backend": "off"}
    if not needs_rewrite(query):
        return {"rewritten": query, "done": False, "backend": "off"}

    if settings.REWRITE_USE_LLM:
        try:
            return _rewrite_uncached(query, retry_desc)
        except Exception as e:
            logger.warning("查询改写LLM调用失败，退化规则清洗（%s: %s）", type(e).__name__, e)

    return {"rewritten": _rule_clean(query), "done": True, "backend": "rule"}


# ================= 异步版 =================
# 判定/缓存/重试/降级语义与同步版完全一致（缓存key相同，两条路径命中同一份缓存）。

@with_retry_async()
@cached(
    "llm:rewrite", settings.CACHE_TTL_LLM,
    key_parts_fn=lambda query, retry_desc="": (hash_part(query), hash_part(retry_desc)),
)
async def _rewrite_uncached_async(query: str, retry_desc: str = "") -> dict:
    """实际LLM改写（异步版）。返回空结果视为失败（抛异常），避免缓存异常结果"""
    from chains.structured_output import ainvoke_structured
    output = await ainvoke_structured(RewriteResult, rewrite_prompt.format(query=query, retry_desc=retry_desc))
    raw = output.dict() if hasattr(output, "dict") else dict(output)
    rewritten = (raw.get("rewritten_query") or "").strip()
    if not rewritten:
        raise ValueError("查询改写返回空结果")
    return _normalize_result(query, raw)


async def rewrite_query_async(query: str, retry_desc: str = "") -> dict:
    """rewrite_query 的异步版，降级语义一致。"""
    if not settings.REWRITE_ON_RETRY:
        return {"rewritten": query, "done": False, "backend": "off"}
    if not needs_rewrite(query):
        return {"rewritten": query, "done": False, "backend": "off"}

    if settings.REWRITE_USE_LLM:
        try:
            return await _rewrite_uncached_async(query, retry_desc)
        except Exception as e:
            logger.warning("查询改写LLM调用失败，退化规则清洗（%s: %s）", type(e).__name__, e)

    return {"rewritten": _rule_clean(query), "done": True, "backend": "rule"}
