"""
智能入口 / RAG 问答接口。直接复用 graphs/router_graph 和 graphs/qa_graph 的异步入口，
和 Streamlit「🧭 智能入口」「RAG 问答」标签页调用的是同一份代码，行为完全一致。

两个路由为 async def（handle_query_async / ask_async）：LLM 等待期间事件循环
可以处理其他并发请求，不再像同步版那样一个请求占死一个线程池线程干等。
语义与同步版完全一致。
"""
from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_tenant_id, require_api_key, rate_limit
from api.schemas import QueryRequest, QueryResponse, AskRequest
from graphs.router_graph import handle_query_async
from graphs.qa_graph import ask_async

router = APIRouter(prefix="/api/v1", tags=["问答"], dependencies=[Depends(require_api_key)])


def _rethrow(e: Exception, action: str):
    """把处理链路的真实异常透传给调用方。原先异常裸抛变成没有detail的
    "500 Internal Server Error"，调用方（Web控制台/IM机器人）完全无法定位是
    超时、鉴权还是结构化输出不被网关支持。"""
    raise HTTPException(
        status_code=502,
        detail=f"{action}失败：{type(e).__name__}: {e}",
    )


@router.post("/query", response_model=QueryResponse, summary="智能入口：一句话自动路由到问答/日报/预警统计")
async def query(req: QueryRequest, tenant_id: str = Depends(get_tenant_id)):
    """
    对应 Streamlit「🧭 智能入口」标签页。不需要自己判断该走哪个功能，
    系统会先做意图识别，再自动路由到问答/日报/预警统计里最合适的一个。

    限流说明：handle_query_async 入口内部自带 全局令牌桶+单租户限流（allow），
    这里不再重复调用 rate_limit，避免同一请求消耗两个限流配额——
    之前双重计费导致「每2秒1次」的窗口被一条消息独占，第二条消息必被429。
    """
    try:
        result = await handle_query_async(req.query, tenant_id=tenant_id, session_id=req.session_id)
    except Exception as e:
        _rethrow(e, "智能问答")
    return QueryResponse(**result)


@router.post("/qa", response_model=QueryResponse, summary="RAG问答：直接走检索问答流程，不做意图路由")
async def qa(req: AskRequest, tenant_id: str = Depends(get_tenant_id)):
    """对应 Streamlit「RAG 问答」标签页。适合明确知道自己要问答、想跳过意图识别这一步的调用方。"""
    rate_limit(tenant_id)
    try:
        result = await ask_async(
            req.query, company=req.company, tenant_id=tenant_id,
            session_id=req.session_id, rate_limit=False,  # 已经在上面统一限流过，避免重复计次
        )
    except Exception as e:
        _rethrow(e, "RAG问答")
    return QueryResponse(intent="qa", text=result.get("answer"), payload=result)
