"""
LangSmith 链路追踪接入（可选功能）。

LangChain/LangGraph 在每次运行时会自动读取 LANGSMITH_* 环境变量，命中即把
chain/graph/LLM 调用全链路上报到 LangSmith 平台，因此业务chain零改动。
本模块只负责：把 .env 里的配置归一化写入进程环境变量、langsmith 未安装或
Key 未配置时安全降级（仅告警、不追踪、不影响主流程）、幂等防重复初始化。
由 config/settings.py 在配置加载阶段调用 setup_tracing()，覆盖
API/Streamlit/评测脚本所有入口。
"""
import os

from core.logger import get_logger

log = get_logger("langsmith")

# 兼容旧变量名：LANGCHAIN_* 与 LANGSMITH_* 指同一配置，前者有值时视同后者
_LEGACY = {
    "LANGSMITH_TRACING": "LANGCHAIN_TRACING_V2",
    "LANGSMITH_API_KEY": "LANGCHAIN_API_KEY",
    "LANGSMITH_PROJECT": "LANGCHAIN_PROJECT",
    "LANGSMITH_ENDPOINT": "LANGCHAIN_ENDPOINT",
    # 多workspace账号下403时指定目标workspace（请求头x-tenant-id）
    "LANGSMITH_WORKSPACE_ID": "LANGCHAIN_WORKSPACE_ID",
}

_enabled = False


def tracing_enabled() -> bool:
    return _enabled


def setup_tracing() -> bool:
    """按 .env 配置启用 LangSmith 追踪，返回是否成功启用。幂等，可重复调用。"""
    global _enabled
    if _enabled:
        return True

    def _get(name: str) -> str:
        return os.getenv(name, "") or os.getenv(_LEGACY[name], "")

    if _get("LANGSMITH_TRACING").lower() not in ("1", "true", "yes"):
        return False

    api_key = _get("LANGSMITH_API_KEY")
    if not api_key:
        log.warning("LangSmith 已开启但未配置 LANGSMITH_API_KEY，本次运行不追踪")
        return False
    try:
        import langsmith  # noqa: F401
    except ImportError:
        log.warning("LangSmith 已开启但 langsmith 包未安装，本次运行不追踪")
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    project = _get("LANGSMITH_PROJECT")
    if project:
        os.environ["LANGSMITH_PROJECT"] = project
    endpoint = _get("LANGSMITH_ENDPOINT")
    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
    workspace = _get("LANGSMITH_WORKSPACE_ID")
    if workspace:
        os.environ["LANGSMITH_WORKSPACE_ID"] = workspace

    _enabled = True
    log.info(
        "LangSmith 追踪已启用: project=%s, endpoint=%s",
        project or "(默认)", endpoint or "https://api.smith.langchain.com",
    )
    return True
