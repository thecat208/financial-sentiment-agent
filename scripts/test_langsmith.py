"""LangSmith 接入自检：跑一次真实LLM调用并确认trace已上报到平台。

文件名以test_开头会被PyCharm/pytest当作用例收集，故提供test_langsmith_trace()
包装；也可直接运行 python scripts/test_langsmith.py。
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings  # noqa: F401  导入即完成 setup_tracing()
from core.tracing import tracing_enabled


def main() -> int:
    if not tracing_enabled():
        print("[FAIL] LangSmith 未启用：检查 .env 的 LANGSMITH_TRACING=true 与 "
              "LANGSMITH_API_KEY，并确认已 pip install langsmith")
        return 1

    from chains.qa_chain import get_llm
    resp = get_llm().invoke("用一句话说明什么是市盈率")
    print(f"[OK] LLM 已返回: {str(resp.content)[:60]}...")

    # 平台入库有几秒延迟，轮询确认本次调用的根 run 已经能查到
    from langsmith import Client
    client = Client()
    project = os.getenv("LANGSMITH_PROJECT", "") or None
    for _ in range(6):
        runs = list(client.list_runs(project_name=project, limit=3, is_root=True))
        if runs:
            try:
                url = client.get_run_url(run=runs[0])   # langsmith>=0.10 仅关键字传参
            except TypeError:
                url = client.get_run_url(runs[0])       # 旧版位置传参
            print(f"[OK] 已上报到项目 {project or '(默认)'}，trace 地址: "
                  f"{url}")
            return 0
        time.sleep(2)
    print("[FAIL] 平台上查不到 run，检查 LANGSMITH_API_KEY 是否有效、网络能否访问 LangSmith")
    return 1


def test_langsmith_trace():
    """pytest入口：main返回0即通过，失败原因看运行输出里的[FAIL]行。"""
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
