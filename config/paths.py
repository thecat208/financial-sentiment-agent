"""
路径锚点：项目内所有数据/产物路径的统一解析入口。

问题背景：.env 与代码默认值里的 "./data/..." 这类相对路径由调用方的工作目录
决定（uvicorn 从 api/ 启动会得到 api/data/，Streamlit 从 app/ 启动会得到
app/data/），导致同名库散落多份。
约定：所有数据路径的相对值一律锚定到项目根（config/ 所在目录的上一级），
与启动目录无关；绝对路径（含 Docker 容器内的 /app/...，代码根即 /app）原样使用。
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(env_key: str, default: str) -> str:
    """读取环境变量 env_key（缺省用 default），相对值锚定到项目根后返回字符串路径。"""
    raw = os.getenv(env_key, default)
    p = Path(raw)
    return str(p if p.is_absolute() else PROJECT_ROOT / p)
