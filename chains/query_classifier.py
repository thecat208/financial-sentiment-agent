"""
前置领域分流：判断用户问题属于金融域还是通用闲聊（qa_graph 的 classify_node 使用）。

两级实现（成本递增、置信度递增）：
1. rule：金融强词表/股票代码/公司实体正则 → financial；闲聊白名单正则 →
   general。金融强信号先判（宁误放不误杀）；
2. embedding：问题向量与锚点向量组的最大余弦相似度对比，双边差值达到
   GRAY_MARGIN 且绝对值过阈值才判定，否则 uncertain（灰区 fail-open 放行，
   是否升级 LLM 由调用方决定）。

返回结构：{"domain": "financial"|"general"|"uncertain", "confidence": float,
"backend": "rule"|"embedding"|"error"}。任何异常返回 uncertain，绝不因
分类器故障阻塞主流程。
"""
import json
import math
import os
import re
import threading

from config.settings import settings
from core.cache import cached, hash_part
from chains.classifier_anchors import FINANCIAL_ANCHORS, CHITCHAT_ANCHORS, anchors_hash

# ---------- 第一级：规则 ----------

# 闲聊白名单：强模式组合，避免单词误伤（如"代码"在股票语境下合法）。
_CHITCHAT_PATTERNS = [
    re.compile(r"(你好|您好|嗨|哈喽|在吗|在么|早上好|中午好|下午好|晚上好|晚安)"),
    re.compile(r"(你是谁|你叫什么|你是什么|你能(做|干)什么|你是机器人|自我介绍)"),
    re.compile(r"(天气|下雨|下雪|气温|降温|多少度)"),
    re.compile(r"(写.{0,8}(代码|脚本|程序|爬虫|接口)|调(试|优)代码|时间复杂度|正则表达式|空指针|报错|快速排序|二分查找)"),
    re.compile(r"(讲.{0,4}(笑话|故事)|说.{0,2}笑话|冷笑话|睡前故事|唱.{0,3}歌|陪我聊天|推荐.{0,6}(电影|电视剧|小说|游戏))"),
    re.compile(r"(吃什么|怎么减肥|如何增肌|旅游攻略|哪里好玩|辞职信|道歉信|背(单词|英语)|挑(选)?笔记本)"),
]

# 金融强词表：出现即判 financial（宁误放不误杀——词表偏保守，只收强领域词）。
_FIN_STRONG_WORDS = [
    "股票", "股价", "股吧", "市值", "市盈率", "市占率", "财报", "三季报", "半年报",
    "年报", "中报", "业绩", "净利润", "净利", "营收", "毛利", "增速", "同比", "环比",
    "分红", "派现", "回购", "可转债", "IPO", "批价", "产能", "换电", "医保谈判",
    "不良率", "存款利率", "贷款", "息差", "券商", "投行", "公募", "私募", "基金",
    "涨停", "跌停", "A股", "港股", "美股", "板块", "舆情", "预警", "罚单", "监管",
    "锂价", "碳酸锂", "套保", "模组", "组件", "电解槽", "创新药", "临床", "适应症",
    "衍生品", "期货", "期权", "汇率", "外汇",
]
_FIN_STRONG_RE = re.compile("|".join(map(re.escape, _FIN_STRONG_WORDS)))

# 公司名/股票代码正则复用 token_budget 的实体锚定规则（同一套启发式，口径一致）
from core.token_budget import _COMPANY_RE, _STOCK_RE

# 闲聊白名单命中的"残留长度"上限：去掉命中片段后剩余文本超过此长度时不判 general，
# 降级到 embedding 级（防止"天气衍生品"这类边缘组合被单词白名单误杀）
_CHITCHAT_RESIDUE_MAX = 6


def _rule_classify(query: str):
    """规则级判定。金融强信号先判（宁误放不误杀）；闲聊白名单命中且残留很短才判 general。

    返回 dict 或 None（交给 embedding 级）。
    """
    if _FIN_STRONG_RE.search(query) or _STOCK_RE.search(query) or _COMPANY_RE.search(query):
        return {"domain": "financial", "confidence": 0.95, "backend": "rule"}
    for pat in _CHITCHAT_PATTERNS:
        m = pat.search(query)
        if m:
            residue = (query[:m.start()] + query[m.end():]).strip(" ,.?!，。？！的了吗呢啊")
            if len(residue) <= _CHITCHAT_RESIDUE_MAX:
                return {"domain": "general", "confidence": 0.95, "backend": "rule"}
    return None


# ---------- 第二级：embedding 与锚点向量比对 ----------

_anchor_state = {"hash": None, "fin": [], "chat": []}
_anchor_lock = threading.Lock()


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _build_anchor_vectors(embeddings):
    """实时 embed 全部锚点并持久化到 settings.CLASSIFIER_ANCHOR_FILE。"""
    fin = [embeddings.embed_query(t) for t in FINANCIAL_ANCHORS]
    chat = [embeddings.embed_query(t) for t in CHITCHAT_ANCHORS]
    payload = {
        "model": settings.LOCAL_EMBEDDING_MODEL,
        "hash": anchors_hash(),
        "fin_vecs": [[round(v, 4) for v in vec] for vec in fin],
        "chat_vecs": [[round(v, 4) for v in vec] for vec in chat],
    }
    try:
        os.makedirs(os.path.dirname(settings.CLASSIFIER_ANCHOR_FILE) or ".", exist_ok=True)
        with open(settings.CLASSIFIER_ANCHOR_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception:
        pass  # 持久化失败只影响下次冷启动速度，不影响本次判定
    return fin, chat


def _load_anchor_vectors():
    """锚点向量懒加载：文件存在且 hash/模型名匹配则读取，否则重建并写回。"""
    h = anchors_hash()
    if _anchor_state["hash"] == h:
        return _anchor_state["fin"], _anchor_state["chat"]

    with _anchor_lock:
        if _anchor_state["hash"] == h:
            return _anchor_state["fin"], _anchor_state["chat"]

        fin, chat = [], []
        try:
            with open(settings.CLASSIFIER_ANCHOR_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("hash") == h and data.get("model") == settings.LOCAL_EMBEDDING_MODEL:
                fin, chat = data["fin_vecs"], data["chat_vecs"]
        except Exception:
            fin, chat = [], []

        if not fin or not chat:
            from retrieval.vectorstore import get_embeddings
            fin, chat = _build_anchor_vectors(get_embeddings())

        _anchor_state.update(hash=h, fin=fin, chat=chat)
        return fin, chat


def _embedding_classify(query: str):
    """embedding 级判定。灰区/异常返回 uncertain（fail-open）。"""
    try:
        from retrieval.vectorstore import get_embeddings
        qvec = get_embeddings().embed_query(query)
        fin, chat = _load_anchor_vectors()
        sim_fin = max(_cosine(qvec, v) for v in fin)
        sim_chat = max(_cosine(qvec, v) for v in chat)
    except Exception:
        return {"domain": "uncertain", "confidence": 0.0, "backend": "error"}

    margin = sim_chat - sim_fin
    if sim_chat >= settings.CLASSIFIER_CHAT_THRESHOLD and margin >= settings.CLASSIFIER_GRAY_MARGIN:
        return {"domain": "general", "confidence": round(margin, 4), "backend": "embedding"}
    if sim_fin >= settings.CLASSIFIER_FIN_THRESHOLD and -margin >= settings.CLASSIFIER_GRAY_MARGIN:
        return {"domain": "financial", "confidence": round(-margin, 4), "backend": "embedding"}
    return {"domain": "uncertain", "confidence": round(abs(margin), 4), "backend": "embedding"}


# ---------- 对外入口 ----------

@cached("cls:domain", settings.CACHE_TTL_LLM, key_parts_fn=lambda query: (hash_part(query),))
def classify_domain(query: str) -> dict:
    """两级领域分类（不含 LLM 升级，升级由调用方决定）。"""
    if not query or not query.strip():
        return {"domain": "uncertain", "confidence": 0.0, "backend": "none"}
    rule = _rule_classify(query)
    if rule:
        return rule
    return _embedding_classify(query)
