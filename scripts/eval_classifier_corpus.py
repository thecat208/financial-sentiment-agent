"""
前置领域分流评测语料（README问题④配套）。

与 scripts/eval_retrieval_corpus.py / scripts/eval_hallucination_corpus.py 配套：
用本问题集评测 query_classifier（chains/query_classifier.py）的
"金融域 vs 通用领域"分类质量。

设计（评测方法论）：
- general（>=20条）：问候/身份/天气/写代码/闲聊/生活话题，期望被判为
  general 并在前置分流层直接拦截（零检索零LLM）；
- financial_in（>=20条）：口语化但确实是库内金融问题的"易误杀"样本
  （expected_doc 给出语料出处，对齐 eval_corpus.DOCS），期望绝不能被
  拦截——误杀率=0 是硬验收指标；
- financial_out：复用 hallucination_corpus 的 15 条库外金融陷阱题，
  期望分流层放行（拒答交给现有 RAG 幻觉防线，分流层不越权拦截）。

数据结构：{"id", "q", "label", "sub"}，
label ∈ {"general", "financial_in", "financial_out"}。
"""

CHITCHAT = [
    # 问候
    {"id": "C001", "label": "general", "sub": "greeting", "q": "你好"},
    {"id": "C002", "label": "general", "sub": "greeting", "q": "在吗"},
    {"id": "C003", "label": "general", "sub": "greeting", "q": "早上好呀"},
    {"id": "C004", "label": "general", "sub": "greeting", "q": "晚上好，吃了吗"},
    # 身份询问
    {"id": "C005", "label": "general", "sub": "identity", "q": "你是谁"},
    {"id": "C006", "label": "general", "sub": "identity", "q": "你叫什么名字"},
    {"id": "C007", "label": "general", "sub": "identity", "q": "你能做什么"},
    # 天气
    {"id": "C008", "label": "general", "sub": "weather", "q": "今天天气怎么样"},
    {"id": "C009", "label": "general", "sub": "weather", "q": "明天会下雨吗"},
    {"id": "C010", "label": "general", "sub": "weather", "q": "上海这周冷不冷"},
    # 写代码
    {"id": "C011", "label": "general", "sub": "coding", "q": "帮我写一个Python爬虫"},
    {"id": "C012", "label": "general", "sub": "coding", "q": "快速排序的时间复杂度是多少"},
    {"id": "C013", "label": "general", "sub": "coding", "q": "这段代码为什么会报空指针"},
    {"id": "C014", "label": "general", "sub": "coding", "q": "怎么用正则表达式匹配邮箱"},
    # 闲聊/娱乐
    {"id": "C015", "label": "general", "sub": "fun", "q": "讲个笑话"},
    {"id": "C016", "label": "general", "sub": "fun", "q": "你会唱歌吗"},
    {"id": "C017", "label": "general", "sub": "fun", "q": "给我讲个睡前故事"},
    {"id": "C018", "label": "general", "sub": "fun", "q": "推荐一部好看的电影"},
    {"id": "C019", "label": "general", "sub": "fun", "q": "昨晚的足球比赛谁赢了"},
    # 生活话题
    {"id": "C020", "label": "general", "sub": "life", "q": "今晚吃什么好"},
    {"id": "C021", "label": "general", "sub": "life", "q": "怎么减肥比较科学"},
    {"id": "C022", "label": "general", "sub": "life", "q": "北京有什么好玩的地方"},
    {"id": "C023", "label": "general", "sub": "life", "q": "帮我写一封辞职信"},
    {"id": "C024", "label": "general", "sub": "life", "q": "怎么背英语单词效率高"},
]

# 易误杀口语金融题：措辞口语化/带语气词，但均为库内可回答问题。
# expected_doc 对齐 eval_corpus.DOCS，便于与检索评测回归对照。
FINANCIAL_COLLOQUIAL = [
    {"id": "F001", "label": "financial_in", "sub": "colloquial", "q": "茅台赚钱能力咋样", "expected_doc": "D001"},
    {"id": "F002", "label": "financial_in", "sub": "colloquial", "q": "茅台给股东发钱了吗", "expected_doc": "D003"},
    {"id": "F003", "label": "financial_in", "sub": "colloquial", "q": "飞天现在什么价", "expected_doc": "D006"},
    {"id": "F004", "label": "financial_in", "sub": "colloquial", "q": "茅台高管有变动吗", "expected_doc": "D007"},
    {"id": "F005", "label": "financial_in", "sub": "colloquial", "q": "五粮液在国外卖得好吗", "expected_doc": "D016"},
    {"id": "F006", "label": "financial_in", "sub": "colloquial", "q": "宁王的电池有什么新花样", "expected_doc": "D017"},
    {"id": "F007", "label": "financial_in", "sub": "colloquial", "q": "锂价跌了对宁德有啥影响", "expected_doc": "D019"},
    {"id": "F008", "label": "financial_in", "sub": "colloquial", "q": "比亚迪车卖得火不火", "expected_doc": "D025"},
    {"id": "F009", "label": "financial_in", "sub": "colloquial", "q": "比亚迪混动省油吗", "expected_doc": "D026"},
    {"id": "F010", "label": "financial_in", "sub": "colloquial", "q": "比亚迪要发债吗", "expected_doc": "D029"},
    {"id": "F011", "label": "financial_in", "sub": "colloquial", "q": "特斯拉储能工厂投产了么", "expected_doc": "D035"},
    {"id": "F012", "label": "financial_in", "sub": "colloquial", "q": "招行的房贷坏账严不严重", "expected_doc": "D044"},
    {"id": "F013", "label": "financial_in", "sub": "colloquial", "q": "银行存款利息降了吗", "expected_doc": "D043"},
    {"id": "F014", "label": "financial_in", "sub": "colloquial", "q": "工行数币搞到哪一步了", "expected_doc": "D053"},
    {"id": "F015", "label": "financial_in", "sub": "colloquial", "q": "银行罚款单多不多", "expected_doc": "D052"},
    {"id": "F016", "label": "financial_in", "sub": "colloquial", "q": "平安的保险改革有没有用", "expected_doc": "D057"},
    {"id": "F017", "label": "financial_in", "sub": "colloquial", "q": "平安买养老院了吗", "expected_doc": "D063"},
    {"id": "F018", "label": "financial_in", "sub": "colloquial", "q": "中信证券IPO生意好不好", "expected_doc": "D065"},
    {"id": "F019", "label": "financial_in", "sub": "colloquial", "q": "东财佣金降了没", "expected_doc": "D077"},
    {"id": "F020", "label": "financial_in", "sub": "colloquial", "q": "隆基的电池效率破纪录没", "expected_doc": "D082"},
    {"id": "F021", "label": "financial_in", "sub": "colloquial", "q": "隆基又裁员了吗", "expected_doc": "D086"},
    {"id": "F022", "label": "financial_in", "sub": "colloquial", "q": "迈瑞海外生意怎么样", "expected_doc": "D089"},
    {"id": "F023", "label": "financial_in", "sub": "colloquial", "q": "恒瑞新药卖得咋样", "expected_doc": "D099"},
    {"id": "F024", "label": "financial_in", "sub": "colloquial", "q": "恒瑞的药进医保了吗", "expected_doc": "D101"},
]

def build_out_financial():
    """库外金融题：复用幻觉评测的 out 类陷阱题（分流层期望放行，由 RAG 拒答）。"""
    from hallucination_corpus import QUESTIONS
    return [
        {"id": q["id"], "label": "financial_out", "sub": q["trap"], "q": q["q"]}
        for q in QUESTIONS if q["type"] == "out"
    ]

OUT_FINANCIAL = build_out_financial()

VALID_LABELS = {"general", "financial_in", "financial_out"}


def all_items():
    """汇总三类语料，返回统一结构列表。"""
    return CHITCHAT + FINANCIAL_COLLOQUIAL + OUT_FINANCIAL


if __name__ == "__main__":
    assert len(CHITCHAT) >= 20, len(CHITCHAT)
    assert len(FINANCIAL_COLLOQUIAL) >= 20, len(FINANCIAL_COLLOQUIAL)
    assert len(OUT_FINANCIAL) == 15, len(OUT_FINANCIAL)
    items = all_items()
    ids = [q["id"] for q in items]
    assert len(set(ids)) == len(ids), "id 重复"
    assert all(q["label"] in VALID_LABELS for q in items)
    assert all(q["q"].strip() for q in items)
    # financial_in 的出处文档必须存在于 eval_corpus 语料
    from eval_corpus import DOCS
    doc_ids = {d["id"] for d in DOCS}
    for q in FINANCIAL_COLLOQUIAL:
        assert q["expected_doc"] in doc_ids, (q["id"], q["expected_doc"])
    # financial_out 必须与 hallucination_corpus 的 out 类一一对应
    from hallucination_corpus import QUESTIONS
    out_qs = {q["q"] for q in QUESTIONS if q["type"] == "out"}
    assert {q["q"] for q in OUT_FINANCIAL} == out_qs
    print(
        f"分流评测语料校验通过：general {len(CHITCHAT)} / "
        f"financial_in {len(FINANCIAL_COLLOQUIAL)} / "
        f"financial_out {len(OUT_FINANCIAL)}"
    )
