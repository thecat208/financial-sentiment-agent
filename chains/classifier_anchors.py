"""
领域分类锚点句集合（chains/query_classifier.py 的 embedding 级判定基准）。

来源设计：
- 金融锚点：抽自 scripts/eval_retrieval_corpus.py 的 40 条标注查询（semantic/keyword/multi
  三类均有代表）+ scripts/eval_hallucination_corpus.py 的 in 类问题若干，保证锚点
  分布与真实库内查询同源；
- 闲聊锚点：手写，类别配比与 scripts/eval_classifier_corpus.py 的 CHITCHAT 子类
  一致（问候/身份/天气/写代码/闲聊/生活），但措辞刻意与评测集不完全相同，
  避免分类器"背题"。

锚点句集合在代码里版本化（可进 git）；anchors_hash() 变化时锚点向量文件
（data/classifier_anchors.json）自动重建。
"""

FINANCIAL_ANCHORS = [
    # semantic 类（口语化金融查询）
    "茅台现在赚钱能力怎么样？",
    "白酒会不会被加税",
    "宁德时代有什么新的电池黑科技",
    "锂价崩了对电池厂存货有什么风险",
    "比亚迪上个月卖了多少台车",
    "招行的财富管理赚钱效应",
    "银行怎么降低吸储成本",
    "平安寿险改革效果怎么样",
    "哪家券商的承销业务最猛",
    "特斯拉的辅助驾驶在国内能用了吗",
    # keyword 类（精确词金融查询）
    "600519.SH",
    "宁王",
    "回购注销",
    "医保谈判",
    "IPO",
    "可转债",
    "碳酸锂",
    "换电站",
    # multi 类（多文档归集金融查询）
    "三季报里哪些公司业绩不错",
    "中国企业在海外设厂的新消息",
    "哪些行业正在打价格战",
    "监管处罚和警示函一览",
    "上市公司给股东的真金白银回报",
    # 库内问答（eval_hallucination_corpus in 类风格）
    "贵州茅台前三季度净利润增速是多少？",
    "招商银行房地产对公贷款的不良率现在多少？",
    "恒瑞医药三季报业绩怎么样？",
    "隆基绿能最新的电池转换效率是多少？",
    "工商银行数字人民币业务进展如何？",
]

CHITCHAT_ANCHORS = [
    # 问候
    "你好呀",
    "请问在吗",
    "嗨，好久不见",
    "早上好啊朋友",
    # 身份询问
    "你是机器人吗",
    "你都有什么功能",
    "自我介绍一下吧",
    # 天气
    "外面天气怎么样",
    "周末天气好不好",
    "最近降温了吗",
    # 写代码
    "写一个贪吃蛇游戏的代码",
    "帮我调试这段js代码",
    "什么是递归函数",
    "python列表怎么去重",
    # 闲聊娱乐
    "说个冷笑话",
    "唱首歌听听",
    "陪我聊聊天",
    "有什么好看的电视剧",
    "昨晚篮球赛结果如何",
    "讲一个恐怖故事",
    # 生活话题
    "中午吃什么比较好",
    "如何增肌",
    "成都旅游攻略推荐",
    "帮我写封道歉信",
    "怎么挑选笔记本电脑",
]


def anchors_hash() -> str:
    """锚点集合指纹：任一锚点句变更都会改变hash，用于锚点向量缓存失效判断。"""
    import hashlib
    joined = "|".join(FINANCIAL_ANCHORS + CHITCHAT_ANCHORS)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    assert len(FINANCIAL_ANCHORS) >= 25, len(FINANCIAL_ANCHORS)
    assert len(CHITCHAT_ANCHORS) >= 25, len(CHITCHAT_ANCHORS)
    assert all(a.strip() for a in FINANCIAL_ANCHORS + CHITCHAT_ANCHORS)
    overlap = set(FINANCIAL_ANCHORS) & set(CHITCHAT_ANCHORS)
    assert not overlap, overlap
    print(f"锚点校验通过：金融 {len(FINANCIAL_ANCHORS)} / 闲聊 {len(CHITCHAT_ANCHORS)}，hash={anchors_hash()}")
