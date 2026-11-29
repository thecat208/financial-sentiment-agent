"""
查询改写Prompt。金融舆情检索场景：第一轮检索结果不足进入重试轮次时，
把口语化问题改写为更适合向量/关键词检索的查询（口语说法 → 金融术语）。
"""
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate


class RewriteResult(BaseModel):
    """查询改写结果"""
    rewritten_query: str = Field(description="改写后的检索查询，保留关键实体，补全口语化指代")
    keywords: list[str] = Field(description="改写中新增的关键检索词（金融术语），没有则为空列表")


REWRITE_TEMPLATE = """你是金融舆情检索系统的查询改写器。用户上一轮检索结果不足，请把口语化问题改写为更适合向量检索与关键词检索的查询。

要求：
- 保留公司名、股票代码等关键实体，不得添加原文没有的公司或事件；
- 把口语说法替换为金融术语并适度扩展同义词（如"赚钱能力"→"盈利能力 净利润"）；
- 问题已是规范表述时原样返回，不做无谓改写。

原始问题：{query}
上一轮检索策略：{retry_desc}
"""

rewrite_prompt = PromptTemplate(
    template=REWRITE_TEMPLATE,
    input_variables=["query", "retry_desc"],
)
