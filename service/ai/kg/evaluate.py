"""测试集评估（docs/kg-movie 步骤 4.3）：5 个问题 × 4 种 mode，检索后用大模型生成回答，人工对照标准答案打分。

    python -m service.ai.kg.evaluate > /tmp/kg_eval.md

生成回答这一步模拟的是 Coze 工作流 B 的做法：只根据检索到的材料回答。
"""
import asyncio
import json
import time

from dotenv import load_dotenv

load_dotenv()

from service.ai._dashscope_common import call_dashscope_text  # noqa: E402
from service.ai.kg._common import get_driver  # noqa: E402
from service.ai.kg.search import MODES  # noqa: E402

QUESTIONS = [
    "1994 年上映了哪些电影？",
    "诺兰导演的电影里，评分最高的是哪部？",
    "《盗梦空间》的导演还拍过哪些电影？",
    "汤姆·汉克斯参演的电影都有哪些共同特点？",
    "这批电影里，美国电影和中国电影各有什么风格特点？",
]

# 这段也是 4.4 Coze 工作流 B 里大模型节点要用的提示词
ANSWER_SYSTEM = """你是电影知识问答助手。只根据用户给的【检索材料】回答问题，不要用材料以外的知识，
不要补充材料里没有的电影。材料不足以回答时，直接说"根据现有资料无法回答"。回答简洁，150 字以内。

材料里每条都有 source，可信度不同：
- cypher：数据库精确查询结果，具体事实（片名、年份、评分、人名）以它为准
- local：图谱里的事实句子，同样可信
- global / communities：社区摘要的概括，适合回答风格、特点这类宏观问题；
  其中的具体年份、评分等细节如果和 cypher / local 冲突，或者 cypher / local 已经给出了完整答案，就不要采用"""


def _context(result: dict) -> str:
    """把检索结果压成给大模型看的材料：去掉向量分数之外的调试字段。"""
    drop = {"seeds", "rerank_query", "movies", "sources", "errors", "communities_read", "communities_hit"}
    return json.dumps({k: v for k, v in result.items() if k not in drop}, ensure_ascii=False)[:12000]


async def main():
    driver = get_driver()
    try:
        for q in QUESTIONS:
            print(f"\n## {q}\n")
            for mode, fn in MODES.items():
                t = time.time()
                result = await fn(driver, q)
                cost = time.time() - t
                answer = await asyncio.to_thread(
                    call_dashscope_text, f"【检索材料】\n{_context(result)}\n\n【问题】{q}", "qwen-plus", ANSWER_SYSTEM
                )
                print(f"**{mode}**（检索 {cost:.1f}s）：{answer.replace(chr(10), ' ')}\n")
    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(main())
