# Coze 工作流 kg_search 的「代码」节点（Python）：把三路检索结果拼成 /ai/kg/merge 的请求体
# 输入变量（在节点左侧配置）：
#   question     ← 开始 → question
#   cypher_body  ← HTTP_cypher → body
#   local_body   ← HTTP_local → body
#   global_body  ← HTTP_global → body
# 输出变量：body（String）→ 接到 HTTP_merge 节点的请求体（raw）
#
# 为什么要这个节点：三个 body 本身就是 JSON 字符串，直接塞进 HTTP 节点的 JSON 请求体里，
# 引号会冲突；用 json.dumps 统一转义最稳。后端会自己把字符串解析回来。


async def main(args: Args) -> Output:
    import json

    p = args.params
    return {
        "body": json.dumps(
            {
                "question": p.get("question"),
                "cypher": p.get("cypher_body"),
                "local": p.get("local_body"),
                "global": p.get("global_body"),
            },
            ensure_ascii=False,
        )
    }
