# Coze 工作流 kg_build 的「代码」节点（Python）
# 输入变量（在节点左侧配置）：
#   item      ← 循环当前项（top100.json 的一条：rank/douban_id/title/imdb_id/countries）
#   detail    ← getMovieDetailByIMDBID 输出的 data
#   themes / locations / nominated / won ← 大模型节点的 4 个输出字段（Array<String>）
# 输出变量：body（String）→ 接到 HTTP 节点的 JSON body


async def main(args: Args) -> Output:
    p = args.params
    item = p.get("item") or {}
    d = p.get("detail") or {}
    attrs = d.get("attrs") or {}

    def first(key):
        v = attrs.get(key) or []
        return v[0] if v else None

    rating = d.get("rating") or {}
    # 又名："肖申克的救赎 / 月黑高飞(港)" → ["月黑高飞"]，去掉地区后缀和与中文名重复的
    # 括号里也可能有 "/"（如 "铁达尼号(港 / 台)"），所以先整体去掉括号再拆
    import re
    alt = re.sub(r"[(（][^)）]*[)）]", "", d.get("alt_title") or "")
    aliases = []
    for a in alt.split("/"):
        a = a.strip()
        if a and a != item.get("title") and a != d.get("title") and a not in aliases:
            aliases.append(a)

    movie = {
        "imdb_id": item.get("imdb_id"),
        "douban_id": item.get("douban_id"),
        "title": item.get("title"),          # 豆瓣中文名
        "original_title": d.get("title"),    # 原名
        "year": first("year"),
        "rating": rating.get("average"),
        "num_raters": rating.get("numRaters"),
        "duration": first("movie_duration"),
        "summary": d.get("summary"),
        "aliases": aliases,
    }

    rels = []

    def add(rel, names, with_order=False):
        for i, n in enumerate(names or []):
            if n:
                r = {"rel": rel, "name": n}
                if with_order:
                    r["props"] = {"order": i + 1}
                rels.append(r)

    # 结构化字段：代码直接映射
    add("DIRECTED_BY", attrs.get("director"))
    add("WRITTEN_BY", attrs.get("writer"))
    add("STARRING", (attrs.get("cast") or [])[:8], with_order=True)
    add("HAS_GENRE", attrs.get("movie_type"))
    add("PRODUCED_IN", attrs.get("country"))
    add("IN_LANGUAGE", attrs.get("language"))
    add("RELEASED_IN", [first("year")])
    # 标签里和类型/国家/年份同名的（如"剧情""美国"）已经有专门的关系，去掉避免重复节点
    dup = set((attrs.get("movie_type") or []) + (attrs.get("country") or []) + (attrs.get("year") or []))
    add("HAS_TAG", [t.get("name") for t in (d.get("tags") or []) if t.get("name") not in dup])

    # 简介里的隐含信息：大模型抽取
    add("HAS_THEME", p.get("themes"))
    add("SET_IN", p.get("locations"))
    add("NOMINATED_FOR", p.get("nominated"))
    add("WON_AWARD", p.get("won"))

    import json
    return {"body": json.dumps({"movie": movie, "relations": rels}, ensure_ascii=False)}
