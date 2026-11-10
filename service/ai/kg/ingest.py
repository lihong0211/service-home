"""POST /ai/kg/ingest：把一部电影及其关系写入 Neo4j（Coze 工作流 A 调用）。

请求体：
{
  "movie": {"imdb_id": "tt0111161", "title": "肖申克的救赎", "douban_id": "1292052",
            "original_title": "...", "year": "1994", "rating": "9.7",
            "num_raters": 3348150, "duration": "142分钟", "summary": "...",
            "aliases": ["月黑高飞"]},
  "relations": [{"rel": "DIRECTED_BY", "name": "弗兰克·德拉邦特 Frank Darabont"},
                {"rel": "STARRING", "name": "蒂姆·罗宾斯 Tim Robbins", "props": {"order": 1}}]
}

同一部电影重复写入是幂等的：先删掉这部电影的业务出边（REL_TARGET 里的，不动 IN_COMMUNITY）再重写，
再清理没有关系的孤立节点。
"""
import re

from fastapi import Request

from service.ai.kg._common import check_api_key, get_driver

# 关系类型 → 目标节点标签。只接受白名单内的关系，标签和关系名会拼进 Cypher，不能来自用户输入。
REL_TARGET = {
    "DIRECTED_BY": "Person",
    "WRITTEN_BY": "Person",
    "STARRING": "Person",
    "HAS_GENRE": "Genre",
    "PRODUCED_IN": "Country",
    "IN_LANGUAGE": "Language",
    "RELEASED_IN": "Year",
    "HAS_TAG": "Tag",
    "HAS_THEME": "Theme",
    "SET_IN": "Location",
    "NOMINATED_FOR": "Award",
    "WON_AWARD": "Award",
}

# "蒂姆·罗宾斯 Tim Robbins" → ("蒂姆·罗宾斯", "Tim Robbins")；英文名可能带重音字母（Qi Lü、Penélope Cruz）
_ZH_EN = re.compile(r"^(.*[㐀-鿿].*?)\s+([^㐀-鿿]+)$")

_constraints_ready = False


def _split_person(name: str) -> tuple[str, str | None]:
    m = _ZH_EN.match(name)
    return (m.group(1).strip(), m.group(2).strip()) if m else (name, None)


def _to_int(v) -> int | None:
    m = re.search(r"\d+", str(v)) if v is not None else None
    return int(m.group()) if m else None


def _to_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _movie_props(movie: dict) -> dict:
    props = {
        "douban_id": movie.get("douban_id"),
        "original_title": movie.get("original_title"),
        "year": _to_int(movie.get("year")),
        "rating": _to_float(movie.get("rating")),
        "num_raters": _to_int(movie.get("num_raters")),
        "duration_min": _to_int(movie.get("duration")),
        "summary": movie.get("summary"),
        "aliases": [str(a).strip() for a in (movie.get("aliases") or []) if str(a).strip()],
    }
    return {k: v for k, v in props.items() if v not in (None, "", [])}


def _group_relations(relations: list) -> tuple[dict, list]:
    """按 (关系, 标签) 分组并去重；返回 ({(rel, label): [item]}, skipped)。"""
    groups: dict[tuple[str, str], dict[str, dict]] = {}
    skipped = []
    for r in relations:
        rel = str((r or {}).get("rel", "")).strip().upper()
        name = str((r or {}).get("name", "")).strip()
        label = REL_TARGET.get(rel)
        if not label or not name:
            skipped.append(r)
            continue
        name_en = None
        if label == "Person":
            name, name_en = _split_person(name)
        props = {
            k: v for k, v in ((r.get("props") or {}).items())
            if isinstance(v, (str, int, float, bool))
        }
        groups.setdefault((rel, label), {}).setdefault(
            name, {"name": name, "name_en": name_en, "props": props}
        )
    # 豆瓣用户常把主创名打成标签，已有 Person 节点，去掉避免同一个人两个节点。写法有好几种：
    # 全名"汤姆·汉克斯"、姓"诺兰"/"Hanks"、连写英文名"TomHanks"
    aliases = set()
    for (_, label), items in groups.items():
        if label != "Person":
            continue
        for name, it in items.items():
            aliases.add(name)
            if "·" in name:
                aliases.add(name.split("·")[-1])
            if it["name_en"]:
                aliases.add(it["name_en"].replace(" ", "").lower())
                aliases.add(it["name_en"].split()[-1].lower())
    tags = groups.get(("HAS_TAG", "Tag"), {})
    for n in [t for t in tags if t in aliases or t.replace(" ", "").lower() in aliases]:
        del tags[n]
    return {k: list(v.values()) for k, v in groups.items() if v}, skipped


async def _ensure_constraints(driver):
    global _constraints_ready
    if _constraints_ready:
        return
    stmts = [
        "CREATE CONSTRAINT movie_imdb IF NOT EXISTS FOR (n:Movie) REQUIRE n.imdb_id IS UNIQUE",
        "CREATE CONSTRAINT entity_ext_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.ext_id IS UNIQUE",
    ] + [
        f"CREATE CONSTRAINT {label.lower()}_name IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE"
        for label in sorted(set(REL_TARGET.values()))
    ]
    for s in stmts:
        await driver.execute_query(s)
    _constraints_ready = True


async def _write(tx, imdb_id: str, title: str, props: dict, groups: dict):
    await tx.run(
        """
        MERGE (m:Movie:Entity {imdb_id: $imdb_id})
        ON CREATE SET m.ext_id = randomUUID()
        SET m += $props, m.name = $title
        WITH m
        OPTIONAL MATCH (m)-[r]->()
        WHERE type(r) IN $rel_types
        DELETE r
        """,
        imdb_id=imdb_id, title=title, props=props, rel_types=list(REL_TARGET),
    )
    for (rel, label), items in groups.items():
        await tx.run(
            f"""
            MATCH (m:Movie {{imdb_id: $imdb_id}})
            UNWIND $items AS it
            MERGE (n:{label}:Entity {{name: it.name}})
            ON CREATE SET n.ext_id = randomUUID()
            SET n.name_en = coalesce(it.name_en, n.name_en)
            MERGE (m)-[r:{rel}]->(n)
            SET r += it.props
            """,
            imdb_id=imdb_id, items=items,
        )
    await tx.run("MATCH (n:Entity) WHERE NOT n:Movie AND NOT (n)--() DELETE n")


async def kg_ingest_api(request: Request):
    denied = check_api_key(request)
    if denied:
        return denied
    body = await request.json()
    movie = body.get("movie") or {}
    imdb_id = str(movie.get("imdb_id", "")).strip()
    title = str(movie.get("title", "")).strip()
    if not re.fullmatch(r"tt\d+", imdb_id) or not title:
        return {"code": 400, "msg": "movie.imdb_id (tt...) and movie.title are required"}, 400

    groups, skipped = _group_relations(body.get("relations") or [])
    driver = get_driver()
    await _ensure_constraints(driver)
    async with driver.session() as session:
        await session.execute_write(_write, imdb_id, title, _movie_props(movie), groups)

    return {
        "code": 0,
        "msg": "success",
        "data": {
            "imdb_id": imdb_id,
            "relations": sum(len(v) for v in groups.values()),
            "by_rel": {rel: len(v) for (rel, _), v in groups.items()},
            "skipped": skipped,
        },
    }
