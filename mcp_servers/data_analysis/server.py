#!/usr/bin/env python3
"""独立 MCP Server 原型：AI 数据分析（CSV/Excel 自然语言转 SQL）。

从 service/ai/showcase/data_analysis.py 拆出，去掉了对 FastAPI（multipart 文件
上传）/ 项目内部 config.ai 的依赖。原接口用 multipart/form-data 收文件字节，MCP
工具参数只能是 JSON，所以改为接收 base64 编码的文件内容。NL → SQL → DuckDB 执行
的核心逻辑保持不变。

环境变量：
  DASHSCOPE_API_KEY  必需，DashScope（百炼）API Key
  DASHSCOPE_MODEL     可选，NL→SQL 用的模型，默认使用 DEFAULT_CHAT_MODEL 或 qwen-plus

会话说明：
  load_data 返回的 session_id 对应进程内存里的一个 DuckDB 连接，1 小时不用会被
  清理。和原模块一样，仅适用于单进程部署——这是一个原型，不做跨进程/跨重启的
  会话持久化。

启动：
  python server.py                     # stdio，供 Claude Desktop / mcp dev 等本地客户端使用
  python server.py --http --port 8000  # streamable-http，供远程 MCP 客户端使用
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time
import uuid

import dashscope
import duckdb
import pandas as pd
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("data-analysis")

_MODEL = os.environ.get("DASHSCOPE_MODEL", os.environ.get("DEFAULT_CHAT_MODEL", "qwen-plus"))

# 内存会话存储：{session_id: {"conn": duckdb.Connection, "table": str, "df": DataFrame, "ts": float}}
_sessions: dict = {}
_SESSION_TTL = 3600  # 1 hour


def _cleanup_sessions() -> None:
    now = time.time()
    expired = [k for k, v in _sessions.items() if now - v["ts"] > _SESSION_TTL]
    for k in expired:
        try:
            _sessions[k]["conn"].close()
        except Exception:
            pass
        del _sessions[k]


def _nl_to_sql(question: str, table_name: str, columns: list[dict]) -> str:
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("缺少 DASHSCOPE_API_KEY 环境变量")
    dashscope.api_key = api_key

    col_desc = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
    prompt = (
        f"You are a DuckDB SQL expert. Generate a single valid DuckDB SQL SELECT statement.\n"
        f"Table name: {table_name}\n"
        f"Columns: {col_desc}\n"
        f"Question: {question}\n"
        f"Rules:\n"
        f"- Return ONLY the SQL statement, no explanation, no markdown, no backticks\n"
        f"- Use only SELECT statements\n"
        f"- Column names with spaces must be quoted with double quotes\n"
    )
    resp = dashscope.Generation.call(
        model=_MODEL,
        messages=[{"role": "user", "content": prompt}],
        result_format="message",
        temperature=0,
    )
    if not resp or not resp.output or not resp.output.choices:
        raise ValueError("DashScope returned empty response")
    sql = (resp.output.choices[0].message.content or "").strip()
    if sql.startswith("```"):
        lines = sql.split("\n")
        sql = "\n".join(l for l in lines if not l.startswith("```")).strip()
    return sql


@mcp.tool()
def load_data(file_content_base64: str, filename: str) -> dict:
    """加载一份 base64 编码的 CSV/Excel 文件，返回 session_id 供 query_data 使用。

    filename 用于判断文件类型，必须以 .csv / .xlsx / .xls 结尾。
    """
    _cleanup_sessions()
    filename = filename or ""
    try:
        content = base64.b64decode(file_content_base64)
    except Exception as e:
        raise ValueError(f"file_content_base64 不是合法的 base64: {e}") from e

    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        elif filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(content))
        else:
            raise ValueError("不支持的文件类型，请使用 .csv、.xlsx 或 .xls")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"文件解析失败: {e}") from e

    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]

    session_id = str(uuid.uuid4())
    table_name = "data_table"
    conn = duckdb.connect(database=":memory:")
    conn.register(table_name, df)

    _sessions[session_id] = {"conn": conn, "table": table_name, "df": df, "ts": time.time()}

    columns = [{"name": c, "type": str(df[c].dtype)} for c in df.columns]
    preview = df.head(10).fillna("").values.tolist()

    return {
        "session_id": session_id,
        "columns": columns,
        "row_count": len(df),
        "preview": preview,
    }


@mcp.tool()
def query_data(session_id: str, question: str) -> dict:
    """用自然语言向已加载的数据集提问，自动生成 DuckDB SQL 并执行，返回结果表。"""
    session_id = (session_id or "").strip()
    question = (question or "").strip()
    if not session_id or not question:
        raise ValueError("缺少 session_id 或 question")

    session = _sessions.get(session_id)
    if not session:
        raise ValueError("session 不存在或已过期，请重新调用 load_data")

    session["ts"] = time.time()
    conn: duckdb.DuckDBPyConnection = session["conn"]
    table_name: str = session["table"]
    df: pd.DataFrame = session["df"]
    columns = [{"name": c, "type": str(df[c].dtype)} for c in df.columns]

    sql = _nl_to_sql(question, table_name, columns)

    try:
        result_df = conn.execute(sql).df()
    except Exception as e:
        raise ValueError(f"SQL 执行失败: {e}（生成的 SQL: {sql}）") from e

    return {
        "sql": sql,
        "columns": list(result_df.columns),
        "rows": result_df.fillna("").values.tolist(),
    }


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
