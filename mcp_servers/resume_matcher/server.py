#!/usr/bin/env python3
"""独立 MCP Server 原型：简历与职位匹配分析。

从 service/ai/showcase/resume_matcher.py 拆出，去掉了对 FastAPI（multipart 文件
上传）/ 项目内部 config.ai、service.ai._dashscope_common 的依赖。原接口用
multipart/form-data 收 PDF 字节，MCP 工具参数只能是 JSON，所以改为接收 base64
编码的 PDF 内容。PDF 解析 + LLM 匹配分析的核心逻辑保持不变。

环境变量：
  DASHSCOPE_API_KEY  必需，DashScope（百炼）API Key
  DASHSCOPE_MODEL     可选，匹配分析用的模型，默认使用 DEFAULT_CHAT_MODEL 或 qwen-plus

启动：
  python server.py                     # stdio，供 Claude Desktop / mcp dev 等本地客户端使用
  python server.py --http --port 8000  # streamable-http，供远程 MCP 客户端使用
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys

from mcp.server.fastmcp import FastMCP
from openai import OpenAI

mcp = FastMCP("resume-matcher")

_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_MODEL = os.environ.get("DASHSCOPE_MODEL", os.environ.get("DEFAULT_CHAT_MODEL", "qwen-plus"))

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY 环境变量")
        _client = OpenAI(api_key=api_key, base_url=_DASHSCOPE_BASE_URL, timeout=120.0)
    return _client


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        import PyPDF2

        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception:
        pass
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    except Exception as e:
        raise ValueError(f"PDF 解析失败: {e}") from e


@mcp.tool()
def resume_match(resume_pdf_base64: str, job_description: str) -> dict:
    """分析一份 base64 编码的简历 PDF 与职位描述的匹配程度。

    返回 0-100 匹配分、优势/差距/改进建议，以及简历摘要。仅支持文字型 PDF
    （扫描件/图片型 PDF 提取不到文字会报错）。
    """
    job_description = (job_description or "").strip()
    if not resume_pdf_base64 or not job_description:
        raise ValueError("缺少 resume_pdf_base64 或 job_description")

    try:
        pdf_bytes = base64.b64decode(resume_pdf_base64)
    except Exception as e:
        raise ValueError(f"resume_pdf_base64 不是合法的 base64: {e}") from e

    resume_text = _extract_pdf_text(pdf_bytes)
    if not resume_text:
        raise ValueError("无法从 PDF 中提取文字，请确认为文字型 PDF")

    prompt = f"""请分析以下简历与职位描述的匹配程度，以 JSON 格式返回分析结果。

简历内容：
{resume_text[:3000]}

职位描述：
{job_description[:2000]}

请以如下 JSON 格式返回（不要有其他内容）：
{{
  "score": <0-100 的整数匹配分>,
  "strengths": ["优势1", "优势2", ...],
  "gaps": ["差距1", "差距2", ...],
  "suggestions": ["建议1", "建议2", ...],
  "resume_summary": "简历摘要（100字以内）"
}}"""

    resp = _get_client().chat.completions.create(
        model=_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=1024,
    )
    text = resp.choices[0].message.content or ""
    start = text.find("{")
    end = text.rfind("}") + 1
    if not (start >= 0 and end > start):
        raise ValueError("LLM 返回格式错误")
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM 返回格式解析失败: {e}") from e


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
