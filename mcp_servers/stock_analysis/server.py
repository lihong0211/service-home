#!/usr/bin/env python3
"""独立 MCP Server 原型：A 股股票分析。

从 service/ai/showcase/stock_analysis.py 拆出，去掉了对 FastAPI / 项目内部 MySQL
（config.db.DB_AI_CONFIG）的依赖，改用本地 SQLite 做行情缓存，可独立部署给外部
MCP 客户端使用。分析逻辑（ARIMA / 布林带 / Prophet 分解）保持不变；原来面向前端
的 matplotlib 配图去掉了，改为返回结构化数据（LLM 消费结构化数据比消费图片更有用）。

环境变量：
  TUSHARE_TOKEN         必需，Tushare Pro 的 API token
  STOCK_DB_PATH         可选，SQLite 缓存文件路径，默认 ./data/stock_price.db
  STOCK_BASIC_CACHE_PATH 可选，全市场股票列表磁盘缓存路径，默认 ./data/stock_basic.csv

启动：
  python server.py                     # stdio，供 Claude Desktop / mcp dev 等本地客户端使用
  python server.py --http --port 8000  # streamable-http，供远程 MCP 客户端使用
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("stock-analysis")

_BASE_DIR = Path(__file__).parent
_DB_PATH = os.environ.get("STOCK_DB_PATH", str(_BASE_DIR / "data" / "stock_price.db"))
_STOCK_BASIC_DISK_CACHE = os.environ.get(
    "STOCK_BASIC_CACHE_PATH", str(_BASE_DIR / "data" / "stock_basic.csv")
)

_MIN_ARIMA_ROWS = 30
_MIN_BOLL_ROWS = 21  # 布林带用 20 日均线，至少要有 20+1 行才能算出第一个有效值
_MIN_PROPHET_ROWS = 30

_STOCK_BASIC_TTL = 24 * 3600  # 全市场股票列表内存缓存有效期：24 小时
_STOCK_BASIC_RETRY_COOLDOWN = 300  # Tushare stock_basic 限频后，5 分钟内不再重试真实接口

_stock_basic_cache: pd.DataFrame | None = None
_stock_basic_cache_ts = 0.0
_stock_basic_last_failure_ts = 0.0

# Tushare 免费额度下 stock_basic 限频很紧，缓存都没命中前用这份静态蓝筹股名单兜底
_FALLBACK_STOCKS = pd.DataFrame(
    [
        ("600519.SH", "贵州茅台"), ("000858.SZ", "五粮液"), ("601211.SH", "国泰君安"), ("688981.SH", "中芯国际"),
        ("000001.SZ", "平安银行"), ("000002.SZ", "万科A"), ("600036.SH", "招商银行"), ("601318.SH", "中国平安"),
        ("600000.SH", "浦发银行"), ("601398.SH", "工商银行"), ("601988.SH", "中国银行"), ("601288.SH", "农业银行"),
        ("600030.SH", "中信证券"), ("601688.SH", "华泰证券"), ("300750.SZ", "宁德时代"), ("002594.SZ", "比亚迪"),
        ("600276.SH", "恒瑞医药"), ("600887.SH", "伊利股份"), ("000651.SZ", "格力电器"), ("000333.SZ", "美的集团"),
        ("601857.SH", "中国石油"), ("600028.SH", "中国石化"), ("601899.SH", "紫金矿业"), ("600809.SH", "山西汾酒"),
        ("000568.SZ", "泸州老窖"), ("601888.SH", "中国中免"), ("600690.SH", "海尔智家"), ("002415.SZ", "海康威视"),
        ("300059.SZ", "东方财富"), ("601668.SH", "中国建筑"),
    ],
    columns=["ts_code", "name"],
)


def _get_conn() -> sqlite3.Connection:
    Path(_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS stock_price (
            stock_name TEXT NOT NULL,
            ts_code TEXT NOT NULL,
            trade_date TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, vol REAL, amount REAL,
            PRIMARY KEY (ts_code, trade_date)
        )
        """
    )
    return conn


def _pro():
    """构造 Tushare pro_api 客户端。延迟 import：只有真正用到时才加载这个依赖。"""
    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise ValueError("缺少 TUSHARE_TOKEN 环境变量")
    import tushare as ts

    return ts.pro_api(token)


def _stock_basic() -> pd.DataFrame:
    """全市场股票代码/名称：内存缓存 24 小时 → 磁盘缓存 → 静态兜底名单三层降级。"""
    global _stock_basic_cache, _stock_basic_cache_ts, _stock_basic_last_failure_ts

    if _stock_basic_cache is not None and time.time() - _stock_basic_cache_ts <= _STOCK_BASIC_TTL:
        return _stock_basic_cache

    if time.time() - _stock_basic_last_failure_ts <= _STOCK_BASIC_RETRY_COOLDOWN:
        if os.path.exists(_STOCK_BASIC_DISK_CACHE):
            return pd.read_csv(_STOCK_BASIC_DISK_CACHE, dtype=str)
        return _FALLBACK_STOCKS

    try:
        df = _pro().stock_basic(exchange="", list_status="L", fields="ts_code,name")
        os.makedirs(os.path.dirname(_STOCK_BASIC_DISK_CACHE), exist_ok=True)
        df.to_csv(_STOCK_BASIC_DISK_CACHE, index=False)
        _stock_basic_cache = df
        _stock_basic_cache_ts = time.time()
        return df
    except Exception:
        _stock_basic_last_failure_ts = time.time()
        if os.path.exists(_STOCK_BASIC_DISK_CACHE):
            return pd.read_csv(_STOCK_BASIC_DISK_CACHE, dtype=str)
        return _FALLBACK_STOCKS


def _default_range(days: int = 365) -> tuple[str, str]:
    today = datetime.now().date()
    return (today - timedelta(days=days)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")


def _resolve_range(start_date: str, end_date: str) -> tuple[str, str]:
    default_start, default_end = _default_range()
    return (start_date or default_start).strip(), (end_date or default_end).strip()


def _stock_name(ts_code: str) -> str:
    try:
        df = _stock_basic()
    except Exception:
        return ts_code
    row = df[df["ts_code"] == ts_code]
    return row.iloc[0]["name"] if len(row) else ts_code


def _sync_prices(ts_code: str, start_date: str, end_date: str) -> None:
    """确保本地缓存覆盖 [start_date, end_date]，缺失才向 Tushare 拉取补齐。"""
    conn = _get_conn()
    try:
        c, mn, mx = conn.execute(
            "SELECT COUNT(*), MIN(trade_date), MAX(trade_date) FROM stock_price "
            "WHERE ts_code = ? AND trade_date BETWEEN ? AND ?",
            (ts_code, start_date, end_date),
        ).fetchone()
        # 留 3 天容差：最近几天可能还没有交易数据/非交易日
        covers = bool(
            c and mn and mn <= start_date
            and mx >= (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=3)).strftime("%Y-%m-%d")
        )
        if covers:
            return

        df = _pro().daily(
            ts_code=ts_code,
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""),
        )
        if df is None or df.empty:
            return
        df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        df["stock_name"] = _stock_name(ts_code)
        rows = df[["stock_name", "ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"]].values.tolist()
        conn.executemany(
            "INSERT OR REPLACE INTO stock_price "
            "(stock_name, ts_code, trade_date, open, high, low, close, vol, amount) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def _query_prices(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    conn = _get_conn()
    try:
        return pd.read_sql_query(
            "SELECT trade_date, open, high, low, close, vol, amount FROM stock_price "
            "WHERE ts_code = ? AND trade_date BETWEEN ? AND ? ORDER BY trade_date ASC",
            conn,
            params=(ts_code, start_date, end_date),
        )
    finally:
        conn.close()


@mcp.tool()
def search_stock(keyword: str) -> dict:
    """按股票名称或代码模糊搜索 A 股，返回 ts_code 供其它工具使用（如"茅台"、"600519"）。"""
    keyword = (keyword or "").strip()
    if not keyword:
        raise ValueError("keyword 不能为空")
    df = _stock_basic()
    mask = df["name"].str.contains(keyword, na=False) | df["ts_code"].str.contains(keyword.upper(), na=False)
    hits = df[mask].head(20)
    return {"list": [{"ts_code": r.ts_code, "name": r.name} for r in hits.itertuples()]}


@mcp.tool()
def get_stock_prices(ts_code: str, start_date: str = "", end_date: str = "") -> dict:
    """获取某只 A 股在指定区间内的历史日线行情（开高低收/成交量/成交额）。日期留空默认最近一年。"""
    ts_code = (ts_code or "").strip()
    if not ts_code:
        raise ValueError("ts_code 不能为空")
    start_date, end_date = _resolve_range(start_date, end_date)
    _sync_prices(ts_code, start_date, end_date)
    df = _query_prices(ts_code, start_date, end_date)
    if df.empty:
        raise ValueError(f"{ts_code} 在 {start_date} ~ {end_date} 区间内无数据")
    return {
        "ts_code": ts_code,
        "start_date": start_date,
        "end_date": end_date,
        "rows": df.fillna("").to_dict("records"),
    }


@mcp.tool()
def arima_forecast(ts_code: str, days: int) -> dict:
    """用 ARIMA(5,1,5) 对最近一年收盘价建模，预测未来 N 天走势。"""
    ts_code = (ts_code or "").strip()
    if not ts_code or not days:
        raise ValueError("缺少 ts_code 或 days")
    days = int(days)
    start_date, end_date = _default_range()  # ARIMA 固定用近一年数据训练
    _sync_prices(ts_code, start_date, end_date)
    df = _query_prices(ts_code, start_date, end_date)
    if len(df) < _MIN_ARIMA_ROWS:
        raise ValueError("历史数据不足，无法进行 ARIMA 建模预测")

    from statsmodels.tsa.arima.model import ARIMA

    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    fitted = ARIMA(close, order=(5, 1, 5)).fit()
    forecast = fitted.forecast(steps=days)

    last_date = pd.to_datetime(df["trade_date"].iloc[-1])
    pred_dates = [(last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d") for i in range(days)]
    pred_values = [float(v) for v in forecast]

    last_close = float(close.iloc[-1])
    last_pred = pred_values[-1]
    pct = (last_pred - last_close) / last_close * 100 if last_close else 0.0
    trend = "预计持续走高" if pct > 1 else "预计持续走低" if pct < -1 else "预计相对平稳"

    return {
        "ts_code": ts_code,
        "forecast": [{"date": d, "predicted_close": v} for d, v in zip(pred_dates, pred_values)],
        "trend_summary": f"{trend}，较最近收盘价 {last_close:.2f} 变动约 {pct:.2f}%",
    }


@mcp.tool()
def boll_detection(ts_code: str, start_date: str = "", end_date: str = "") -> dict:
    """布林带（20 日均线 ±2 倍标准差）超买超卖检测。"""
    ts_code = (ts_code or "").strip()
    if not ts_code:
        raise ValueError("ts_code 不能为空")
    start_date, end_date = _resolve_range(start_date, end_date)
    _sync_prices(ts_code, start_date, end_date)
    df = _query_prices(ts_code, start_date, end_date)
    if len(df) < _MIN_BOLL_ROWS:
        raise ValueError("历史数据不足，无法进行布林带检测")

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["MA20"] = df["close"].rolling(window=20).mean()
    df["STD20"] = df["close"].rolling(window=20).std()
    df["UPPER"] = df["MA20"] + 2 * df["STD20"]
    df["LOWER"] = df["MA20"] - 2 * df["STD20"]
    overbought = df[df["close"] > df["UPPER"]][["trade_date", "close"]].rename(columns={"close": "close_price"})
    oversold = df[df["close"] < df["LOWER"]][["trade_date", "close"]].rename(columns={"close": "close_price"})

    return {
        "ts_code": ts_code,
        "overbought": overbought.to_dict("records"),
        "oversold": oversold.to_dict("records"),
    }


@mcp.tool()
def prophet_decompose(ts_code: str, start_date: str = "", end_date: str = "") -> dict:
    """用 Prophet 对收盘价做时间序列分解，拆出长期趋势曲线，以及周内/年度季节性的波动幅度。"""
    ts_code = (ts_code or "").strip()
    if not ts_code:
        raise ValueError("ts_code 不能为空")
    start_date, end_date = _resolve_range(start_date, end_date)
    _sync_prices(ts_code, start_date, end_date)
    df = _query_prices(ts_code, start_date, end_date)
    if len(df) < _MIN_PROPHET_ROWS:
        raise ValueError("历史数据不足，无法进行 Prophet 周期性分析")

    from prophet import Prophet

    pdf = pd.DataFrame(
        {"ds": pd.to_datetime(df["trade_date"]), "y": pd.to_numeric(df["close"], errors="coerce")}
    ).dropna()
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(pdf)
    forecast = m.predict(m.make_future_dataframe(periods=0))  # periods=0：只分解历史区间，不外推

    # 趋势曲线降采样到最多 30 个点，避免把整年每日数据都塞进工具返回值
    trend_df = forecast[["ds", "trend"]]
    if len(trend_df) > 30:
        idx = np.linspace(0, len(trend_df) - 1, 30, dtype=int)
        trend_df = trend_df.iloc[idx]
    trend_series = [
        {"date": d.strftime("%Y-%m-%d"), "trend": float(t)} for d, t in zip(trend_df["ds"], trend_df["trend"])
    ]

    weekly_amplitude = float(forecast["weekly"].max() - forecast["weekly"].min()) if "weekly" in forecast else None
    yearly_amplitude = float(forecast["yearly"].max() - forecast["yearly"].min()) if "yearly" in forecast else None

    return {
        "ts_code": ts_code,
        "trend_series": trend_series,
        "weekly_seasonality_amplitude": weekly_amplitude,
        "yearly_seasonality_amplitude": yearly_amplitude,
    }


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
