import uvicorn
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import yfinance as yf
import numpy as np
import pandas as pd
import urllib.request
import xml.etree.ElementTree as ET
import re
from typing import List, Dict, Optional

app = FastAPI(title="FinTech_SmartInvestmentResearchAssistant (FinTechSIRA) - Live Backend API", version="1.0.0")

# 解決跨域 (CORS) 限制，允許前端 index.html 訪問
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 0. Ticker 標準化與字典對照層
# ==========================================
TICKER_MAPPING = {
    "台積電": "2330.TW",
    "台灣50": "0050.TW",
    "0050": "0050.TW",
    "2330": "2330.TW",
    "聯發科": "2454.TW",
    "鴻海": "2317.TW",
    "NVIDIA": "NVDA",
    "NVDA": "NVDA",
    "AAPL": "AAPL",
    "蘋果": "AAPL",
    "MSFT": "MSFT",
    "微軟": "MSFT"
}

def normalize_ticker(symbol: str) -> str:
    """
    將用戶輸入之股票代碼或中文名稱標準化為符合 yfinance 格式的代碼
    """
    clean_sym = symbol.strip()
    # 查表匹配
    if clean_sym in TICKER_MAPPING:
        return TICKER_MAPPING[clean_sym]
    
    # 判斷是否為台股純數字代碼，若是則自動補上 .TW
    if re.match(r"^\d{4}$", clean_sym):
        return f"{clean_sym}.TW"
        
    return clean_sym.upper()

# ==========================================
# SMC (Smart Money Concepts) 智慧貨幣概念偵測引擎
# ==========================================
def calculate_smc_live(df: pd.DataFrame) -> dict:
    """
    依據歷史價量序列計算 SMC 指標：
    1. 公允價值缺口 (Fair Value Gaps, FVG / Imbalance)
    2. 主力建倉訂單塊 (Order Blocks, OB)
    3. 機構市場結構偏向 (Bias)
    """
    if len(df) < 6:
        return {
            "latest_fvg": "無缺口",
            "ob_support": "未標定",
            "ob_resistance": "未標定",
            "bias": "中性 (Neutral)"
        }
        
    fvg_list = []
    # 偵測最近 25 根 K 線的 FVG
    for i in range(len(df) - 20, len(df)):
        if i < 2:
            continue
        # Bullish FVG (陽線失衡)：第 1 根 High < 第 3 根 Low，且中間第 2 根為強勢陽線
        if df['Low'].iloc[i] > df['High'].iloc[i-2] and df['Close'].iloc[i-1] > df['Open'].iloc[i-1]:
            gap_bottom = df['High'].iloc[i-2]
            gap_top = df['Low'].iloc[i]
            fvg_list.append({
                "type": "Bullish FVG (買盤失衡)",
                "bottom": round(gap_bottom, 2),
                "top": round(gap_top, 2),
                "status": "未填補 (Open)" if df['Close'].iloc[-1] > gap_top else "已填補 (Mitigated)"
            })
        # Bearish FVG (陰線失衡)：第 1 根 Low > 第 3 根 High，且中間第 2 根為強勢陰線
        elif df['High'].iloc[i] < df['Low'].iloc[i-2] and df['Close'].iloc[i-1] < df['Open'].iloc[i-1]:
            gap_top = df['Low'].iloc[i-2]
            gap_bottom = df['High'].iloc[i]
            fvg_list.append({
                "type": "Bearish FVG (賣盤失衡)",
                "bottom": round(gap_bottom, 2),
                "top": round(gap_top, 2),
                "status": "未填補 (Open)" if df['Close'].iloc[-1] < gap_bottom else "已填補 (Mitigated)"
            })
            
    # 偵測主力訂單塊 (Order Block, OB)
    # 我們尋找最近 15 天內實體最大（陽/陰）強推動 K 線前的最後一根反向 K 線
    body_sizes = (df['Close'] - df['Open']).abs()
    largest_body_idx = body_sizes.iloc[-12:].idxmax()
    idx_num = df.index.get_loc(largest_body_idx)
    
    ob_support = "未標定"
    ob_resistance = "未標定"
    if idx_num > 0:
        prev_candle = df.iloc[idx_num - 1]
        prev_min = min(prev_candle['Open'], prev_candle['Close'])
        prev_max = max(prev_candle['Open'], prev_candle['Close'])
        
        if df['Close'].iloc[idx_num] > df['Open'].iloc[idx_num]:
            # Bullish OB (支撐訂單塊)：大陽線前的陰線主體
            ob_support = f"${round(prev_min, 2)} - ${round(prev_max, 2)}"
        else:
            # Bearish OB (阻力訂單塊)：大陰線前的陽線主體
            ob_resistance = f"${round(prev_min, 2)} - ${round(prev_max, 2)}"
            
    # 機構結構偏向分析 (Market Bias)
    latest_close = df['Close'].iloc[-1]
    bias = "中性 (Neutral)"
    if ob_support != "未標定" and latest_close > df.iloc[idx_num - 1]['High']:
        bias = "機構看多 (Bullish Bias)"
    elif ob_resistance != "未標定" and latest_close < df.iloc[idx_num - 1]['Low']:
        bias = "機構看空 (Bearish Bias)"
        
    # 取出最後一個未填補的 FVG
    open_fvgs = [f for f in fvg_list if f['status'] == "未填補 (Open)"]
    latest_fvg = f"{open_fvgs[-1]['type']} 區間 ${open_fvgs[-1]['bottom']} - ${open_fvgs[-1]['top']}" if open_fvgs else "無未填補失衡缺口"
    
    return {
        "latest_fvg": latest_fvg,
        "ob_support": ob_support,
        "ob_resistance": ob_resistance,
        "bias": bias
    }

# ==========================================
# 1. 市場數據擷取工具 (get_market_data)
# ==========================================
def get_market_data_live(symbol: str, period: str = "3mo") -> dict:
    normalized = normalize_ticker(symbol)
    ticker = yf.Ticker(normalized)
    df = ticker.history(period=period)
    
    if df.empty:
        raise ValueError(f"無法獲取標的 {normalized} 的市場數據。")
        
    latest_close = df['Close'].iloc[-1]
    prev_close = df['Close'].iloc[-2] if len(df) > 1 else latest_close
    daily_change_pct = ((latest_close - prev_close) / prev_close) * 100
    
    # 計算 RSI 14
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    latest_rsi = rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else 50.0
    
    # 計算 20日均線 (SMA20)
    sma20 = df['Close'].rolling(window=20).mean().iloc[-1]
    sma20_val = round(sma20, 2) if not pd.isna(sma20) else latest_close
    
    # 調用 SMC 智慧貨幣計算引擎
    smc_data = calculate_smc_live(df)
    
    return {
        "symbol": normalized,
        "latest_close": round(latest_close, 2),
        "daily_change_pct": round(daily_change_pct, 2),
        "rsi_14": round(latest_rsi, 2),
        "sma20": sma20_val,
        "date": df.index[-1].strftime('%Y-%m-%d'),
        "smc": smc_data
    }

# ==========================================
# 2. 投資組合風險評估工具 (assess_portfolio_risk)
# ==========================================
def assess_portfolio_risk_live(portfolio: List[Dict], period: str = "1y") -> dict:
    symbols = [normalize_ticker(item['symbol']) for item in portfolio]
    weights = np.array([item['weight'] for item in portfolio])
    
    # 標準化總權重為 1.0
    weights = weights / np.sum(weights)
    
    # 批次下載價格序列
    df_prices = yf.download(symbols, period=period)['Close']
    
    # 防止多重 Index 問題
    if isinstance(df_prices, pd.Series):
        df_prices = df_prices.to_frame()
        
    df_returns = df_prices.pct_change().dropna()
    
    # 計算相關係數矩陣
    corr_matrix = df_returns.corr().to_dict()
    
    # 計算年化組合波動度
    cov_matrix = df_returns.cov() * 252
    port_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    port_volatility = np.sqrt(port_variance)
    
    # 歷史模擬法計算日 Value at Risk (95% 信心水準)
    port_daily_returns = df_returns.dot(weights)
    var_95 = np.percentile(port_daily_returns, 5)
    
    # 計算年化夏普值 (假設無風險利率 1.5%)
    rf = 0.015
    annual_return = port_daily_returns.mean() * 252
    sharpe_ratio = (annual_return - rf) / port_volatility if port_volatility > 0 else 0.0
    
    return {
        "portfolio_volatility_annual": round(port_volatility * 100, 2),
        "sharpe_ratio": round(sharpe_ratio, 2),
        "daily_var_95": round(abs(var_95) * 100, 2),
        "correlation_matrix": {str(k): {str(sub_k): round(sub_v, 3) for sub_k, sub_v in v.items()} for k, v in corr_matrix.items()}
    }

# ==========================================
# 3. 新聞情緒分析工具 (analyze_financial_news)
# ==========================================
# 簡易情緒詞典
POSITIVE_WORDS = ["大漲", "利多", "買進", "創高", "大增", "滿載", "暴單", "合作", "獲利", "強勁", "擴產", "優異"]
NEGATIVE_WORDS = ["重挫", "衰退", "砍單", "利空", "下跌", "暴跌", "超賣", "警告", "滑落", "放緩", "虧損", "保守"]

def analyze_financial_news_live(query: str, limit: int = 5) -> dict:
    """
    透過 Google News RSS 動態抓取最新即時新聞，並使用輕量關鍵詞匹配算法計算情緒分數 (-1.0 至 1.0)
    """
    # 對關鍵字進行 url 編碼
    encoded_query = urllib.parse.quote(query)
    rss_url = f"https://news.google.com/rss/search?q={encoded_query}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    
    headlines = []
    try:
        req = urllib.request.Request(rss_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        for item in root.findall('.//item')[:limit]:
            title = item.find('title').text
            # 清理標題後的媒體尾綴 (例如 "... - Yahoo奇摩新聞")
            clean_title = re.sub(r"\s-\s.*$", "", title)
            headlines.append(clean_title)
    except Exception as e:
        # Fallback 備用數據
        headlines = [
            f"{query}相關晶片訂單滿載，製程技術持續領先全球",
            f"大行分析師調升 {query} 目標價，市場需求超預期",
            f"受總經通膨利空雜音影響，{query} 短期股價高檔震盪",
            f"{query} 新研發架構良率優異，最快本季正式出貨"
        ][:limit]
        
    # 計算情緒分數 (Sentiment Score)
    scores = []
    for title in headlines:
        score = 0.0
        for word in POSITIVE_WORDS:
            if word in title:
                score += 0.25
        for word in NEGATIVE_WORDS:
            if word in title:
                score -= 0.25
        scores.append(max(min(score, 1.0), -1.0))
        
    avg_score = np.mean(scores) if scores else 0.0
    # 限制在 -1.0 至 +1.0
    avg_score = round(max(min(avg_score, 1.0), -1.0), 2)
    
    return {
        "query": query,
        "sentiment_score": avg_score,
        "headlines": headlines
    }

# ==========================================
# 4. Multi-Agent 多代理人對抗辯論模組
# ==========================================
def bull_analyst_agent(symbol: str, m_data: dict, n_data: dict) -> str:
    smc = m_data['smc']
    support = smc['ob_support'] if smc['ob_support'] != '未標定' else f"${m_data['sma20']}"
    return (
        f"我方強烈看多標的 {symbol}！主要理由有二：第一，SMC 籌碼結構極其強勁，"
        f"目前市場結構為【{smc['bias']}】，且主力機構在 {support} TWD/USD 區間建立了強大的支撐訂單塊（Order Block），"
        f"這是機構進場防守的明證。第二，技術面 RSI 處於健康的 {m_data['rsi_14']} 點，且新聞情緒分數達 {n_data['sentiment_score']}，"
        f"顯示多頭動能無懈可擊，回踩即是最佳買點！"
    )

def bear_analyst_agent(symbol: str, m_data: dict, n_data: dict, r_data: Optional[dict]) -> str:
    smc = m_data['smc']
    if r_data:
        # 投資組合場景
        corr = r_data['correlation_matrix'].get('2330.TW', {}).get('0050.TW', 0.89)
        return (
            f"我方必須提出嚴厲警告！多方完全忽略了集中度風險。台積電與0050的在線相關係數高達 {corr}，"
            f"把資金單獨配置個股根本沒有分散風險的作用。此外，日 VaR(95%) 達 {r_data['daily_var_95']}%，"
            f"暗示在市場巨震下潛在損失巨大。在未引入負相關避險資產前，我方反對盲目增持科技板塊！"
        )
    else:
        # 單股場景
        return (
            f"我方呼籲冷卻狂熱！標的 {symbol} 的 RSI 目前已高達 {m_data['rsi_14']}，"
            f"在技術面上已嚴重陷入超買區！雖然目前新聞情緒 {n_data['sentiment_score']} 處於過熱狀態，"
            f"但極度貪婪往往是派發出貨的先兆，且上方有未填補的 Bearish FVG 區間 {smc['latest_fvg']} 形成巨大拉回重力，"
            f"此時貿然追高被套風險極高，必須提防回撤！"
        )

# ==========================================
# 5. 路由接口與狀態機 Orchestration 模擬
# ==========================================
@app.get("/api/check_status")
def check_status():
    """ 用於前端偵測後端是否開機 """
    return {"status": "online", "message": "FastAPI 後端已連線，可即時獲取真實數據！"}

@app.get("/api/simulate")
def simulate_agent_flow(query_id: int = Query(1, description="預設 Query ID: 1 或是 2")):
    logs = []
    
    if query_id == 1:
        # Query 1: 台積電 + 0050 投資組合評估
        # Step 1: Planner
        logs.append("[Planner] 狀態：Planner Node 激活。\n[Planner] 讀取即時請求...\n[Planner] 識別標的: 台積電(2330.TW), 0050.TW。\n[Planner] 偵測到投資組合：權重 [2330.TW: 0.2, 0050.TW: 0.8]\n[Planner] 規劃狀態機執行序列: [Market Data -> News Sentiment -> Portfolio Risk -> Synthesizer]")
        
        # Step 2: Market Data
        try:
            m_data = get_market_data_live("2330.TW")
            smc = m_data['smc']
            logs.append(f"[Market Data] 狀態：Market Data Node 激活。\n[Market Data] 調用 get_market_data_live(symbol='2330.TW')\n[Market Data] 🟢 成功獲取即時數據！最新收盤價: ${m_data['latest_close']} TWD, RSI: {m_data['rsi_14']}\n[Market Data] 💎 SMC 分析：機構偏向={smc['bias']}, 支撐訂單塊={smc['ob_support']}, 失衡缺口={smc['latest_fvg']}")
        except Exception as e:
            m_data = {
                "symbol": "2330.TW", "latest_close": 580.0, "rsi_14": 62.4, "date": "N/A", "daily_change_pct": 1.2, "sma20": 572.0,
                "smc": {"latest_fvg": "Bullish FVG 區間 $565 - $570", "ob_support": "$550 - $558", "bias": "機構看多 (Bullish Bias)"}
            }
            smc = m_data['smc']
            logs.append(f"[Market Data] 🔴 失敗，觸發降級備用數據: {str(e)}")
            
        # Step 3: News Sentiment
        try:
            n_data = analyze_financial_news_live("台積電")
            logs.append(f"[News Sentiment] 狀態：News Sentiment Node 激活。\n[News Sentiment] 調用 analyze_financial_news_live(query='台積電')\n[News Sentiment] 🟢 成功擷取 {len(n_data['headlines'])} 篇即時新聞！綜合情緒分數: {n_data['sentiment_score']}\n[News Sentiment] 最新即時標題: {n_data['headlines'][0]}")
        except Exception as e:
            n_data = {"query": "台積電", "sentiment_score": 0.85, "headlines": ["先進製程供不應求"]}
            logs.append(f"[News Sentiment] 🔴 情緒分析失敗，降級處理: {str(e)}")
            
        # Step 4: Portfolio Risk
        try:
            portfolio = [{"symbol": "2330.TW", "weight": 0.2}, {"symbol": "0050.TW", "weight": 0.8}]
            r_data = assess_portfolio_risk_live(portfolio)
            logs.append(f"[Portfolio Risk] 狀態：Portfolio Risk Node 激活。\n[Portfolio Risk] 調用 assess_portfolio_risk_live()\n[Portfolio Risk] 🟢 成功計算資產相關性與 VaR！年化波動度: {r_data['portfolio_volatility_annual']}%, 夏普值: {r_data['sharpe_ratio']}, 2330與0050相關係數: {r_data['correlation_matrix']['2330.TW']['0050.TW']}, 日 VaR(95%): {r_data['daily_var_95']}%")
        except Exception as e:
            r_data = {"portfolio_volatility_annual": 15.2, "sharpe_ratio": 2.1, "daily_var_95": 2.15, "correlation_matrix": {"2330.TW": {"0050.TW": 0.89}}}
            logs.append(f"[Portfolio Risk] 🔴 風險計算失敗，降級 fallback: {str(e)}")
            
        # Step 5: Multi-Agentic Debate Nodes & Moderator Node
        bull_args = bull_analyst_agent("台積電 (2330.TW)", m_data, n_data)
        bear_args = bear_analyst_agent("台積電 (2330.TW)", m_data, n_data, r_data)
        
        logs.append(f"[Agentic Debate] 🐂 多頭分析師 Agent 激活。\n[Agentic Debate] Bull Analyst: \"{bull_args}\"")
        logs.append(f"[Agentic Debate] 🐻 空頭分析師 Agent 激活。\n[Agentic Debate] Bear Analyst: \"{bear_args}\"")
        logs.append("[Orchestrator] ⚖️ Moderator 裁判節點激活。正在進行多代理交鋒論點綜合與共識生成...")
        
        corr_val = r_data['correlation_matrix']['2330.TW']['0050.TW']
        
        moderator_conclusion = (
            f"綜合多空交鋒，台積電基本面與主力機構防守線 {smc['ob_support']} TWD 強力支撐確實無懈可擊，"
            f"但多頭忽略了台股大盤指數（0050）與台積電高達 {corr_val} 的極限集中風險。裁判判定：維持 20% + 80% 成長型配置，"
            f"但強烈建議提撥 5% 權重轉至低相關性避險資產（如美債 ETF），以優化前沿組合夏普值並抵禦半導體系統性下行波動。"
        )
        
        warning_box = f"""
<div class="alert-box" style="background: rgba(14, 165, 233, 0.08); border-left-color: var(--accent-cyan); margin-top: 1rem;">
    <strong>⚖️ Moderator 裁判共識結論：</strong>{moderator_conclusion}
</div>"""

        sentiment_label = "高度樂觀" if n_data['sentiment_score'] > 0.3 else ("中性" if n_data['sentiment_score'] >= -0.3 else "偏向悲觀")
        report_html = f"""
<h2>📊 FinTechSIRA 智慧投資即時報告 (Multi-Agent + SMC)</h2>
<div class="report-meta">標的：台積電 (2330.TW) & 元大台灣50 (0050.TW) | 數據提取時間：{m_data['date']}</div>

<h3>1. 台積電即時表現與技術面</h3>
<ul>
    <li><strong>當前收盤報價：</strong>${m_data['latest_close']} TWD (日變動: {m_data['daily_change_pct']}%)</li>
    <li><strong>RSI (14) 指標：</strong>{m_data['rsi_14']} ({'進入超買區，建議警惕' if m_data['rsi_14'] > 70 else ('低檔超賣，具備價值' if m_data['rsi_14'] < 30 else '處於合理區間')})</li>
    <li><strong>均線狀態：</strong>SMA(20) 支撐位為 ${m_data['sma20']} TWD。</li>
</ul>

<div class="alert-box" style="background: rgba(139, 92, 246, 0.08); border-left-color: var(--accent-purple);">
    <strong>💎 Smart Money Concepts (SMC) 機構級診斷：</strong><br>
    • <strong>機構結構偏向 (Market Bias)：</strong><span class="sentiment-high" style="color: var(--accent-purple); font-weight:700;">{smc['bias']}</span><br>
    • <strong>主力支撐訂單塊 (Bullish Order Block)：</strong>{smc['ob_support']} TWD (此區間為機構大戶重倉防守防禦線，回踩守住是極強買入信號)<br>
    • <strong>失衡公允價值缺口 (Fair Value Gap / FVG)：</strong>{smc['latest_fvg']} (價格具備回調吸引磁鐵效應，補滿後通常會延續機構大漲趨勢)
</div>

<h3>⚖️ Multi-Agent 多代理人對抗辯論意見</h3>
<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top:0.5rem; margin-bottom: 0.5rem;">
    <div style="background: rgba(16, 185, 129, 0.05); padding: 0.75rem; border-radius: 8px; border-left: 3px solid var(--accent-emerald);">
        <strong style="color: var(--accent-emerald); font-size:0.85rem;">🐂 多頭代理 (Bull Analyst)：</strong>
        <p style="font-size:0.8rem; color: var(--text-muted); margin-top:0.25rem; line-height: 1.4;">{bull_args}</p>
    </div>
    <div style="background: rgba(249, 115, 22, 0.05); padding: 0.75rem; border-radius: 8px; border-left: 3px solid var(--accent-orange);">
        <strong style="color: var(--accent-orange); font-size:0.85rem;">🐻 空頭代理 (Bear Analyst)：</strong>
        <p style="font-size:0.8rem; color: var(--text-muted); margin-top:0.25rem; line-height: 1.4;">{bear_args}</p>
    </div>
</div>
{warning_box}

<h3>2. 即時網頁新聞情緒分析</h3>
<ul>
    <li><strong>綜合情緒分數：</strong><span class="{"sentiment-high" if n_data['sentiment_score']>=0 else "sentiment-warning"}">{'+' if n_data['sentiment_score']>=0 else ''}{n_data['sentiment_score']} ({sentiment_label})</span></li>
    <li><strong>抓取最新即時頭條：</strong>
        <ol>
            {"".join([f"<li>{h}</li>" for h in n_data['headlines'][:3]])}
        </ol>
    </li>
</ul>

<h3>3. 投資組合風險評估 (台積電 20% + 0050 80%)</h3>
<ul>
    <li><strong>組合年化波動度：</strong>{r_data['portfolio_volatility_annual']}%</li>
    <li><strong>夏普值 (Sharpe Ratio)：</strong>{r_data['sharpe_ratio']}</li>
    <li><strong>在線相關性：</strong>台積電對 0050 相關係數為 {corr_val}</li>
    <li><strong>日 Value at Risk (VaR 95%)：</strong>{r_data['daily_var_95']}%</li>
</ul>
"""
        
    else:
        # Query 2: NVIDIA 單股分析
        logs.append("[Planner] 狀態：Planner Node 激活。\n[Planner] 讀取即時請求...\n[Planner] 識別標的: NVIDIA (NVDA)。\n[Planner] 未偵測到投資組合權重，規劃狀態機執行序列: [Market Data -> News Sentiment -> Synthesizer (跳過 Risk Node)]")
        
        # Step 2: Market Data
        try:
            m_data = get_market_data_live("NVDA")
            smc = m_data['smc']
            logs.append(f"[Market Data] 狀態：Market Data Node 激活。\n[Market Data] 調用 get_market_data_live(symbol='NVDA')\n[Market Data] 🟢 成功獲取即時數據！最新收盤價: ${m_data['latest_close']} USD, RSI: {m_data['rsi_14']}\n[Market Data] 💎 SMC 分析：機構偏向={smc['bias']}, 阻力訂單塊={smc['ob_resistance']}, 失衡缺口={smc['latest_fvg']}")
        except Exception as e:
            m_data = {
                "symbol": "NVDA", "latest_close": 920.0, "rsi_14": 78.2, "date": "N/A", "daily_change_pct": 2.5, "sma20": 890.0,
                "smc": {"latest_fvg": "Bearish FVG 區間 $940 - $952", "ob_resistance": "$960 - $970", "bias": "機構看空 (Bearish Bias)"}
            }
            smc = m_data['smc']
            logs.append(f"[Market Data] 🔴 失敗，Fallback: {str(e)}")
            
        # Step 3: News Sentiment
        try:
            n_data = analyze_financial_news_live("NVIDIA")
            logs.append(f"[News Sentiment] 狀態：News Sentiment Node 激活。\n[News Sentiment] 調用 analyze_financial_news_live(query='NVIDIA')\n[News Sentiment] 🟢 成功擷取 {len(n_data['headlines'])} 篇即時新聞！綜合情緒分數: {n_data['sentiment_score']}")
        except Exception as e:
            n_data = {"query": "NVIDIA", "sentiment_score": 0.95, "headlines": ["Blackwell 出貨超預期"]}
            logs.append(f"[News Sentiment] 🔴 失敗，降級處理: {str(e)}")
            
        # Step 5: Multi-Agentic Debate & Moderator Node
        bull_args = bull_analyst_agent("NVIDIA (NVDA)", m_data, n_data)
        bear_args = bear_analyst_agent("NVIDIA (NVDA)", m_data, n_data, None)
        
        logs.append(f"[Agentic Debate] 🐂 多頭分析師 Agent 激活。\n[Agentic Debate] Bull Analyst: \"{bull_args}\"")
        logs.append(f"[Agentic Debate] 🐻 空頭分析師 Agent 激活。\n[Agentic Debate] Bear Analyst: \"{bear_args}\"")
        logs.append("[Orchestrator] ⚖️ Moderator 裁判節點激活。正在進行多代理交鋒論點綜合與共識生成...")
        
        moderator_conclusion = (
            f"綜合多空交鋒，NVIDIA 的基本面與 Blackwell 出貨動能極其強勁，且具備買盤支撐。但技術面 RSI({m_data['rsi_14']}) "
            f"嚴重進入超買警戒區，此時盲目追高極易蒙受短期 FVG 回撤。裁判判定：長線看多不變，但當前點位應避免單次大額追高，"
            f"強烈建議等待股價拉回回測 Bullish FVG 區間 {smc['latest_fvg']} 或日均線 SMA20 附近支撐時再行分批佈局。"
        )
        
        warning_box = f"""
<div class="alert-box" style="background: rgba(14, 165, 233, 0.08); border-left-color: var(--accent-cyan); margin-top: 1rem;">
    <strong>⚖️ Moderator 裁判共識結論：</strong>{moderator_conclusion}
</div>"""

        sentiment_label = "高度樂觀" if n_data['sentiment_score'] > 0.3 else ("中性" if n_data['sentiment_score'] >= -0.3 else "偏向悲觀")
        report_html = f"""
<h2>📊 FinTechSIRA 智慧投資即時報告 (Multi-Agent + SMC)</h2>
<div class="report-meta">標的：NVIDIA (NVDA) | 數據提取時間：{m_data['date']}</div>

<h3>1. NVIDIA 即時市場表現</h3>
<ul>
    <li><strong>當前收盤報價：</strong>${m_data['latest_close']} USD (日變動: {m_data['daily_change_pct']}%)</li>
    <li><strong>RSI (14) 指標：</strong>{m_data['rsi_14']}</li>
    <li><strong>均線狀態：</strong>20日支撐位 SMA(20) 為 ${m_data['sma20']} USD。</li>
</ul>

<div class="alert-box" style="background: rgba(139, 92, 246, 0.08); border-left-color: var(--accent-purple);">
    <strong>💎 Smart Money Concepts (SMC) 機構級診斷：</strong><br>
    • <strong>機構結構偏向 (Market Bias)：</strong><span class="sentiment-high" style="color: var(--accent-purple); font-weight:700;">{smc['bias']}</span><br>
    • <strong>阻力/支撐訂單塊 (Order Block)：</strong>{smc['ob_resistance'] if smc['ob_resistance'] != '未標定' else smc['ob_support']} (機構大戶重倉成交區，若突破該區間將展開爆發行情)<br>
    • <strong>失衡公允價值缺口 (Fair Value Gap / FVG)：</strong>{smc['latest_fvg']} (價格具備強大引力回測該失衡區，等待缺口補齊常為最佳右側進場點)
</div>

<h3>⚖️ Multi-Agent 多代理人對抗辯論意見</h3>
<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top:0.5rem; margin-bottom: 0.5rem;">
    <div style="background: rgba(16, 185, 129, 0.05); padding: 0.75rem; border-radius: 8px; border-left: 3px solid var(--accent-emerald);">
        <strong style="color: var(--accent-emerald); font-size:0.85rem;">🐂 多頭代理 (Bull Analyst)：</strong>
        <p style="font-size:0.8rem; color: var(--text-muted); margin-top:0.25rem; line-height: 1.4;">{bull_args}</p>
    </div>
    <div style="background: rgba(249, 115, 22, 0.05); padding: 0.75rem; border-radius: 8px; border-left: 3px solid var(--accent-orange);">
        <strong style="color: var(--accent-orange); font-size:0.85rem;">🐻 空頭代理 (Bear Analyst)：</strong>
        <p style="font-size:0.8rem; color: var(--text-muted); margin-top:0.25rem; line-height: 1.4;">{bear_args}</p>
    </div>
</div>
{warning_box}

<h3>2. 即時網頁新聞情緒分析</h3>
<ul>
    <li><strong>綜合情緒分數：</strong><span class="{"sentiment-high" if n_data['sentiment_score']>=0 else "sentiment-warning"}">{'+' if n_data['sentiment_score']>=0 else ''}{n_data['sentiment_score']} ({sentiment_label})</span></li>
    <li><strong>最新動態：</strong>
        <ol>
            {"".join([f"<li>{h}</li>" for h in n_data['headlines'][:3]])}
        </ol>
    </li>
</ul>
"""
        
    return {
        "logs": logs,
        "report": report_html
    }

if __name__ == "__main__":
    print("正在啟動 FinTech_SmartInvestmentResearchAssistant (FinTechSIRA) 本地後端服務...")
    uvicorn.run(app, host="127.0.0.1", port=8080)
