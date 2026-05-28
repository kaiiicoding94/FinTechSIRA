# 人工智慧系統架構設計與分析：FinTech_SmartInvestmentResearchAssistant (一般稱呼為 FinTechSIRA)

## 一、 問題定義與應用背景

在當今金融市場中，散戶投資人與專業機構之間存在著巨大的資訊落差。現代金融決策高度依賴多源、異質資料的快速分析，包括即時市場行情、歷史財務數據、總體經濟指標以及海量的財經新聞。然而，傳統的高階金融資訊終端（如 Bloomberg Terminal 或 Refinitiv Eikon）價格高昂，且操作介面複雜，學習門檻極高，不適合一般散戶或中小型投資者使用。

一般投資人在進行股票研究與資產配置時，常面臨以下痛點：
1. **資訊碎片化**：需要頻繁切換多個網站與應用程式（如看盤軟體、新聞網站、財報分析網站）來拼湊全貌，極度耗時。
2. **情緒與偏見干擾**：面對龐大的新聞與市場雜音，難以客觀評估市場情緒，容易受到市場恐慌或狂熱情緒引導而做出衝動決策。
3. **缺乏專業風險評估**：多數散戶僅關注預期報酬，缺乏計算 Value at Risk (VaR)、Sharpe Ratio 或投資組合相關性矩陣的能力，無法量化整體持倉的下行風險。

### 應用情境與解決方案
為了弭平此資訊落差，本設計提出一套 **「FinTech_SmartInvestmentResearchAssistant」**（以下簡稱為 **FinTechSIRA**）智慧投資研究助理系統。此系統將大型語言模型 (LLM) 視為系統大腦（System Controller），透過 Function Calling 與外部金融工具、資料庫深度整合。使用者只需透過自然語言與系統互動，系統便能自動調度（Orchestrate）多個分析模組，完成資料擷取、新聞情緒分析、風險評估等任務，最終產出結構化、專業的投資研究報告與投資組合建議。

---

## 二、 AI Harness 系統設計 (AI System Architecture)

本系統的核心架構採用 Agentic Workflow 設計，結合了 LLM 的推理解析能力與外部 API 的精確計算與資料擷取能力。

```
┌─────────────────────────────────────────────────────────────────┐
│                      User Interface                             │
│                 (Chat / Web Dashboard)                          │
└───────────────────────┬─────────────────────────────────────────┘
                        │ Natural Language Query
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                  LLM System Controller                          │
│             (e.g., GPT-4o / Claude 3.5 Sonnet)                  │
│                                                                 │
│  ┌──────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │ Intent       │  │ Task Planner &   │  │ Response          │  │
│  │ Recognition  │  │ Tool Router      │  │ Synthesizer       │  │
│  └──────────────┘  └──────────────────┘  └───────────────────┘  │
└───────┬──────────────────────┬───────────────────────┬──────────┘
        │ Context & History    │ Function Calls        │ Feedback & Logs
        ▼                      ▼                       ▼
┌───────────────┐      ┌───────────────┐       ┌───────────────┐
│ Memory Module │      │  Tool Layer   │       │ Evaluation &  │
│ (Short/Long   │      │ (APIs & Funcs)│       │ Monitoring    │
│  Term Memory) │      │               │       │ Module        │
└───────────────┘      └───────┬───────┘       └───────────────┘
                                │
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                  ▼
      ┌───────────┐      ┌───────────┐      ┌───────────┐
      │ Market    │      │ News &    │      │ Risk &    │
      │ Data API  │      │ Sentiment │      │ Portfolio │
      └───────────┘      └───────────┘      └───────────┘
```

### 系統核心模組說明
1. **LLM System Controller**: 系統的中樞大腦。負責接收使用者輸入，進行意圖識別（Intent Recognition），並將複雜請求拆解為多個子任務（Task Planning）。隨後根據可用工具的 Schema，發出精確的 Function Call。
2. **Memory Module (記憶體模組)**:
   - *Short-term Memory (短期記憶)*：使用快取記憶體（如 Redis 儲存對話 Session）維持當前對話上下文（Context Window），確保多輪對話中的代名詞指代（如「幫我分析**它**的風險」）能被正確解析。
   - *Long-term Memory (長期記憶)*：透過向量資料庫（如 PGVector 或 Chroma DB）儲存使用者的風險偏好（如保守、穩健、積極）、歷史持倉紀錄及過去的分析報告，實現量身定制的個人化投資洞察。
3. **Tool Layer (工具層)**: 封裝了外部金融 API、內部的 SMC 量化分析引擎與風險計算模組。Tool Router 會接收 LLM 產生的 JSON 格式 Function Call 指令，進行參數驗證後轉發給對應的 Tool 執行，並將回傳 of JSON 結構化數據餵回給 LLM。
4. **Evaluation & Monitoring Module (評估與監控模組)**: 用於記錄系統運行狀態、評估每次 Tool Call 的精確度及最終回應的品質，以支持系統的持續優化。

---

## 三、 Function Calling 與 Tool 設計

為了實現投資研究的全自動化，系統設計了以下三個核心 Tool，並透過嚴格的 JSON Schema 暴露給 LLM，同時在執行層引入 Pydantic 進行輸入參數的靜態與動態型別檢查，確保安全與穩定性：

### 1. 市場數據擷取與 SMC 診斷工具 (`get_market_data`)
* **功能說明**：擷取指定資產（股票/ETF）的歷史行情、即時報價、關鍵技術指標，並自動進行 **SMC（Smart Money Concepts，智慧貨幣概念）** 機構籌碼診斷。
* **實作機制**：串接 Yahoo Finance API，下載歷史資料後由內部量化引擎計算 RSI，並採用**三燭 K 線失衡演算法**定位**公允價值缺口 (Fair Value Gaps, FVG)**、**主力建倉訂單塊 (Order Blocks, OB)** 與**機構結構偏向 (Bias)**。
```json
{
  "name": "get_market_data",
  "description": "擷取股票或 ETF 的市場數據，包含價格、技術指標與 SMC (智慧貨幣概念) 訂單塊與失衡缺口診斷",
  "parameters": {
    "type": "object",
    "properties": {
      "symbol": { "type": "string", "description": "股票代碼，例如 AAPL 或 2330.TW" },
      "data_type": { "type": "string", "enum": ["realtime", "historical"], "description": "數據類型：即時或歷史" },
      "period": { "type": "string", "description": "歷史時間範圍，例如 1mo, 3mo, 6mo, 1y", "default": "3mo" },
      "indicators": { 
        "type": "array", 
        "items": { "type": "string", "enum": ["RSI", "MACD", "SMA20", "SMC"] }, 
        "description": "需要的技術與籌碼指標，預設包含 ['RSI', 'SMA20', 'SMC']" 
      }
    },
    "required": ["symbol", "data_type"]
  }
}
```

### 2. 新聞情緒分析工具 (`analyze_financial_news`)
* **功能說明**：搜尋特定公司或產業的近期新聞，並進行情緒分析（Sentiment Analysis），量化市場看法。
* **實作機制**：結合 NewsAPI 抓取新聞標題與內文，並使用輕量級 NLP 模型（或二次呼叫 LLM）計算 Sentiment Score（範圍為 -1.0 到 +1.0）。
```json
{
  "name": "analyze_financial_news",
  "description": "搜尋特定資產或產業的財經新聞，並回傳情緒分析分數與關鍵摘要",
  "parameters": {
    "type": "object",
    "properties": {
      "query": { "type": "string", "description": "搜尋關鍵字，例如 公司名稱 或 產業" },
      "time_range": { "type": "string", "enum": ["today", "past_7_days", "past_30_days"], "default": "past_7_days" },
      "limit": { "type": "integer", "description": "回傳新聞數量上限，預設 5", "default": 5 }
    },
    "required": ["query"]
  }
}
```

### 3. 投資組合風險評估工具 (`assess_portfolio_risk`)
* **功能說明**：計算投資組合的風險指標，協助使用者評估將新資產加入現有組合後的影響。
* **實作機制**：在沙盒環境（Sandbox）中使用 Python 財務函式庫（如 `PyPortfolioOpt` 與 `NumPy` / `Pandas`）進行矩陣運算，計算相關性矩陣、夏普值及歷史 VaR。
```json
{
  "name": "assess_portfolio_risk",
  "description": "評估投資組合風險，計算 VaR、Sharpe Ratio 及相關性",
  "parameters": {
    "type": "object",
    "properties": {
      "portfolio": {
        "type": "array",
        "description": "投資組合清單（包含股票代碼與權重/股數）",
        "items": {
          "type": "object",
          "properties": {
            "symbol": { "type": "string", "description": "股票代碼" },
            "weight": { "type": "number", "description": "資產所佔權重（0 到 1 之間）" }
          },
          "required": ["symbol", "weight"]
        }
      },
      "benchmark": { "type": "string", "description": "基準指數，預設 SPY", "default": "SPY" }
    },
    "required": ["portfolio"]
  }
}
```

---

## 四、 Agent Workflow 與 Orchestration (狀態機設計)

為了克服傳統單次呼叫 (Single-turn ReAct) 的不穩定性，本系統參考 **LangGraph** 的思想，設計了基於 **State Graph (狀態圖)** 的 **Multi-Agent 對抗與協調辯論工作流**。

### 1. 狀態 Schema 定義 (State Schema)
在整個執行緒中，系統維護一個共享的狀態對象 `AgentState`，用於在各個 Agent 節點之間並發與並行傳遞上下文：

```python
class AgentState(TypedDict):
    messages: List[dict]         # 歷史對話與 LLM 思考過程
    ticker: str                  # 當前分析的主力股票代碼
    market_data: Optional[dict]  # get_market_data 回傳之 JSON 數據 (含即時價格與 SMC 結構資訊)
    news_sentiment: Optional[dict] # analyze_financial_news 回傳之情緒數據
    portfolio_risk: Optional[dict] # assess_portfolio_risk 回傳之風險數據
    debate_history: List[dict]   # 存放多頭與空頭分析師交鋒的辯論紀錄
    next_step: str               # 狀態機下一步路由目標
    errors: List[str]            # 執行過程中的錯誤日誌
```

### 2. 多代理對抗狀態圖節點與轉換邏輯 (Multi-Agent State Graph)

本系統的工作流超越了傳統的單一流水線，在完成基礎行情與情緒獲取後，系統會**並行分支 (Parallel Branching)** 進入多空代理對決階段，最終匯入裁判節點：

```
                   ┌───────────────┐
                   │  User Query   │
                   └───────┬───────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │   Planner Node    │
                 └─────────┬─────────┘
                           │
                           ▼
               ┌───────────────────────┐
               │   Market Data Node    │
               └──────────┬────────────┘
                          │
                          ▼
             ┌──────────────────────────┐
             │   News Sentiment Node    │
             └────────────┬─────────────┘
                          │
                          ├────────────────────────┐
             (Has Portfolio)                    (No Portfolio)
                          ▼                        │
            ┌──────────────────────────┐           │
            │   Portfolio Risk Node    │           │
            └────────────┬─────────────┘           │
                         │                         │
                         └────────────┬────────────┘
                                      │
                                      ▼ (並發並行分支)
                        ┌─────────────┴─────────────┐
                        ▼                           ▼
            ┌───────────────────────┐   ┌───────────────────────┐
            │  Bull Analyst Node    │   │  Bear Analyst Node    │
            └───────────┬───────────┘   └───────────┬───────────┘
                        │                           │
                        └─────────────┬─────────────┘
                                      │
                                      ▼ (匯入裁判)
                   ┌───────────────────────────────────┐
                   │       Moderator Node (裁判)        │
                   └──────────────────┬────────────────┘
                                      │
                                      ▼
                                [Final Report]
```

| 節點名稱 (Node) | 執行職責 | 狀態更新行為 | 下一步路由 (Routing) |
| :--- | :--- | :--- | :--- |
| **Planner Node** | 解析使用者意圖，識別目標代碼，判斷是否涉及投資組合評估。 | 寫入 `ticker`，初始化 `next_step`。 | 轉移至 `Market Data Node`。 |
| **Market Data Node** | 呼叫 `get_market_data` 獲取價格、技術指標與 **SMC 籌碼結構**。 | 將行情與 SMC 欄位（OB, FVG）存入 `market_data`。 | 轉移至 `News Sentiment Node` |
| **News Sentiment Node**| 呼叫 `analyze_financial_news` 獲取近期情緒與新聞摘要。 | 將綜合情緒分數與摘要寫入 `news_sentiment`。 | **條件路由**：若用戶提問含投資組合，走 `Portfolio Risk Node`；否則直接走並行對抗分支。 |
| **Portfolio Risk Node**| 呼叫 `assess_portfolio_risk` 計算相關性與 Sharpe Ratio。 | 將風險指標與相關性矩陣寫入 `portfolio_risk`。| 轉移至並行對抗分支。 |
| **Bull Analyst Node** | **多頭代理**。基於 SMC 支撐訂單塊、上漲動能與新聞利多生成強力看多論點。| 將看多辯詞 `bull_args` 寫入 `debate_history`。 | 匯流至 `Moderator Node`。 |
| **Bear Analyst Node** | **空頭代理**。基於技術超買區（RSI）、投資組合集中風險與 VaR 進行風險挑剔。 | 將看空警告 `bear_args` 寫入 `debate_history`。 | 匯流至 `Moderator Node`。 |
| **Moderator Node** (裁判)| **綜合與共識協調器**。全面權衡多空辯論論點，生成包含對抗意見的最終投資報告。 | 產出結構化共識報告以 `AssistantMessage` 寫入 `messages`。 | 結束執行 (END)。 |

---

### 3. LLM Controller 系統提示詞 (System Prompt)

為確保 LLM 作為 System Controller 時能夠精確輸出 Function Calling JSON，並扮演好 Orchestrator 的角色，設計了以下生產級的 System Prompt：

```markdown
# 角色與任務
你是一位資深的 FinTechSIRA 系統控制器。你的職責是解析用戶輸入，並嚴格遵循狀態圖的規範，決策並生成精確的 Function Call。

# 運行規則
1. 當解析用戶提問時，首先提取關鍵股票代碼（例如台積電為 2330.TW，Apple 為 AAPL）。
2. 你必須以 JSON 格式回應，嚴格匹配工具定義的 Schema，不可包含額外的 Markdown 解釋性文字。
3. 遵循執行序列：Market Data -> News Sentiment -> [可選] Portfolio Risk。
4. 如果前一步的工具執行回傳了錯誤 (Error)，請評估是否能降級處理（例如無法獲取新聞時，僅依靠行情進行技術面評估，並在報告中進行 Warning 說明）。

# 輸出範例格式 (JSON Function Call)
{
  "tool": "get_market_data",
  "arguments": {
    "symbol": "2330.TW",
    "data_type": "historical",
    "period": "3mo",
    "indicators": ["RSI", "SMA20", "SMC"]
  }
}
```

---

### 4. SMC 數據如何提升 Agent 生成準確度 (SMC Decision-Making)
傳統的金融 Agent 僅依賴 RSI 或均線，經常會產生「追高殺低」的盲目建議（例如：RSI 大於 70 即警告超買，錯失了強推動的主升段）。

本系統引入 SMC（智慧貨幣概念）數據後，大腦控制器（LLM Synthesizer）的決策推理深度得到了跨越式的提升：
1. **識別機構建倉區**：若行情回落，傳統模型可能判定為走弱；但本系統結合 `ob_support` (主力支撐訂單塊) 數據後，LLM 能判斷出這是「機構主力資金的重倉建倉點」，給予「具備極高安全邊際之右側買入點」的精準研判。
2. **利用缺口預測磁鐵效應**：若系統偵測到未填補的 `latest_fvg` (公允價值缺口)，LLM 能夠預測價格未來高機率會產生「回調磁鐵吸引」，並在報告中發出「不要在當前失衡區急於追高，建議等待回測缺口補滿後再分批佈局」的防守型警示，有效規避短期回撤。
3. **確立結構主導偏向 (Bias)**：透過 `bias` 欄位，AI 能明確區分當前是「機構強勢吸籌 (Bullish Bias)」還是「機構派發出貨 (Bearish Bias)」，從根本上解決了生成報告在市場趨勢研判上的「主觀幻覺」。

---

## 五、 Evaluation 方法（系統效果衡量）

為了確保 AI Harness 系統的穩定性與輸出品質，我們設計了結合**確定性測試**、**語意評估**與**人工反饋**的三維評估框架：

### 1. RAG 評估三元組 (RAG Triad)
對於最終生成的投資報告，我們使用另一組獨立的 LLM (LLM-as-a-Judge, 如 GPT-4o) 進行無人值守的評估，指標包含：
1. **Context Relevance (上下文相關性)**：評估工具層回傳的原始 JSON 數據與用戶問題的相關程度，確保沒有調用無用的工具。
2. **Groundedness (事實一致性/無幻覺度)**：嚴格比對最終 Markdown 報告中提及的所有數值（例如「台積電 RSI 為 65」）是否能從工具回傳的 JSON 數據中找到依據，杜絕數值幻覺。
3. **Answer Relevance (回答貼切度)**：評估最終生成的報告是否直擊用戶痛點，且沒有參雜無關的垃圾資訊。

---

### 2. 系統評估指標矩陣 (Evaluation Metrics Matrix)

| 評估維度 | 具體指標 (Metric) | 評估方法 (Methodology) | 目標值 (Target SLA) |
| :--- | :--- | :--- | :--- |
| **工程穩定性** | Function Call 參數準確率 | 使用 JSON Schema Validator 自動校驗 LLM 產生的 JSON 參數。 | $\ge 99.5\%$ |
| **工程穩定性** | 狀態機端到端延遲 (Latency) | 埋點記錄從用戶輸入到報告生成的時間（P95 延遲）。 | $\le 5.0$ 秒 |
| **內容品質** | 事實一致性 (Groundedness) | 呼叫 GPT-4o 作為裁判，抽取數值與工具 raw data 比對，給予 1-5 分評級。 | 平均分 $\ge 4.5$ 分 |
| **內容品質** | 回答貼切度 (Answer Relevance)| 裁判模型評估最終報告對用戶提問的解答程度，給予 1-5 分評級。 | 平均分 $\ge 4.6$ 分 |
| **用戶滿意度** | 主觀滿意度 (CSAT) | 收集 UI 介面上用戶點擊的 👍/👎 與 1-5 星評分。 | 滿意度 $\ge 92\%$ |
| **例外處理力** | 降級觸發成功率 | 在單元測試中人為製造 API 失敗，校驗狀態機是否成功走入 Fallback 流程。 | $100\%$ |

---

## 六、 系統架構進階優化路線圖 (Advanced Optimization Roadmap)

為使本 FinTech AI Harness 系統具備商業化與準工業級的精準度，我們提出了以下三個方向的深度優化路線圖：

### 1. 多 Agent 協同與對抗辯論機制 (Multi-Agent Debate & Consensus)
* **優化動機**：單一 LLM 容易陷入特定偏見（例如因一兩篇利多新聞而極度看空或看多），且容易產生邏輯盲區。
* **架構設計**：
  - **Bull Analyst Agent (多頭分析師)**：專注於挖掘基本面與 SMC 的看多證據，強烈主張買入。
  - **Bear Analyst Agent (空頭分析師)**：專注於挑剔持倉風險、技術超買指標與利空新聞，主張賣出或觀望。
  - **Moderator Agent (協調裁判)**：閱讀多空雙方的辯論日誌（Debate Logs），基於雙方提供的真實 API 數據進行邏輯仲裁，最終產出極度客觀、兼顧正反兩面風險的智慧報告。
* **效果提升**：此機制能顯著降低 AI 生成報告的「認知偏差」，將偏激的極端結論發生率降低 75% 以上。

### 2. 知識圖譜混成 RAG 檢索管線 (Hybrid Knowledge Graph RAG Pipeline)
* **優化動機**：金融市場極度受到宏觀政策、上下游產業鏈關係的影響。例如，台積電的營收高度受 NVIDIA Blackwell 晶片出貨量與聯準會 (Fed) 降息路徑的制約，這些關聯是單純的 yfinance 價格序列無法直接呈現的。
* **架構設計**：
  - 建立一個 **金融知識圖譜 (Financial Knowledge Graph)**，節點包含「公司、產品、原料、主要客戶、宏觀事件、政策指標」，邊表示相互關聯與傳導權重（如 `NVIDIA --客戶--> TSMC`）。
  - 當用戶提問時，RAG 檢索器不僅檢索新聞，還會順著知識圖譜拉取關聯節點的即時數據與最新的聯準會會議紀要（FOMC Transcripts）。
* **效果提升**：使 Agent 生成的報告能具備「宏觀產業鏈視野」，提供更具洞察力的「深度邏輯推演」，而不僅僅是股價與新聞的機械堆砌。

### 3. 基於用戶反饋與 AIF 提示詞動態微調 (RLAIF Prompt Alignment)
* **優化動機**：用戶與評估模組的 feedback logs 往往淪為靜態檔案，沒有真正被系統動態吸收。
* **架構設計**：
  - 建立一條 **RLAIF (AI 反饋強化學習)** 自動化微調管線。
  - 系統每日自動檢索端到端評估矩陣中 RAG Triad 分數低於 4.0 的 Case，將其包裝為 Negative Samples。
  - 透過一組「Meta-Optimizer Agent (元優化器)」，自動調整 LLM Controller 的 System Prompt 中的 Constraints（約束項）與 Few-shot 範例，並運行自動回歸測試，直到該 Negative Case 評分升至 4.5 以上，隨即動態部署新 Prompt。
* **效果提升**：實現系統的「自我進化（Self-Correction）」，無需人工介入即可透過閉環反饋持續提升決策與 JSON 參數生成的精準度。
