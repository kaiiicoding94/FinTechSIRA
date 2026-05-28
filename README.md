# DRL HW4: AI Harness Systems Design and Analysis

本專案為 HW4 的繳交成果，主題為 **「FinTech_SmartInvestmentResearchAssistant」**（以下簡稱為 **FinTechSIRA**）智慧投資研究助理系統。專案展示了如何使用 LLM 作為 System Controller，結合 Function Calling 與多步驟 Workflow，打造一套自動化的投資分析系統。

本專案不僅包含系統設計報告與資訊圖表，更進一步實作了 **「可實際運行的 Python FastAPI 後端原型」**，可即時爬取實際市場數據並進行資產風險計算！

---

## 目錄結構
- `report.md`: 系統設計與分析書面報告（包含問題定義、架構、Tool 設計、LangGraph 狀態圖、LLM System Prompt 及三維評估方法）。
- `backend.py`: 基於 FastAPI 實作的實體後端伺服器（內含 yfinance 即時行情、NumPy/Pandas 相關性與 VaR 風險計算、Google News RSS 情緒分析等三個核心工具）。
- `infographic/`: 互動式視覺化資訊圖表資料夾。
  - `index.html`: 資訊圖表主頁面（預設為離線展示模式，可一鍵切換連線至後端獲取真實即時數據）。
  - `style.css`: 資訊圖表樣式與動態效果設計。
- `log.md`: 記錄與 AI 協作設計此系統的互動過程、核心技術權衡（Trade-offs）與 Debugging 實務紀錄。

---

## 如何運行實體即時數據後端 (Live Prototype)

為了體驗本系統如何即時抓取並分析真實數據，請遵循以下步驟運行後端：

### 1. 安裝 Python 依賴套件
在專案根目錄下，開啟終端機並執行以下指令安裝所需庫：
```bash
pip install fastapi uvicorn yfinance pandas numpy
```

### 2. 啟動 FastAPI 後端服務
在終端機中運行 `backend.py` 啟動本地 API 服務：
```bash
python backend.py
```
啟動成功後，後端服務會聆聽於 `http://127.0.0.1:8080`。您可訪問 `http://127.0.0.1:8080/docs` 查看 Swagger 自動生成的 API 文件。

### 3. 開啟網頁並啟用「即時數據模式」
- 用瀏覽器（推薦使用 Chrome / Edge）開啟 `infographic/index.html`。
- 網頁會自動偵測本地後端狀態。檢測到開機後，右上角會自動亮起綠燈 `🟢 已連線：真實即時數據模式`。
- 如果沒有自動連線，您可以手動將標頭處的 **「即時數據模式」** 開關切換為 ON。
- 切換後，點擊 **「開始模擬 (Simulate)」**，即可看見狀態機即時調用您的 Python Tool 鏈，終端機動態流出真實的日誌（含最新日期與行情），並在畫面上渲染出最新、真實的台積電與 NVIDIA 投資報告！
