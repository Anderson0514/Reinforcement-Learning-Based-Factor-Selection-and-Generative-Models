# 量化研究作品集｜張家榕

國立中央大學財務金融研究所，具經濟學背景。研究方向為量化交易、機器學習、時間序列與金融計量。曾參與 WorldQuant 團體競賽並獲第三名，以及 TMBA 量化交易活動。

本作品集以可執行的公開示範呈現研究流程，並不包含完整私人研究系統。展示案例經 AI 協助整理；所有結果均來自合成資料，不是台灣市場實證或真實交易績效。

| 建議閱讀順序 | 作品 | 主要展示 |
|---|---|---|
| 1 | [三模式回測](03-quantitative-backtesting/) | Panel／single entity／single series、交易成本與樣本外驗證 |
| 2 | [時間序列](02-time-series-analysis/) | ARIMA、ADF／KPSS、模型選擇與殘差診斷 |
| 3 | [機器學習因子研究](05-ml-factor-research/) | IPCA、PCA、Ridge 與 XGBoost |
| 4 | [智慧研究方法](06-intelligent-quant-research/) | 獨立 REINFORCE、馬可夫鏈與 CVaR 示範 |
| 5 | [金融 NLP](04-financial-nlp/) | TF-IDF 情緒分類、可選 BERT 推論介面 |
| 6 | [金融資料工程](01-financial-data-engineering/) | 時點一致資料、修訂資料與頻率轉換 |

執行：`python -m pip install -r requirements.txt`、`python run_all.py`、`python run_all.py --tests`。詳細使用方式、限制與數學方法見各資料夾 README 和 `docs/methods.md`。

原始研究的核心方法、完整整合系統與專有資料未公開。本作品集不提供交易建議，也不代表實盤績效。
