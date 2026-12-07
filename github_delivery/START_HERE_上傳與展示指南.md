# GitHub 上傳與展示指南（私人文件，不要上傳）

## 1. 建議結構

本次採一個公開 Repository `quant-research-portfolio`，內含六個可獨立執行的研究專案。這是面試時間有限時的安排，比六個空洞或未整理的獨立 repo 更容易集中展示。未來要拆成六個 repo，可複製各子資料夾並補上授權與來源聲明；目前相對連結指向總 repo，拆分時需修改。

- GitHub 個人主頁：可選用 `PROFILE_README.md`，建立同 GitHub 使用者名稱的公開 repo，將其改名為 README.md 並修改連結。
- 對外只上傳 `quant-research-portfolio/` 的**內部所有檔案**（含 `.gitignore`、`.github/`）。不要將這份指南或私人來源檔一併上傳。
- 建立新的 repo，不沿用私人研究 Git 歷史。先設 Private 檢查，再切換 Public。保留原私人 repo 不動。

## 2. 上傳前必做

1. 確認姓名、學籍與 WorldQuant/TMBA 經歷；未將 TMBA 寫為 mentor。沒有假定英文姓名、聯絡方式或 GitHub 帳號。
2. 對所有檔案執行人工審查，特別是 `02-time-series-analysis/src/time_series_workflow.py`（既有完整通用程式）是否含自己不想披露的方法；不願公開就刪除此檔及 README 對應段落。確認論文、合作者、授權與競賽規範。若尚未取得權利，暫不公開。
3. `NOTICE.md` 目前未選擇開源授權；不要在建 repo 時自動選 MIT。公開不代表完全禁止他人複製或 fork；先決定能接受的公開範圍。此處沒有替你授予授權。
4. 確認沒有任何 API key、個人路徑、授權資料、私人參數、舊 commit 或模型權重。`.gitignore` 只能排除符合規則的新檔，不能撤回已公開的內容。
5. 在自己的電腦依 README 執行完整基礎測試；可選依賴安裝後再驗證 extended workflow、CVXPY、BERT（本次沒有驗證）。確認你能解釋每個公開程式段落。公開展示碼經 AI 協助準備，不應說全部都是你獨立原創。

## 3. GitHub 網頁上傳法

1. 登入 https://github.com/new ，建立 `quant-research-portfolio`，先選 Private，不額外初始化 README/License。
2. 進入 repository → uploading an existing file（或 Add file → Upload files），將公開資料夾內的檔案與目錄上傳。請確認隱藏檔與目錄有保留；若介面漏掉，建議改用 Git 指令。
3. Commit changes 後檢查根 README 是否顯示，所有相對連結、圖表、Actions 是否正常。
4. 檢查完畢再從 Settings → General → Danger Zone → Change repository visibility 變更為 Public（介面文字可能隨版本改變）。不要誤操作原始私人研究 repo。
5. 個人頁面將此 repo 設為 pinned，描述填 `Reproducible quantitative research demonstrations: backtesting, econometrics, ML, NLP and risk.`，Topics 建議 `quantitative-finance`, `backtesting`, `time-series`, `machine-learning`, `ipca`, `xgboost`, `risk-management`, `python`。

## 4. Git 指令法（Windows PowerShell / Git Bash）

在解壓後公開資料夾內執行，將 `<YOUR_GITHUB_USERNAME>` 換成帳號（不要保留尖括號）。先建立空的私人 GitHub repo。

```bash
git init
git add .
git status --short
git diff --cached --stat
git commit -m "Add reproducible quantitative research portfolio"
git branch -M main
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/quant-research-portfolio.git
git push -u origin main
```

`git status` 必須在 commit 前檢查，確保不含任何私人內容。Git 認證使用 GitHub 正規登入流程，不要將 token 放進 repo。

## 5. 面試展示節奏（約 3–5 分鐘）

- 0:00–0:30：根 README。介紹研究方向，說明選擇性公開，這六個是可重現公開示範而不是完整研究系統。
- 0:30–1:40：03 回測。打開 `src/backtest.py`、`tests/test_backtest.py`、`results/metrics.csv`。解釋 t 決策、t+1 同價別進場、t+2 出場；驗證方向固定、成本與權重漂移；single series 不虛構可交易報酬。
- 1:40–2:30：02 時間序列。展示 validation 選模、test 逐期預測、殘差診斷及模型未勝過 naive 的結果，說明不以 test 反向選模。
- 2:30–3:30：05 IPCA 與 ML。展示 IPCA 標準 ALS 推導、潛在因子與預測的差異、PCA 與 Ridge/XGBoost 對照。強調合成目標內建非線性，不是實證 Alpha。
- 3:30–4:30：06 RL/Markov/CVaR。用三個基礎範例說明方法的研究動機，明確說不是完整 RL 因子生成或動態政策系統。核心研究可面談原理但不交出原碼。
- 其他：01/04 作為資料工程與非結構化資料補充。原始爬蟲及 BERT 檔未取得，勿把此版說成原本作品或宣稱已跑 BERT 成果。

## 6. 面試可以誠實使用的描述

「這個 GitHub 是我研究方向的公開展示版本。我把資料處理、時間序列、因子研究、風險與回測各自拆成可以重現的案例；部分使用既有研究通用程式，其餘是經 AI 協助整理的獨立示範。真正的研究系統涉及仍在進行中的研究，因此核心演算法與完整整合暫不公開。這裡的合成結果主要用來驗證程式流程，而非宣稱有可交易 Alpha。」

## 7. 來源與公開決策（私人）

找到並檢視結構的既有原始檔：`time_series_workflow(1).py`、`回測與因子有效性評估_三模式通用完整程式 (1).py`、`共同資料清理主程式_三模式通用修正版(2).py`、`IPCA特徵分群與風險方向篩選_三模式通用修正版_v4(2).py`、`XGBoost_SHAP非線性候選_三模式通用修正版(1).py`、`RL因子公式生成_v4.2_subtree_target_三模式通用完整合併版_補回原附註.py`、`動態馬可夫鏈_市場狀態控制(2)(1).py`、`CVXPY_權重最佳化(4).py`。這些檔案未被完整逐行審核，不保證是你手上最後版本。

公開區只有一份既有完整通用時間序列程式及回測的四個通用函數摘錄。其他展示程式均為新建通用方法範例，非直接移植私人研究。沒有加入 TEJ 原始資料、論文未發表 PDF 或完整核心研究。原始 Cnyes／TAIFEX 爬蟲與 BERT 未找到；有原始檔時再做合規、保密及程式品質審查後替換展示內容。

## 8. 後續補強

若要以真實研究增加可信度，優先補充一份可合法公開、已完成樣本外驗證的成果（公開資料、基礎訊號、固定規則），以相同時間切分、成本與負面結果說明限制。不要直接將私人績效、持有期、最優參數、核心公式公開。用自己的面試說明補足 AI 協助製作的展示版，並保留所有原私人檔案。
