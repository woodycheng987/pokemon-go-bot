# Vision-Guided Multi-Device Desktop Automation System
### 基於深度學習物件辨識的桌面端多裝置視覺自動化測試與操作系統

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/Desktop%20UI-PySide6%20Qt6-41CD52?logo=qt&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20DirectML-005CED)
![Detector](https://img.shields.io/badge/Vision%20Model-D--FINE--S%20v5-FF6F00)
![Streaming](https://img.shields.io/badge/Capture-scrcpy%20H.264%20%2F%20ADB%20TCP-6C5CE7)
![Tests](https://img.shields.io/badge/Automated%20Tests-123%20Passed-2EA44F)
![Release](https://img.shields.io/badge/Release-v1.0.5%20Nuitka%20Lv.2-1F6FEB)

> **專案簡介**：一套面向 Android 多裝置（模擬器＋實體手機）的 **Windows 桌面端視覺自動化操作與測試系統**。系統結合輕量化深度學習物件偵測（**D-FINE-S ONNX**）、低延遲影像串流（**scrcpy H.264 / ADB TCP**）與有限狀態機（**FSM**），可在完全不搶佔宿主機滑鼠與視窗焦點的前提下，於背景同步執行即時場景判別、動態目標定位、自動化操作驗證與異常自癒。
>
> **壓測驗證場域**：為驗證演算法在極端非結構化介面下的強健性，本系統以全天候動態光影、密集粒子特效與高重疊 UI 元件之 3D 行動地圖互動應用（Pokémon GO）作為端到端實機測試環境。
>
> **最新執行檔下載**：獨立免安裝展示執行包（`v1.0.5`）請見本倉庫右側 [GitHub Releases](https://github.com/woodycheng987/pokemon-go-bot/releases/latest)（本倉庫僅收錄專案架構說明與封裝發行檔；開發原始碼、訓練管線與標註資料集依保護策略不公開）。

---

## 一、系統要解決的核心工程問題

傳統 UI 自動化框架（如固定座標腳本、XML View Hierarchy 抓取）在面對 **3D Canvas／遊戲引擎渲染畫面** 時會全面失效——畫面沒有 DOM／Accessibility 節點，且目標位置、縮放比例、光影天氣與彈出視窗皆隨時變動。本系統針對以下五大痛點設計完整解法：

1. **無 DOM 動態目標辨識**：以自訓輕量 DETR 系偵測器（D-FINE-S）取代脆弱的顏色／模板規則，並透過多實例共用單一 GPU 推論鎖，在多開情境下維持低顯存與 `< 7 ms` 延遲。
2. **高速狀態分類與抗覆蓋層干擾**：以純 CPU 幾何／HSV 特徵分類器（中位 `3.43 ms`）在每次推論前判別 10 種畫面狀態，並針對系統 Toast 橫幅、過場閃白與彈出視窗設計方向性防誤觸規則。
3. **跨裝置與實體手機零延遲串流**：整合 `scrcpy v5.0.1` + PyAV 解碼取代緩慢的 `adb screencap`，將實體手機擷取延遲降低逾 2,500 倍，並自動適配不同螢幕比例、瀏海與導覽列。
4. **多執行緒併發安全與多裝置同步編排**：建立跨裝置平行同步狀態機與嚴格的 Qt 背景工作生命週期管理，確保啟動可隨時取消、異常不死鎖、關窗不留孤兒連線。
5. **閉源端點部署與模型資產保護**：透過 AES-256-GCM 靜態加密模型容器＋記憶體內動態解密載入，搭配 Nuitka 原生 C 編譯與自動化安全稽核管線，零明文原始碼或權重落地。

---

## 二、系統架構

```mermaid
flowchart TD
    subgraph Devices["多裝置受控端（模擬器多開 / USB & 無線實體手機）"]
        D1["Android 實例 #1..N"]
    end

    subgraph IO["裝置通訊與擷取層"]
        ADB["ADB TCP 直連協定<br/>（多開去重 / 獨立埠隔離）"]
        SCR["scrcpy v5.0.1 H.264 串流<br/>（PyAV 30 FPS / ~1 ms）"]
        VP["SafeViewport 安全可視區<br/>（動態扣除瀏海與導覽列）"]
    end

    subgraph Vision["雙階段視覺辨識管線"]
        CLF["規則狀態分類器 StateClassifier<br/>（HSV + 幾何特徵 / 3.43 ms）"]
        ENG["共用 GPU 推論引擎 SharedONNXEngine<br/>（D-FINE-S DirectML / 6.38 ms / 執行緒鎖）"]
        POST["後處理與抗干擾過濾<br/>（同類 NMS / 分類別避讓 / SameObj 衝突保護 / 時空黑名單）"]
        BG["零重訓動態物件防護 BuddyGuard<br/>（RANSAC 場景位移估算 + 外觀特徵記憶庫）"]
    end

    subgraph Control["自動化決策與介面層"]
        FSM["有限狀態機 StateMachine<br/>（目標執行 / 彈窗脫困 / 凍結自癒 / 看門狗）"]
        SYNC["雙機平行同步編排器<br/>（重抓覆核 / 防過期確認 / 異常中止）"]
        UI["PySide6 多開控制台<br/>（即時疊圖預覽 / 全域熱鍵 / 安全關窗排隊）"]
    end

    D1 <--> ADB
    D1 --> SCR
    ADB --> VP
    SCR --> VP
    VP --> CLF
    CLF -->|主操作場景| ENG --> POST --> BG --> FSM
    CLF -->|彈窗 / 過場 / 異常狀態| FSM
    FSM -->|背景觸控 / 滑動注入| ADB
    FSM -->|原生觸控注入| SCR
    SYNC <--> ADB
    FSM <--> UI
    SYNC <--> UI
```

---

## 三、關鍵技術實作與量化成果

### 1. 深度學習偵測模型迭代與對照評測（YOLO11s → D-FINE-S v5）
為確保模型升級具備統計可信度，於兩台不同組態與場景密度的受控裝置上執行 **30 分鐘半程互換交叉實測（Counterbalanced Crossover A/B）**：

| 實測指標（各 30 分鐘交叉合計） | 基準模型（YOLO11s `v13`） | 正式上線模型（D-FINE-S `v5`） | 工程改善 |
|---|---:|---:|---|
| **有效命中率（Target Hit Rate）** | `69.32%` | **`79.02%`** | **`+9.70 pp`** |
| **任務吞吐效率** | `7.77 次/分` | **`8.11 次/分`**（單機峰值 `9.16 次/分`） | **`+4.4%`** |
| **空點率（No-Op Taps）** | `22.12%`（75 次） | **`14.43%`**（44 次） | **`-41%`** |
| **誤觸非目標率（Misclicks）** | `8.85%`（30 次） | **`6.56%`**（20 次） | **`-33%`**（干擾物誤觸 `12 → 1` 次） |
| **單次任務平均操作次數** | 修復前 `~2.7 次` | **`1.09 次`** | 消除無效重試 |
| **DirectML GPU 推論中位延遲** | `6.54 ms` | **`6.38 ms`**（CPU/GPU `100%` 一致） | 更高精度且更快 |

- **資料品質閉環**：系統於實機執行時自動留存誤觸與空點前影格（`negatives/` 與 `empty_review/`），經 100% 人工逐張原圖複核與困難樣本加權微調（累計 728 張高品質標註，杜絕盲目偽標註污染）。
- **零重訓後處理**：加入同類貪婪 NMS、分類別避讓門檻（針對高風險干擾類別獨立收緊）、跨類同物衝突保護（SameObj）與邊界外移選點策略，大幅壓低目標與干擾元件重疊時的誤觸率。

### 2. 低延遲狀態分類器與逐幀故障排查（`8.98 ms → 3.43 ms`）
- **單影格運算重用**：將同一影格內的空白畫面檢查與整張 HSV 轉換重用化，在離線 502 組輸出逐欄零差異的前提下，將狀態分類中位耗時從 `8.98 ms` 壓降至 **`3.43 ms`（-61.8%）**。
- **實戰逐幀排錯案例**：透過 55 秒逐幀狀態／座標追蹤，定位並根治兩項隱蔽的 UI 競態缺陷：
  - **系統底部 Toast 橫幅誤觸**：將圓形關閉鈕的外環檢測拆分為水平與垂直雙向純度檢核，拒絕橫向白底提示條偽裝成關閉鈕；並補入局部特徵識別讓提示條遮擋時仍可即時判別主畫面。
  - **純色過場閃白誤判**：加入區域與外圍上下文輪廓檢查，杜絕進場純白轉場幀或淺色選單背景誤觸互動流程，將實戰重計修正次數從 **`169` 次降至 `1` 次（-99%）**。

### 3. 零延遲影像串流與跨裝置適配
- **scrcpy H.264 零延遲串流**：內嵌 `scrcpy-server v5.0.1` 並以 PyAV `delay=0` 管線即時解碼，將實體手機截圖延遲從 `~3,213 ms` 縮減至 **`0.5–1.2 ms`（30 FPS）**，同時支援原生觸控注入與 UTF-8 剪貼簿文字貼上。
- **Android 11+ 無線 QR 配對與埠隔離**：實作 mDNS 自動探索與 QR Code 掃碼無線配對；偵測到本機舊版 ADB Server 時自動隔離至獨立連接埠，不影響其他背景自動化工具。
- **零重訓場景記憶防護（BuddyGuard）**：結合 RANSAC 場景平移估算與外觀特徵記憶庫，在無須重新訓練的前提下自動學習並跳過動態跟隨干擾物。

### 4. 多執行緒生命週期與自動化測試（`123 passed`）
- **雙機平行同步編排**：多組裝置平行執行同步流程，關鍵確認階段強制重新擷取雙端最新畫面並檢查停止旗標與保護規則，短暫暫停即令舊影格失效，確保零誤送操作。
- **安全啟停與關窗順序**：耗時的裝置連線與模型載入全數移入背景 `QThread`，停止旗標涵蓋初始化全生命週期；關閉視窗時自動鎖定介面並透過 Qt 計時器等待全部受管執行緒退出後才釋放連線與保存設定。
- **完整回歸測試**：涵蓋視覺分類、偵測後處理、狀態機轉換、同步流程、模型加解密與獨立 Qt 行程生命週期測試，共 **`123` 項 `pytest` 自動化測試全數通過**。

### 5. 生產級桌面封裝與安全保護（Lv.2 建置管線）
- **記憶體內解密推論**：部署模型以 **AES-256-GCM** 加密封裝為 `models/model.dat`，執行期於純記憶體解密並直接傳入 `ONNX Runtime`（支援 DirectML GPU 與 `--cpu` 相容雙模式），磁碟零明文權重落地。
- **白名單原生編譯與自動稽核**：建置腳本僅抽取純執行期白名單模組（徹底排除 PyTorch、Ultralytics、標註與訓練工具），以 **Nuitka** 編譯為單頁免安裝執行檔，並於每次產出自動執行：
  1. 15 張真實場景 CPU vs 記憶體解密 DirectML GPU 推論一致率檢核（**`178/178 = 100.0%`**）
  2. 安全稽核（零 `.py` / `.pt` / `.onnx` 與訓練模組殘留）
  3. DirectML GPU 與 CPU 雙模式啟動煙霧測試（驗證零磁碟日誌寫入與跨版本設定遷移）

---

## 四、技術棧（Tech Stack）

| 層級 | 核心技術 |
|---|---|
| **深度學習與電腦視覺** | D-FINE-S、YOLO11、ONNX Runtime（DirectML GPU / CPU）、OpenCV（HSV、形態學、模板比對、RANSAC） |
| **桌面介面與併發架構** | Python 3.12、PySide6（Qt6）、`QThread` / Signal-Slot 生命週期管理、即時覆蓋層預覽 |
| **裝置通訊與影像串流** | ADB TCP 協定、`scrcpy v5.0.1` + PyAV H.264 零延遲串流、mDNS / QR Code 無線配對 |
| **建置打包、安全與測試** | Nuitka 原生編譯、AES-256-GCM 加密（`cryptography`）、`pytest`（123 項回歸測試） |

---

## 五、快速啟動展示包（`v1.0.5`）

1. 前往本倉庫 [Releases](https://github.com/woodycheng987/pokemon-go-bot/releases/latest) 下載 **`PokemonGoBot_v1.0.5.zip`** 並完整解壓縮（保留 `models/` 與 `config/`）。
2. 準備已開啟 ADB 偵錯之 Android 模擬器（建議直向 `540×1080`、DPI `160`）或開啟 USB／無線偵錯的 Android 手機。
3. 雙擊 **`PokemonGoBot.exe`**（舊顯卡環境可改用 **`啟動(純CPU相容模式).bat`**），點擊 **`① 掃描並帶入裝置`** 即可連線預覽與啟動控制（`F9` 暫停/繼續、`F10` 停止；詳細操作說明見壓縮包內 `使用說明.txt`）。

---

## 六、發行檔案與雜湊驗證（`v1.0.5`）

| 檔案名稱 | 大小 | SHA-256 |
|---|---:|---|
| `PokemonGoBot_v1.0.5.zip` | `194.94 MB` | `df3671e51ffa6bce46a3300ffc58f351c67621d26f6178f4189e63b12c077059` |
| 內含加密模型 `models/model.dat` | `36.18 MB` | `99458d4083c97fcae0cf2236cd0b07dfe68119b6f2268ffb30c430c79bdd6d28` |
