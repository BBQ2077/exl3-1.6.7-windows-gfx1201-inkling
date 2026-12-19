# EXL3 1.6.7 Runtime for AMD RX 9070（gfx1201）— 原生 Windows，含 Inkling 2 Mini

在 **原生 Windows** 上用 AMD RX 9070 系列顯卡跑 [ExLlamaV3](https://github.com/turboderp-org/exllamav3)（EXL3 量化模型）的免安裝執行環境。不需要 WSL、Linux、Visual Studio、ROCm／HIP SDK，也不用自己編譯：解壓縮後就能用。

- 內附 CPython 3.12.0、PyTorch `2.13.0+rocm10.1.0`（AMD TheRock）、Triton Windows `3.7.1.post27`、ROCm 10.1 執行庫。
- ExLlamaV3 dev（1.6.7，含 Inkling 2 循環架構與 MTP）的 C++／HIP 擴充已針對 `gfx1201` 預先編譯（`native/exllamav3_ext.pyd`）。
- Qwen4-35B-A3B（`Qwen4MoeForConditionalGeneration`）可載入；MoE 專家可放 CPU（`-mcl`／`-mcs`），16 GB 卡跑 3.65bpw、Context 98K、MTP：生成約 55 tok/s、填充約 550 tok/s。
- Muse-Glimmer-1.5-30B（EXL3）＋ v1.5 assistant DFlash2 草稿可載入；視覺塔可放 RAM（`--vision ram`），3.0bpw、Context 98K Q4 KV：SVG／數學題生成約 55 tok/s。
- `server.py`：OpenAI 相容 API 伺服器，附 llama.cpp 網頁介面，支援思考模式、工具呼叫、DFlash2 投機解碼、多輪前文快取、看圖。
- 推薦搭配 **[GGUFRun](https://github.com/BBQ2077/GGUFRun)** 使用：在圖形介面選模型、調參數、一鍵啟動。
- 可同時處理多個請求（`--parallel` 1～8，預設 2）：每一路有自己的串流、可各自取消，主模型與草稿各只載一份。
- 加速與快取：RDNA4 多列 GEMV 快路徑（一次 8～64 列）、DFlash2 拒絕取樣、前文快取可放系統 RAM 與 SSD。

## 適用顯卡

ExLlamaV3 的 HIP 核心是針對 `gfx1201` 預先編譯的。啟動時偵測到其他架構只會印出 `WARNING`，照常往下跑，能不能用以實際載入結果為準：

| 顯卡 | 架構 | 狀態 |
|---|---|---|
| Radeon RX 9070 XT／RX 9070／RX 9070 GRE | gfx1201 | ✅（實測：RX 9070 16 GB） |
| Radeon AI PRO R9700（32 GB） | gfx1201 | ✅ |
| Radeon RX 9060 XT／RX 9060 | gfx1200 | 未測試 |
| RX 7000 系列（gfx110x） | gfx110x | 未測試 |

同為 gfx1201 的不同品牌板卡（華碩、技嘉、撼訊…）都能用，不需要重新編譯。

## 系統需求

- Windows 10／11 64 位元。
- AMD Adrenalin 顯示卡驅動：使用近期版本（實測驅動 `32.0.32015.2008`）。runtime 只用系統裝好的驅動，其他 ROCm 元件都自帶。
- 系統 RAM：建議 32 GB（多輪快取預設用 4 GB RAM；視覺塔放 RAM 時另外佔一點）。
- 多路同時生成時，`-cs` 是**每一路**的 context，總 KV 容量＝路數 × `-cs`（例：8 路 × 8192 ＝ 131072 token）。
  顯存不夠時先降 `-cs` 或路數；模型權重仍然只有一份。
- 硬碟：runtime 解壓後約 2.5 GB；Qwen3.8-27B 3.0bpw 模型約 12 GB＋草稿 0.9 GB。

## 下載與安裝

到本倉庫的 **[Releases](../../releases)** 下載兩個檔案，**解壓到同一個資料夾**：

| 檔案 | 內容 | 大小 | 什麼時候要重新下載 |
|---|---|---|---|
| `EXL3-1.6.7-gfx1201-inkling-A-python-*.zip` | 基礎環境：`python/`（Python、PyTorch、ROCm、Triton） | 約 0.9 GB | 很少；只有 PyTorch／ROCm 升級時 |
| `EXL3-1.6.7-gfx1201-inkling-B-app-*.zip` | 程式本體：ExLlamaV3、預編譯核心、`server.py`、網頁介面、測試 | 約 30 MB | 每次更新 |

更新時通常只要下載新的 B 包覆蓋舊檔；Release 說明會註明要搭配哪一版 A 包。
目前最新的是 B 包 `v2026.12.19b`，搭配 A 包 `v2026.11.30`。

B 包的內容和本倉庫的檔案相同，所以也可以直接 `git clone` 本倉庫代替 B 包，再把 A 包解壓進 clone 下來的資料夾（`python/` 已列在 `.gitignore`）；之後用 `git pull` 更新。

解壓後在資料夾內執行 `verify.cmd` 檢查：

```bat
verify.cmd
```

看到 `RUNTIME_FILES_VERIFIED`（檔案完整）和 `PRECOMPILED_RUNTIME AMD Radeon RX 9070 ...`（GPU 可用）就是好了。第一次執行 Triton 會建立 GPU 快取，稍慢是正常的。

## 推薦：搭配 GGUFRun 使用

[GGUFRun](https://github.com/BBQ2077/GGUFRun) 是 Windows 本機 LLM 控制台，會自動偵測這份 runtime，選到 EXL3 模型時改用它啟動。資料夾這樣放：

```text
GGUFRun/
  gguf-ui.py、start-ui.bat …
  RUNTIMES/
    exl3-gfx1201-inkling/                 ← A 包＋B 包解壓到這裡
  LLM-MODELS-EXL3/
    Qwen3.8-27B-EXL3-SC3.0bpw-H4-V4/      ← 主模型（一個模型一個資料夾）
    Qwen3.8-27B-DFlash2-EXL3-3.0bpw/      ← DFlash2 草稿模型
```

開啟 GGUFRun 後：

1. 主模型下拉選單選 `[EXL3] Qwen3.8-27B-EXL3-SC3.0bpw-H4-V4`，下方會顯示權重／顯存檢查結果。
2. 模式選「投機解碼」，草稿模型保持「自動」，會自動配對 DFlash2 草稿。
3. 「更多設定」可調 Context、KV 型別（q4_0 最省顯存）、思考模式、**視覺（off／gpu／ram）**。
4. 按啟動，等日誌出現 ready 後開網頁即可聊天；其他程式可接 `http://127.0.0.1:<埠>/v1` 的 OpenAI API。

## 模型下載

### Qwen3.8-27B（主模型）

來源：[turboderp/Qwen3.8-27B-exl3](https://huggingface.co/turboderp/Qwen3.8-27B-exl3)。不同量化放在不同**分支**，下載時要指定分支：

| 分支 | 大小 | 適合 |
|---|---|---|
| `SC_3.00bpw_H4_V4` | 12.1 GiB | **16 GB 顯卡推薦**；視覺塔也量化過（0.42 GiB） |
| `SC_3.00bpw_H4` | 12.5 GiB | 同上，視覺塔未量化（0.86 GiB） |
| `SC_2.20bpw_H3_V3` | 9.6 GiB | 想留更多顯存給長 context |
| `SC_4.00bpw_H5_V6` | 15.3 GiB | 32 GB 的 R9700；16 GB 卡放不下 |

用官方 Hugging Face CLI 下載（`pip install -U huggingface_hub` 後有 `hf` 指令）：

```bat
hf download turboderp/Qwen3.8-27B-exl3 --revision SC_3.00bpw_H4_V4 --local-dir LLM-MODELS-EXL3\Qwen3.8-27B-EXL3-SC3.0bpw-H4-V4
```

也可以在模型頁的「Files and versions」切換分支後，用瀏覽器逐檔下載，全部放進同一個資料夾。

### DFlash2 草稿模型（投機解碼，選配但強烈建議）

來源：[parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw](https://huggingface.co/parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw)（0.89 GB）。有它寫程式碼約快 3～4 倍（實測約 30 → 104～122 tok/s），輸出內容不變（每個草稿 token 都由主模型驗證）。

```bat
hf download parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw --local-dir LLM-MODELS-EXL3\Qwen3.8-27B-DFlash2-EXL3-3.0bpw
```

### Inkling 2 Mini（循環 MoE）

模型：[turboderp/Inkling-2-Mini-exl3](https://huggingface.co/turboderp/Inkling-2-Mini-exl3) 的 `sc_3.10bpw` 分支（10.35 GiB，含 MTP 草稿頭與視覺塔）。
草稿：[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)（BF16，放在主模型旁邊的 `Inkling-2-Mini-DFlash2-bf16` 資料夾）。
需要這套 runtime（ExLlamaV3 dev，1.6.7）；1.6.2 版 runtime 載不了。

**RX 9070 建議設定**（實測最快、不溢出顯存）：

```bat
server.cmd -m "D:\GGUFRun\LLM-MODELS-EXL3\Inkling-2-Mini-exl3-sc_3.10bpw" ^
  -dm "D:\GGUFRun\LLM-MODELS-EXL3\Inkling-2-Mini-DFlash2-bf16" -ndt 5 ^
  -cs 32768 -cq 4 -chunk_size 4096 --parallel 1 --thinking on
```

GGUFRun 的模板「EXL3-INKLING 2 MINI」會套用 Context、KV 和 chunk 設定；草稿 `-dm … -ndt 5` 由 `server-defaults.json` 補上。

32K、Q4 KV、chunk 4096、greedy、gen 512 token，runtime 預設（`EXL3_GRAPHS`、`EXL3_DEC_Q4W`、`EXL3_AR_FAST` 開）：

| 草稿 | 寫程式 | 文章 |
|---|---|---|
| **DFlash2 `-ndt 5`** | **95.0 tok/s** | **68.0** |
| 不開草稿 | 62.1 | — |

CPU 時脈浮動，同一設定兩次可差 10%。下表是 MoE 修正後、上述三個開關開啟前的草稿比較：

| 草稿 | 寫程式 | 文章 |
|---|---|---|
| **DFlash2 `-ndt 5`** | **80.1 tok/s**（接受率 0.48） | **60.3**（0.24） |
| DFlash2 `-ndt 7` | 75.1（0.37） | 62.4（0.25） |
| MTP `-mtp -ndt 4` | 78.0（0.49） | 49.6（0.22） |
| MTP `-mtp -ndt 3` | 68.5（0.53） | 53.6（0.35） |
| 不開草稿 | 39.8 | 40.6 |

| 項目 | 數值 |
|---|---|
| Prefill（8K token 自然文字） | 約 1650～1700 tok/s（`-chunk_size 2048`：約 1420～1530） |
| server 實測，短程式題 | 85 tok/s |
| server 實測，8K 長前文後 | 64 tok/s |

- **MoE decode 核心**：Inkling 的專家用 softcap SwiGLU。上游的 RDNA 四段式 MoE decode 只接 SiLU，Inkling 原本退回 coop kernel（單層 bsz 1 約 242 µs、bsz 8 約 1366 µs，約 100 GB/s）。`EXL3_ROCM_MOE_SOFTCAP=1` 讓 softcap SwiGLU 走 RDNA 路徑：bsz 1 約 59 µs、bsz 8 約 370 µs（約 410 GB/s），輸出與 coop kernel 相對誤差約 1e-3。`runtime.py` 預設開，設 `0` 回到 coop kernel。
- **為什麼 DFlash2 變成最快**：草稿每輪要讓主模型一次驗證 6～8 個 token，8 個 token 幾乎各用各的專家，驗證成本跟 MoE 核心的速度直接相關。核心變快後，主模型每層驗證 8 個 token 的 MoE 時間從 1.37 ms 降到 0.37 ms，DFlash2 從 37／25 tok/s 提升到 75～80／60～62。
- **不開草稿的瓶頸在 host 端**（Python 與 kernel 啟動）：HIP graph 和 `EXL3_AR_FAST` 之後每步約 16～17 ms，MoE 的 GPU 時間只有約 2.9 ms。開 DFlash2 時每輪驗證 6 個 token，MoE 驗證的 GPU 時間變成主要成本，host 端再省也不會變快。
- **64K Context 可用**：48 次層運算中 40 次是 1024 token 的 sliding window，只有 8 次全域 attention 的 KV 會隨長度成長。`-cs 65536 -cq 4 -chunk_size 4096` 加 DFlash2：配置 11.67 GB（32K 是 11.39），62K token 前文 prefill 1624 tok/s，程序 dedicated 最高 13.7 GB，沒有溢出到系統 RAM。
- **KV `-cq 4` 不會比 fp16 慢**：同 Context 下 prefill 相同（1460／1450 tok/s），每輪耗時差 0～5%，生成速度的差別來自接受率不同。llama.cpp 社群回報的「Inkling 量化 KV 反而更慢、更佔顯存」是 llama.cpp 的實作問題，EXL3 沒有。
- `server-defaults.json` 替這個模型資料夾補上 `-dm <DFlash2> -ndt 5`；命令列有 `-mtp`、`-dm` 或 `-ndt` 時以命令列為準。
- **顯存**：DFlash2 加 32K Q4、`-chunk_size 4096` 時剩約 3.2 GB；要另外關掉佔顯存的常駐程式（例如 2 GB 以上的語音辨識或繪圖程式），那些程式開著時改用 `-chunk_size 2048`，否則超過的部分會被放到系統 RAM，prefill 掉到 400～660 tok/s。`--parallel 2` 也會超過。
- 思考強度由 `--reasoning-effort`（或請求的 `reasoning_effort`）控制：`none`／`minimal`／`low`／`medium`／`high`／`xhigh`／`max` 或 0～0.99，預設 0.9。關閉思考時送 `none`（level 0）；模型在最低強度仍會簡短思考（官方模型卡也這樣寫）。
- 回應的 `reasoning_content`／`content`／`tool_calls` 由 `server.py` 依 Inkling 的訊息標記（`<|content_thinking|>`、`<|content_text|>`、`<|content_invoke_tool_json|>`）拆出。

### Qwen4-35B-A3B（MoE，專家可放 CPU）

模型：[turboderp/Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) 的 `3.65bpw_h5_ng8` 分支（磁碟 38.8 GB，含 MTP 草稿頭與視覺塔）。其中 19.4 GiB 是 n-gram 查表（`ngram_embedding.safetensors`），預設從硬碟逐次讀，不佔顯存也不佔 RAM。

```bat
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --local-dir LLM-MODELS-EXL3\Qwen4-35B-A3B-exl3-3.65bpw_h5_ng8
```

模型卡寫需要 ExLlamaV3 1.7.0；這套 runtime 由 `patches/0028` 把 `Qwen4MoeForConditionalGeneration` 接到 1.6.7 的 Qwen4Exp 實作（1.7.0 裡兩者只差 config 預設值，這顆的 config 每個值都有明寫），並支援視覺塔 `qwen4_moe_vision`。

**RX 9070 建議設定**（Context 約 100K、Q4 KV、MTP 草稿）：

```bat
server.cmd -m "D:\GGUFRun\LLM-MODELS-EXL3\Qwen4-35B-A3B-exl3-3.65bpw_h5_ng8" ^
  -cs 98304 -cq 4 -mcs 80 -mtp -ndt 1 -rcs 0.25 -chunk_size 512 --parallel 1 --thinking on --vision ram
```

RX 9070 16 GB、Ryzen 7 5700（8 核，AVX2）、32 GB RAM，溫度 1.0／top_p 0.95／top_k 20：

| 測試 | 填充 | 生成 | MTP 草稿接受率 |
|---|---|---|---|
| 長提示（5,559 token） | **550 tok/s** | — | — |
| 繁中短文（生成 1,103 token） | — | **54.8 tok/s** | 69% |
| 寫程式（生成 1,500 token） | — | **57.6 tok/s** | 71% |

顯存：server 程序專用 14.11 GiB、共用 0.65 GiB（整張卡 15.50 GiB）。CPU 專家佔 RAM 5.37 GB（large pages，鎖在記憶體）。

**`-mcl` 和 `-mcs`**：兩者都只把 routed experts 放 CPU 算，router、norm、shared expert、attention／GDN 層都留在 GPU；權重不會每個 token 來回搬，只傳 activation。

| | `-mcl N` | `-mcs K` |
|---|---|---|
| 放 CPU 的專家 | 前 N 層整層 | 每層尾端 K 個（40 層都有） |
| GPU／CPU | GPU 等 CPU 算完 | 同時算 |
| 每個 token 同步 | N 次 | 40 次 |
| MoE GPU 核心 | 其餘層走 RDNA 快路徑 | 40 層都走 coop 核心（較慢） |
| 實測（3.65bpw＋MTP `-ndt 1`） | `-mcl 12`、32K：生成 43～47、填充 792 tok/s | `-mcs 80`、98K：生成 49～66、填充約 550 tok/s |

- 等量換算：每層 256 個專家，`-mcl 12` ≈ `-mcs 77`（約 4 GiB）。`-mcs` 每加 1 約騰出 53 MiB 顯存。
- 長文件填充為主用 `-mcl`，聊天生成為主用 `-mcs`。
- **`-mcs` 動態調度**（預設）：執行中把常用專家換到 GPU、少用的換到 CPU，log 顯示 `(worker, dynamic)`。設 `EXL3_MOE_CPU_SWAP=0` 改成固定（`static`），沒有統計檔時照編號切，CPU 分到的量較多。
- 動態模式每 4096 個 decode 步、正常卸載或程序結束時，把專家使用統計寫到 `%USERPROFILE%\.cache\exllamav3\expert_stats\`；之後啟動（固定或動態）會照冷熱排好，log 顯示 `placement from saved profile`。
- CPU 核心只支援 mul1 codebook 的專家（turboderp 這顆是 mul1）；mcg codebook 的量化會顯示 `experts are not mul1, CPU offload skipped`。
- DFlash2 一次驗 6～8 個 token，搭 `-mcl`／`-mcs` 時 CPU 專家和 coop 核心的成本放大，聊天類比 MTP 慢。

**Q4 KV 實際大小**：40 層裡只有 10 層 full attention 存 KV，每 token 每層 896 B（K、V 各 4 bit＋scale，加 QSA 索引）；MTP 另有 1 層。30 層 GDN 的狀態每路固定約 63 MiB。`-cs` 是每路 context，總量＝路數 × `-cs`。

| 每路 Context | 主模型 KV | MTP KV | GDN 狀態 | 單路合計 | 兩路合計 |
|---|---|---|---|---|---|
| 32768 | 280 MiB | 28 MiB | 63 MiB | 371 MiB | 742 MiB |
| 65536 | 560 MiB | 56 MiB | 63 MiB | 679 MiB | 1,358 MiB |
| 98304 | 840 MiB | 84 MiB | 63 MiB | 987 MiB | 1,974 MiB |
| 131072 | 1,120 MiB | 112 MiB | 63 MiB | 1,295 MiB | 2,590 MiB |

- n-gram 查表：查表在 CPU 端做，每個 token 約讀 16 列，讀過的列會留在 Windows 檔案快取。`-ngr` 把整張表載入 RAM，需要表的大小＋2 GiB 可用 RAM（3.65bpw 約 21.4 GiB），32 GB 的機器再加上 CPU 專家就不夠。

**[Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw)**：也能載入（hyper-connection 的 mix 權重是 EXL3 量化，由 0028 在載入時反量化）。專家是 mcg codebook，不能用 `-mcl`／`-mcs`，整顆 GPU 常駐約 12.4 GiB；加上 runtime 開銷，16 GB 卡會溢出約 1.1 GiB 到共用記憶體。實測 Context 32768、MTP `-ndt 1`、溢出約 1.1 GiB 時：生成 53～59 tok/s（草稿接受率 62～67%）、填充 1,330～1,430 tok/s；生成速度主要跟著草稿接受率變動，接受率 47% 的看圖題約 46 tok/s。n-gram 查表 38.1 GiB（BF16，包在主分片裡），`-ngr` 需要 48 GB 以上 RAM。

### Muse-Glimmer-1.5-30B（DFlash2 草稿）

主模型：[aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw)（磁碟 17.02 GB）；草稿：[SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw](https://huggingface.co/SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw)（1.879 GB，v1.5 的 `DFlash2DraftModel`）。

- 草稿只能用 v1.5 的 assistant（`DFlash2DraftModel`）；`turboderp/Muse-Glimmer-30B-assistant-exl3` 是 v1.0（`MuseGlimmerAssistantModel`），架構不同不能配。
- 視覺塔的 processor 只有 `max_image_tokens`（沒有 `min_pixels`／`max_pixels`）；`--vision ram` 時權重放系統 RAM，算圖時才串流上顯卡（常駐顯存 0.01 GiB）。
- 草稿的 noise-block embedding 用 raw lookup table、不走 target 的 `embed_norm`（跟 v1.0 的 `MuseGlimmerAssistant` 同慣例；Inkling 2 才走），由 `patches/0029` 處理。
- 模型的輸出是 recipient chain（`<|start|>assistant to=self<|message|>…<|eom|>`）；`server.py` 的 `RecipientParser` 會把 `to=self` 放進 `reasoning_content`、`to=user`／`to=commentary` 放進 `content`、`to=<函式名>` 的 `<atem:function_calls>` 區塊解析成 OpenAI 格式的 `tool_calls`（請求有帶 `tools` 時才產出，`content` 裡夾的 atem 區塊也一樣處理）。只對 chat template 同時含 `to=self<|message|>`、`<|eom|>`、`<|start|>assistant` 的模型啟用（Inkling 2 仍走 `InklingParser`）。

**RX 9070 建議設定**：

```bat
server.cmd -m "D:\GGUFRun\LLM-MODELS-EXL3\Muse-Glimmer-1.5-30B-EXL3-3.0bpw" ^
  -cs 98304 -cq 4 -chunk_size 1024 --parallel 1 -rcs 4 --thinking on --vision ram ^
  -dm "D:\GGUFRun\LLM-MODELS-EXL3\Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw" -ndt 7
```

實測（RX 9070 16 GB、Context 98K Q4 KV、視覺 ram、SharkQuant 5.0bpw 草稿、temperature 1.0／top_p 0.95／top_k 64、seed 1234、600 tokens）：

| 題目 | 草稿 | 生成 | 草稿接受率 | 每步收下 |
|---|---|---|---|---|
| 鵜鶘騎自行車 SVG | `-ndt 7` | **54.7 tok/s** | 25% | 2.76 token |
| 數學應用題（GSM8K） | `-ndt 7` | **55.3 tok/s** | 26% | 2.84 token |
| 數學應用題（GSM8K） | `-ndt 15` | 54.9 tok/s | 13% | 2.98 token |
| 鵜鶘騎自行車 SVG | `-ndt 15` | 49.0 tok/s | 11% | 2.63 token |

- 不開草稿約 34 tok/s；生成中顯存：專用 15.2～15.5 GiB、共用 3.97→4.04 GiB（共用裡是 pinned 的視覺 RAM，不是溢出）。
- 官方建議每步 1 anchor＋15 drafted，但這顆草稿的接受長度只有 2.1～3.0 token（官方 v1.0 DFlash2 的 gate 是 5.7），多出來的位置大多被拒絕，`-ndt 7` 較快。
- aktor-lab 的 4.0bpw-mixed 草稿接受率相同，同條件速度約慢 10～14%。
- 3.5bpw 主模型在 98K KV 下會溢出（生成掉到約 10 tok/s），3.0bpw 才放得進 16 GB。

### 其他 EXL3 模型

架構列在 `supported-architectures.json` 的 EXL3 模型都能載入。dense 模型的權重和 KV cache 全部放顯卡，**模型大小＋context 必須塞得進顯存**；MoE 模型的專家是 mul1 codebook 時可以用 `-mcl`／`-mcs` 放到 CPU。

## 不用 GGUFRun：直接使用

### 啟動 API 伺服器＋網頁

```bat
server.cmd -m "D:\Models\Qwen3.8-27B-EXL3-SC3.0bpw-H4-V4" -dm "D:\Models\Qwen3.8-27B-DFlash2-EXL3-3.0bpw" ^
  --port 18437 -cs 32768 -cq 4 -rcs 4 -chunk_size 1024 -ndt 7 --thinking on --vision ram
```

日誌出現 `EXL3_SERVER_READY` 後，瀏覽器開 `http://127.0.0.1:18437/` 就是聊天網頁；OpenAI 相容 API 在 `http://127.0.0.1:18437/v1/chat/completions`。伺服器只監聽本機 `127.0.0.1`。

每次請求期間，日誌每 3 秒印一行進度（比照 llama-server），結束時印總結：

```
[EXL3] 預填 1000/2000 tok（50%）｜3.2 s｜312.2 tok/s
[EXL3] 生成 44 tok｜平均 14.5 tok/s｜近 3 秒 14.2 tok/s｜草稿接受 30/40（75%）
[EXL3] 完成：預填 2000 tok／6.48 s（308.8 tok/s）｜快取重用 0 tok｜生成 120 tok／8.38 s（14.3 tok/s）
```

常用參數：

| 參數 | 說明 |
|---|---|
| `-m` | 主模型資料夾 |
| `-dm`／`-ndt` | DFlash2 草稿模型資料夾／一次草稿幾個 token（建議 7） |
| `-cs` | context 長度（token） |
| `-cq` | KV cache 量化位元，例如 `4`、`8`，或 K、V 分開 `4,6`；不填＝FP16 |
| `-rcs` | 多輪前文快取用的系統 RAM（GB） |
| `-chunk_size` | 讀提示詞時一次送進 GPU 的 token 數；開草稿時建議 1024 |
| `--thinking` | `on`／`off`／`auto` 思考模式 |
| `--reasoning-effort` | 思考強度（模型模板有支援時） |
| `--vision` | `off`／`gpu`／`ram`，見下節 |
| `-temp -topp -topk -minp` | 預設取樣參數（請求可覆蓋） |

### 多路同時生成與加速選項

```bat
server.cmd -m "D:\Models\Qwen3.8-27B-EXL3-SC3.0bpw-H4-V4" -dm "D:\Models\Qwen3.8-27B-DFlash2-EXL3-3.0bpw" ^
  --parallel 2 -cs 65536 -cq 4 -rcs 4 --thinking on
```

| 參數 | 說明 |
|---|---|
| `--parallel N` | 同時生成的請求數，1～8，預設 2。每一個請求獨立串流、獨立取消；滿了再送會排隊。 |
| `--auto-draft` | 依「目前同時幾路」分別實測草稿長度與速度，自動挑最快的一檔（0～`-ndt`；0＝暫停草稿）。要快 5% 以上才換，並定期重測。 |
| `--auto-draft-accept` | 每一輪依「最近第 1、2、3…個草稿各猜中幾成」與「各路數、各列數級距的每輪耗時」挑每秒產出最多的草稿長度（0～`-ndt`）。猜中率跟著內容走，寫程式／SVG 自動拉長、寫文章自動縮短，換題幾輪內就跟上；統計沿用驗證時本來就算出的接受數，只在 CPU 做少量運算。與 `--auto-draft` 同時給時以這個為準。 |
| `--gemv-wmma 0/1` | 多列 GEMV 快路徑，預設開。懷疑數值異常時關掉比對。 |
| `--gemv-max-m 32/64` | 快路徑一次最多幾列，預設 64。改 32 時 33 列以上走較慢的舊路徑（greedy 逐字一致優先）。 |
| `--gemv-wmma-tn 1/2/4` | 快路徑裡每個工作組一次算幾塊相鄰輸出，共用同一份輸入片段。預設 1（與舊核心相同）；2／4 只在 1～4 bit 權重生效。實測 8 路時 4 略快、路數少時反而慢，見下方效能表。 |
| `--dflash2-host-cb` | 實驗：DFlash2 的選擇查表放系統 RAM，省約 240 MB 顯存。 |
| `--qc-staging-sliced` | 實驗：量化 KV 分段搬運，壓低長 Context 的顯存尖峰。 |
| `-ccs GB` | 前文快取放系統 RAM（第二層）。同一段長提示詞再出現時不用重讀。 |
| `-dcd 資料夾` | 前文快取放 SSD（第三層，需 `-ccs > 0`），server 重開後仍有效。 |
| `-dcs GB` | SSD 快取上限，所有模型共用，預設 50 GB。 |
| `-hdt N` | 輸出照抄前文時（改程式碼、複述文件），一次抄 N 個 token 當草稿驗證。留空／0＝關。 |
| `-ngram N` | 不用草稿模型，改從前文找相同片段當草稿；只在沒載草稿模型時生效。 |

核心層的開關（`EXL3_DEC_Q4W`、`EXL3_QC_STAGING`、`EXL3_DEC_GROUP` 等）與自己編譯核心的步驟見 [`BUILD.md`](BUILD.md)。

### 終端機聊天

`models.json` 的 `main`、`draft` 指向主模型和草稿（相對路徑以 runtime 資料夾為準；預設值就是 GGUFRun 的資料夾配置）。之後雙擊 `chat-qwen38.cmd`：32K context、Q4 KV、DFlash2、思考開啟。`/think` 切換思考、`/clear` 清空、`/x` 結束。

其他模型用通用入口，自己指定聊天模板：

```bat
chat.cmd -m "D:\Models\另一個EXL3模型" -mode qwen35 -cs 32768 -cq 4 -think -tps
chat.cmd -m "D:\Models\另一個EXL3模型" -modes
```

## 看圖（視覺）

Qwen3.8-27B 自帶視覺塔。`--vision`（GGUFRun 的「視覺」選項）三選一：

| 選項 | 視覺塔放哪 | 常駐顯存（V4 模型） | 單張圖處理時間（實測） |
|---|---|---|---|
| `off` | 不載入 | 0 | — |
| `gpu` | 顯卡 | 0.25 GiB（未量化版約 0.9 GiB） | 640×800：0.22 秒；958×1198：0.28 秒 |
| `ram` | 系統 RAM，處理圖片時才串流上顯卡 | **0.01 GiB** | 640×800：0.21 秒；958×1198：1.45 秒 |

開啟後網頁會出現附加圖片的按鈕；API 用 OpenAI 格式的 `image_url`（`data:image/...;base64,...`）。同一張圖在多輪對話中只處理一次。視覺運算一定要 GPU 執行，所以 `ram` 是「權重放 RAM」而不是純 CPU 計算。

## 效能與顯存（RX 9070 16 GB 實測）

主模型 Qwen3.8-27B SC3.0bpw＋DFlash2 3.0bpw 草稿、Q4 KV：

| 項目 | 結果 |
|---|---|
| 寫程式碼（500 tokens） | 約 104～122 tok/s，草稿接受率約 76% |
| 一般文章 | 約 45～50 tok/s |
| 不開草稿 | 約 30 tok/s |
| 載入時間 | 約 20～25 秒 |

多路同時生成（2.20bpw 主模型、DFlash2 3.0bpw 草稿、Q4 KV、temp 0.7、8 路各 600 tokens、多列快路徑 64 列；
共同時間窗內的合計吞吐）：

| 設定 | 8 路合計 | 每路 | 生成中顯存 |
|---|---|---|---|
| 8 路、不開草稿（`-cs 16384`） | 206.3 tok/s | 約 25.8 tok/s | 14.69 GiB |
| 8 路、`-ndt 3`（`-cs 8192`） | **245.9 tok/s** | 約 30.8 tok/s | 14.64 GiB |
| 8 路、`--auto-draft`（`-cs 8192`） | 214.1 tok/s | 約 26.8 tok/s | 14.58 GiB |
| 8 路、`-ndt 7`（`-cs 8192`） | 194.3 tok/s | 約 24.3 tok/s | 14.59 GiB |

路數多時草稿深度不是越大越好：8 路 × 草稿 7 ＝ 64 列，驗證成本已經追上收益。`--auto-draft` 會依路數
自己選；也可以手動固定。2 路時（2.20bpw、`-cs 65536`）`--auto-draft` 實測落在草稿 1～3，合計約 79 tok/s。

上面那組是同一支約 40 字的中文說明提示詞：8 路 × 草稿 7 在 temperature 0 與 0.7 都是 120 tok/s 上下
（119.8／119.9），草稿接受率只有 19～29%，驗證一樣要跑滿 64 列，所以草稿幾乎沒有收益。
**194.3 tok/s 那組用的是另一支提示詞（接受率 32～62%）——差別在內容好不好猜，不在溫度。**
再換成「用 SVG 畫一隻鵜鶘」這種輸出重複度高的題目，接受率 40～58%，合計 216.7 tok/s（每路約 29 tok/s）。
遇到接受率低的內容，把 `-ndt` 降到 1～3 或開 `--auto-draft` 才有意義。

### 每路 64K、KV `-cq 4,2`（K 4 bit／V 2 bit）

DFlash2 3.0bpw 草稿、temp 0.7、同一次啟動先暖機再量；文章題約 40 字中文說明、每路 300 tokens，SVG 題「用 SVG 畫一隻鵜鶘」、每路 600 tokens。
顯存是整張卡的專用顯存（含 Windows 桌面約 1.6～1.8 GiB），「共享」是被擠到系統 RAM 的量。

| 主模型 | 設定 | 文章 | SVG | 生成中顯存 |
|---|---|---|---|---|
| 2.20bpw | 1 路、`-ndt 7` | 47.0 tok/s（`-cq 4`） | **101.5 tok/s** | 12.14 GiB |
| 2.20bpw | 3 路、`-ndt 7` | 93.8 tok/s | 173.4 tok/s | 14.81～14.99 GiB |
| 2.20bpw | 3 路、`-ndt 4` | 108.4 tok/s | **186.9 tok/s** | 14.82～15.16 GiB |
| 2.20bpw | 4 路、不開草稿 | 每路 27.9 tok/s（合計約 111） | — | 15.20 GiB |
| 2.20bpw | 最多 3 路、`-ndt 7 --auto-draft-accept` | 1 路 46.6～56.1／3 路 107.1 | 1 路 104.6／3 路 183.8 | 14.91 GiB |
| 3.0bpw | 1 路、`-ndt 7` | — | 93.0 tok/s | 14.61 GiB（共享 0.69） |
| 3.0bpw | 2 路、`-ndt 7` | — | 51.3 tok/s | 15.46 GiB（共享 1.27，顯存不足） |
| 3.0bpw | 3 路、`-ndt 4`／不開草稿 | — | 66.8／35.5 tok/s | 15.4 GiB（共享 1.3～2.4，顯存不足） |

每輪要驗證的列數＝路數 ×（草稿數＋1），快路徑以 8／16／32／64 列為級距補齊（RDNA4 WMMA 一次處理 16×16）。
1 路 × 草稿 7＝8 列、3 路 × 草稿 4＝15 列都落在小級距；3 路 × 草稿 7＝24 列要補到 32 列，每輪多花約三成時間，
多猜中的字抵不過，所以 3 路連 SVG 都是 `-ndt 4` 較快。`--auto-draft-accept` 會把級距成本算進去，1 路停在 7、3 路停在 4。
16 GB 卡每路 64K 時：2.20bpw 可以 3 路開草稿或 4 路不開草稿；3.0bpw 只能 1 路，2 路起顯存不足、速度掉一半以上。

`--gemv-wmma-tn 4` 在 temperature 0 那組是 128.1 tok/s（比 TN 1 快 7%），temperature 0.7 那組是 119.9，
看不出增益；這組沒有跑同溫度的 TN 1 對照，只能算間接比較。預設維持 1，確定是列數多的情境再開。

以上是單機單次測量的結果，會隨模型量化、Context、取樣參數與背景程式變動；不同量化或溫度不要直接相比。

**顯存快滿時速度會掉很多**：16 GB 卡開 65536 context，模型＋KV 約佔 13 GiB；若 Chrome、桌面等程式又佔了 2.5 GiB 以上，總量逼近 16 GB，Windows 會把部分資料移到共享記憶體，速度可能掉到 40 tok/s 左右。這時：

- context 改成 32768 或 16384；
- 視覺用 `ram` 或 `off`；
- 關掉瀏覽器硬體加速等吃顯存的程式。

## 常見問題

- **`WARNING: kernels were precompiled for gfx1201; detected ...`**：顯卡不是 gfx1201，runtime 照常啟動；若後面出現 `invalid device function` 或 `no kernel image` 一類錯誤，代表核心不相容，需要針對該架構重新編譯。
- **`verify.cmd` 檔案驗證失敗**：A、B 包版本不搭或解壓不完整，重新下載對應版本。
- **防毒軟體攔截**：`python.exe`、`.pyd`、ROCm DLL 都是官方套件原檔，可將資料夾加入例外。
- **路徑有空白**：可以，已測試搬到含空白的路徑仍正常。
- **埠被佔用**：換 `--port`；GGUFRun 會偵測上次留下的 EXL3 server 並詢問是否停止。
- **多路時載入失敗或掉速**：`-cs` 是每路 context，總量＝路數 × `-cs`。8 路 × 65536 會需要 524288 token 的 KV，
  16 GB 卡放不下；先改成 8 路 × 8192（合計 131072）或降低路數。
- **改了核心原始碼卻沒效果**：`.hip` 是 hipify 產生檔，已存在時不會重編。用 `tools\build\build_ext.cmd`
  編譯（會先刪掉舊 `.hip`），細節見 [`BUILD.md`](BUILD.md)。

## 資料夾內容

| 位置 | 用途 |
|---|---|
| `python/` | 內附 Python、PyTorch、ROCm、Triton（A 包） |
| `app/exllamav3/` | ExLlamaV3 dev 1.6.7（`58ae3027`）加 `patches/` 的原始碼（`app/examples/` 為官方範例與聊天程式） |
| `patches/` | 相對上游 dev 的 29 個補丁（`git am` 可重建同一份原始碼） |
| `doc/env_vars.md` | 全部 `EXL3_*` 環境變數說明 |
| `provenance.json` | 版本來源與兩個 `.pyd` 的 SHA-256 |
| `native/` | 預編譯擴充 `exllamav3_ext.pyd`、`hip_utils.pyd` |
| `app/exllamav3/exllamav3_ext/` | C++／HIP 核心原始碼（自行編譯時使用） |
| `tools/build/` | 重新編譯核心的腳本（`setup_env.cmd`、`build_ext.cmd`） |
| `BUILD.md` | 編譯核心、`.cu`／`.hip` 關係與核心開關說明 |
| `server.py` | OpenAI 相容伺服器 |
| `runtime.py` | 啟動器：隔離環境、設定 DLL 搜尋路徑、檢查 GPU |
| `web/` | 聊天網頁（llama.cpp WebUI） |
| `tests/` | 驗證與測速腳本 |
| `manifest.json` | 所有交付檔案的大小與 SHA-256 |
| `cache/`、`tmp/`、`logs/`、`state/` | 執行時產生（快取、暫存、日誌） |

runtime 以隔離模式執行（`python -I`），不讀系統的 Python、CUDA、ROCm 環境變數，也不會改動系統設定。刪除資料夾即解除安裝。

## 來源與授權

- ExLlamaV3：https://github.com/turboderp-org/exllamav3（MIT）
- PyTorch ROCm（AMD TheRock）：https://github.com/ROCm/TheRock（PyTorch BSD-3-Clause；ROCm 各元件授權見 `licenses/ROCm`）
- Triton Windows：https://github.com/triton-lang/triton-windows（MIT）
- exl3-rdna4-recipe（`patches/0001-0015`）：https://github.com/parth-thakre/exl3-rdna4-recipe（MIT，`licenses/exl3-rdna4-recipe-LICENSE`）
- llama.cpp WebUI：https://github.com/ggml-org/llama.cpp（MIT）
- Python：PSF License（`python/LICENSE.txt`）
- `app/lilicorr.py`、`app/lilicorr_reference/`：可攜式草稿模型（LiLiCorr）的張量運算與參考實作，改寫自 TandemLLM，**這兩個路徑的程式碼為 AGPL-3.0**（全文見 `licenses/TandemLLM-AGPL-3.0.txt`），其餘部分不受影響。

各套件授權另見 `python/Lib/site-packages/*.dist-info`。模型權重不包含在本 runtime 內，授權依各模型頁面。
