# 重新編譯 `native/exllamav3_ext.pyd`

這套 runtime 的核心來自 ExLlamaV3 **dev**（[`58ae3027`](https://github.com/turboderp-org/exllamav3/commit/58ae3027)，版本號 1.6.7），
加上 `patches/` 裡的 28 個補丁（RDNA4／Windows 編譯修正、Inkling 2 加速與 Qwen4 載入）。`app/exllamav3/` 就是套完補丁的原始碼，
`native/exllamav3_ext.pyd` 由它編出。

只有改了 `app/exllamav3/exllamav3_ext/` 的 C++／HIP 原始碼，或要換 PyTorch／ROCm 版本時才需要重編；
只改 `.py` 不用編譯，重開 server 就生效。

## 補丁內容（`patches/`，`git format-patch` 格式，依序套用）

| 補丁 | 內容 |
|---|---|
| 0001–0015 | [parth-thakre/exl3-rdna4-recipe](https://github.com/parth-thakre/exl3-rdna4-recipe)（MIT）的 RDNA4 補丁：gfx12 WMMA 多列 GEMV（8～32 列，`EXL3_GEMV_WMMA`）、GatedMLP 32 列 graph 路徑、split-decode attention 調校與 4-bit KV packed kernel（`EXL3_DEC_*`、`EXL3_DEC_Q4W`）與對應測試 |
| 0016–0020 | Windows ROCm 編譯修正（`setup.py`）：連結 hipBLAS、MSVC 強制 `<cstdint>`、hipcc 不吃 nvcc 的 `-Xcompiler`、強制 include ROCm 相容層、連結 clang compiler-rt builtins |
| 0021 | clang-cl 下的 AVX／AVX2／AVX-512 與 `moe_mul1` 逐函式 ISA 目標 |
| 0022 | RDNA4 WMMA GEMV 64 列 tile，`EXL3_GEMV_WMMA_TN=1/2/4`（相鄰輸出共用輸入片段）；預設值等於原本的核心 |
| 0023 | multirow GEMV 依位元數拆成多個編譯單元（可平行編譯）；`setup.py` 讓 HIP 規則產生 depfile（改標頭只重編有 include 它的檔） |
| 0024–0025 | DFlash2 接循環模型（Inkling 2）：tap 依層的執行次序、`selector_softcap_mode`、未補齊的 vocab 寬度；草稿輸入經過主模型的 `embed_norm` |
| 0026 | RDNA MoE decode 接 softcap SwiGLU（`EXL3_ROCM_MOE_SOFTCAP`），啟動形狀的環境變數每個程序只讀一次，分段遮罩 `EXL3_MOE_DEC_STAGES` |
| 0027 | attn_residual decode 混合寫入每個 site 的固定輸出（`EXL3_AR_FAST`，只改 Python） |
| 0028 | Qwen4：`Qwen4MoeForConditionalGeneration` 接 Qwen4Exp 實作、視覺塔 `qwen4_moe_vision`、EXL3 量化的 hyper-connection mix 權重載入時反量化（只改 Python） |

所有新開關在核心層預設關閉，不設定時行為跟上游相同；這套 runtime 要開的在 `runtime.py` 用 `setdefault` 打開（外部設 `0` 可關），見下方「環境變數」。

## 方法一：在 runtime 資料夾裡直接編（建議）

需要：

- Visual Studio 2022「使用 C++ 的桌面開發」。MSVC 用 14.44（上游 [issue #544](https://github.com/turboderp-org/exllamav3/issues/544)：較新的 MSVC 編不過）。
- [uv](https://docs.astral.sh/uv/)（建立編譯用的 venv）。
- runtime 資料夾的路徑**不能有空格**：torch 的 ROCm include 參數遇到空格會找不到 `hip/hip_runtime.h`。要放在有空格的路徑時，
  先用 junction（`mklink /J D:\exl3rt "D:\路徑 有 空格\runtime"`）或 `subst` 換成沒空格的路徑再編。

```bat
tools\build\setup_env.cmd          :: 只要一次：建立 build\.venv（約 8 GB，下載約 4 GB）
tools\build\build_ext.cmd          :: 增量編譯並安裝到 native\
tools\build\build_ext.cmd --clean  :: 全部重編
tools\build\build_ext.cmd --no-install  :: 只編不裝
```

`build_ext.cmd` 會設好 vcvars64、`ROCM_HOME`／`CXX`（venv 裡的 `_rocm_sdk_devel`）、`PYTORCH_ROCM_ARCH=gfx1201`，再跑 `build_ext.py`：

1. 把 `app/exllamav3` 同步到 `build/src/exllamav3`（只複製內容不同的檔，ninja 只重編改到的部分），並放上 `tools/build/setup.py`。
2. 刪掉步驟 1 複製過去的原始碼對應的 hipify 產物（`X.hip`、`X_hip.cuh`）。torch 的 hipify 遇到已存在的 `.hip` 會直接跳過
   （`[skipped, already hipified]`），不刪的話編譯器讀到的是舊檔。
3. `python setup.py build_ext --inplace`。
4. 新的 pyd 裝成 `native/exllamav3_ext.pyd`，舊檔留成 `.prev`，SHA-256 寫進 `provenance.json`。

時間（RX 9070 這台，16 執行緒）：全部重編約 20 分鐘；只改一個 `.cu`／`.cpp` 約 1.5～2.5 分鐘；改了
`exl3_gemv_multirow_rdna.cuh` 這類共用標頭會觸發 k1～k8 八個大檔重編，每個約 13 分鐘（平行跑）。

判斷成功：結尾出現 `BUILD_OK`。log 裡的 `clang-cl.exe ... returned non-zero exit status 1` 是 setuptools 的探測訊息，不是錯誤；
真的錯誤會有 `error:`。編譯中不要跑 GPU 測試或測速（CPU 滿載，數字不準）。

## 方法二：從上游 git 套補丁

```sh
git clone https://github.com/turboderp-org/exllamav3
cd exllamav3
git checkout -b inkling-dev 58ae3027
git am /path/to/runtime/patches/*.patch
```

之後可以把 `exllamav3/` 整個複製到 runtime 的 `app/exllamav3/`，再用方法一編譯；或用同一個 `build\.venv`、
同樣的環境變數（照 `tools\build\build_ext.cmd` 設定）在 clone 裡直接跑 `python setup.py build_ext --inplace`。
在 clone 裡直接編時，hipify 產物寫在原始碼旁邊，改了 `.cu` 要自己先刪同名的 `.hip`。

要加自己的修改：在 `inkling-dev` 上提交，用 `git format-patch 58ae3027..HEAD -o patches` 匯出。

## 改核心或接新模型的做法

這些是做 Inkling 2 時實際遇到、量過的事，接其他模型時一樣適用：

- **先確認走的是哪條核心。** Inkling 慢的主因是專家用 softcap SwiGLU，上游 RDNA MoE decode 的條件是
  `act_silu && !act_softcap`，Inkling 整個退回給 CUDA 寫的 coop kernel（每層 242 µs）。用 `EXL3_MOE_DEC_STAGES=0`
  把 RDNA 四段全部關掉，時間完全不變，才確定根本沒走進去。改條件、補 activation 之後每層 59 µs。
- **新功能用環境變數開，核心層預設關。** 宣告放新標頭，不要改共用標頭，免得觸發大檔重編（見上方時間）。
- **數值先對基準再測速。** 例：`tests/port/moe_parts.py` 用 `MOE_REF=tests/port/moe_ref_base.pt` 對 coop 路徑的輸出比對；
  端到端用 greedy 輸出的 hash（`tests/port/bench_inkling.py` 印 `hash=`）。注意：草稿列數不同、graph 開關不同，
  greedy 輸出本來就會不同，要比同一組設定的開／關。
- **計時方法**：
  - 這台機器上 `torch.cuda.Event` 不可靠：host 跟不上時 event 時間遠小於實際，甚至出現 1.4 µs 這種不可能的值。
    kernel 時間用 wall clock＋最後一次 sync（`tests/port/moe_wall.py`）。
  - 重複讀同一組權重會被 64 MB 的 Infinity Cache 接住，算出 2～4 TB/s 的假頻寬；要輪流跑不同層。
  - Windows 沒有 rocprof；`torch.profiler` 在 ROCm 上列不出自訂 kernel，時間會掛到 view／slice 上。
  - host 端時間用 `tests/port/host_prof.py`（只包 `perf_counter`，不 sync）；cProfile 會把 host 時間放大 1.5～2 倍。
  - 微基準要從閒置的 GPU 佇列開始、跑短 burst，跑 2000 次會塞滿佇列，量到的其實是 GPU 時間。
- **顯存溢出**：Windows（WDDM）在總量超過額度時，會把晚配置的記憶體放到系統 RAM，速度掉很多但不會報錯。
  `runtime.py` 設 `PYTORCH_ALLOC_CONF=expandable_segments:True` 避免配置器碎片造成的溢出（head 從 22 ms 回到 0.52 ms）。
  查溢出：`powershell -File tests\port\gpumem_watch.ps1 -Seconds 120 -Every 4`，看 python 程序的 shared 用量
  （剛載入約 400 MB 是正常值）。
- 改 `.py` 檔時注意換行：上游有些檔是 CRLF，用 Python 取代字串要 `newline=""` 讀寫。

## 驗證

```bat
verify.cmd
python\python.exe -I -X utf8 -u runtime.py script tests\port\smoke.py
python\python.exe -I -X utf8 -u runtime.py script tests\port\test_gemv_tn.py --model <EXL3 模型>
python\python.exe -I -X utf8 -u runtime.py script tests\port\run_pytests.py tests\upstream\modules\draft\test_inkling2_draft.py tests\upstream\kernels\activation\test_softcap_swiglu.py tests\upstream\kernels\moe\test_moe_batch_recon.py
python\python.exe -I -X utf8 -u runtime.py script tests\port\test_server_inkling.py
```

`tests/upstream/` 是對應這份原始碼的上游測試；`run_pytests.py` 在沒有 pytest 的 runtime 裡跑它們（本機結果 passed 86、failed 0、skipped 12，
skip 的是這個 build 沒有的 ragged product）。

`runtime.py` 會清掉 `CUDA_*`／`HIP_*`／`ROCM_*`／`TRITON_*`／`PYTHON*` 環境變數，`EXL3_*` 保留，
所以可以 `set EXL3_X=1` 後再跑 `runtime.py script ...` 傳開關。直接 `import triton` 會失敗，要透過 `runtime.py`。

### `tests/port/` 測速與診斷腳本

| 腳本 | 用途 |
|---|---|
| `bench_inkling.py` | 端到端：prefill、寫程式／文章兩題的 tok/s、接受率、輸出 hash；吃 `model_init` 參數，`--gen`、`--prefill`、`--tag`；`SAMPLE=1` 用 server 的取樣 |
| `host_prof.py` | 每個 token 各函式的 host 時間 |
| `moe_wall.py` | 單層 MoE 在 bsz 1／2／4／8 的 GPU 時間與頻寬（可信的計時方式） |
| `moe_parts.py` | router 與 decode 分開量，對基準比數值 |
| `round_time.py` | 每輪主模型／草稿 forward 依列數分開計時 |
| `ar_host.py` | attn_residual 各呼叫的 host 成本微基準 |
| `http_chat.py` | 對本機 server 發 `short`／`nothink`／`tool`／`long` 請求 |
| `test_server_inkling.py` | 離線測 Inkling 模板與回應解析 |
| `gpumem_watch.ps1` | 監看 python 程序的 dedicated／shared 顯存 |

## 編譯環境版本

| 套件 | 編譯環境（`build\.venv`） | 執行環境（`python\`） |
|---|---|---|
| Python | 3.12 | 3.12.0 |
| torch | `2.13.0+rocm10.0.0rc4` | `2.13.0+rocm10.1.0` |
| Triton | — | Windows `3.7.1.post27` |

編譯環境刻意固定在 rocm10.0.0rc4，編出的 pyd 在 10.1.0 執行正常。

## 環境變數

| 變數 | 核心預設 | 這套 runtime | 作用 |
|---|---|---|---|
| `EXL3_GRAPHS` | `0`（ROCm） | `1`（`runtime.py`） | HIP graph。MoE 走 RDNA 路徑後 Inkling 不開草稿 39→51、DFlash2 80→93 tok/s，多約 0.5 GB 顯存；`0` 關閉 |
| `EXL3_ROCM_MOE_SOFTCAP` | `0` | `1`（`runtime.py`） | softcap SwiGLU 專家（Inkling 2）走 RDNA 四段式 MoE decode（bsz 1～8）；`0` 用 coop kernel。載入時讀 |
| `EXL3_DEC_Q4W` | `0` | `1`（`runtime.py`） | 4-bit KV 的 packed split-decode（head_dim ≥128）；Inkling 輸出相同，DFlash2 約 +2～3% |
| `EXL3_AR_FAST` | `0` | `1`（`runtime.py`） | attn_residual decode 混合寫入固定輸出；輸出相同，Inkling 不開草稿 56→62 tok/s |
| `PYTORCH_ALLOC_CONF` | — | `expandable_segments:True`（`runtime.py`） | 避免配置器碎片讓總量超過 WDDM 額度 |
| `EXL3_GEMV_WMMA` | 未設＝關 | `1`（`server.py`） | RDNA4 多列 GEMV 快路徑（8～64 列）；`--gemv-wmma 0` 關閉 |
| `EXL3_GEMV_MAX_M` | `32` | `64`（`server.py`） | 快路徑一次處理的最大列數（上限 64） |
| `EXL3_GEMV_WMMA_TN` | `1` | `1` | 每個工作組一次算幾塊相鄰輸出（`1`／`2`／`4`）；`2`／`4` 只用於 1～4 bit 權重 |
| `EXL3_MOE_DEC_STAGES` | `15` | `15` | RDNA MoE decode 四段的遮罩（1 輸入旋轉、2 gate\|up、4 activation、8 down），只供分段計時，其他值輸出錯誤 |
| `EXL3_DEC_GROUP` | `0` | `0` | 單一 KV head 的列併成一個 program（Inkling 沒有效果） |
| `EXL3_DFLASH2_HOST_CB` | `0` | `0` | DFlash2 選擇表放系統 RAM（`--dflash2-host-cb`） |
| `EXL3_QC_STAGING_SLICED` | `0` | `0` | 量化 KV 分段搬運（`--qc-staging-sliced`） |

其餘 `EXL3_DEC_*`、`EXL3_QC_STAGING*`、`EXL3_MOE_*` 等開關見 [`doc/env_vars.md`](doc/env_vars.md)（套完補丁的上游文件）。
