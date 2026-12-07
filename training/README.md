# 訓練程式（mixS）

這個資料夾是訓練 mixS 用的程式：openpi 的訓練設定、資料混合與啟動腳本、實機回合的轉換程式。

產生訓練資料的模擬、老師和錄製程式在 [`../sim/`](../sim/)，啟動它們的腳本在 [`../vm_scripts/`](../vm_scripts/)。訓練資料本身（約 90 GB）沒有放上來，所以這裡的程式可以拿自己的 LeRobot 資料重跑同樣的訓練，但不能直接重現 mixS。

## 檔案

| 檔案 | 用途 |
|---|---|
| `config_coord.py` | openpi 的訓練設定 `pi05_so101_coord`：從既有的 checkpoint 接著訓練，路徑和超參數用環境變數給。 |
| `mix_and_train.sh` | 把各批 LeRobot 資料依比例混成一個資料集，然後啟動訓練。和實際執行的步驟、設定相同，只是把路徑改成變數。 |
| `real2sim.py`、`rl.py` | 把實機錄的回合（`ep_real_*.npz`）換算成模型用的數值定義。換算公式在 repo 根目錄的 `real_adapter.py`。 |
| `openpi/openpi_215abfb.diff` | 訓練機上 openpi 相對於 commit `215abfb` 的全部修改（`git diff` 原樣）：SO-101 的基礎設定（同事寫的）、我們的 `pi05_so101_coord`、以及高解析度輸入的實驗（只有設了 `NV_TOP_RES` 才會生效，訓練 mixS 時沒有設）。 |
| `openpi/so101_policy.py` | openpi 的 SO-101 輸入輸出轉換（同事寫的，沒改）。 |
| `as_run/` | 12/6–12/7 實際在訓練機上跑的腳本原樣，只供對照：`pipe2.sh`（整條流程）、`mkpipe2b.sh`（訓練重啟時用的續跑腳本）、`recreal.sh`（錄示範）、`convx.sh`（轉成 LeRobot 格式）。裡面的路徑是訓練機上的路徑（使用者名稱改成 `USER`），而且會呼叫這個 repo 沒有的模擬程式，不能直接執行。 |

## 環境

1. 取得 [openpi](https://github.com/Physical-Intelligence/openpi)，切到 commit `215abfb`，照它的說明用 `uv sync` 裝好。
2. 在 openpi 資料夾裡套用修改，並放進 SO-101 的轉換程式：

```bash
cd openpi
git apply <這個 repo>/training/openpi/openpi_215abfb.diff
cp <這個 repo>/training/openpi/so101_policy.py src/openpi/policies/
```

`openpi_215abfb.diff` 已經包含 `config_coord.py` 的內容，不用再另外接。`config_coord.py` 單獨留著，是給已經照同事 repo 裝好基礎設定的人用的：把它接到 `src/openpi/training/config.py` 最後面即可。

SO-101 的基礎設定和 `so101_policy.py` 出自同事的公開 repo [yu9bryan/so101-v4-handoff](https://github.com/yu9bryan/so101-v4-handoff)（commit `70e1db7`）的 `sim/vla/openpi/`。

確認設定有載入：

```bash
cd openpi
uv run python -c "from openpi.training import config as C; c = C.get_config('pi05_so101_coord'); print(c.name, c.model.action_dim, c.model.action_horizon)"
```

## 資料

每一批資料都是 LeRobot v2.1 格式（30 fps，三個影像、14 維狀態與動作），由 [`../sim/vla/convert_to_lerobot.py`](../sim/vla/convert_to_lerobot.py) 產生，再用 `../sim/vla/merge_lerobot.py` 合併。

mixS 的資料組成：

| 來源 | 回合數 | 影格數 | 混入次數 |
|---|---|---|---|
| 原本的模擬示範（mixH 用的那 121 批） | 5,896 | 3,569,847 | 1 |
| 實機外觀模擬的老師示範 | 1,634 | 1,305,515 | 2 |
| 實機外觀模擬裡，mixH 先操作、老師再接手的示範 | 832 | 584,152 | 2 |
| 實機回合（ep35、44、45、47、48、50、54、57） | 8 | 10,589 | 65 |
| 合併後 | 11,348 | 8,037,466 | |

實機回合要先換算，再轉成 LeRobot 格式：

```bash
python training/real2sim.py <實機 npz 資料夾> <輸出資料夾> 00035 00044 00045 00047 00048 00050 00054 00057
python sim/vla/convert_to_lerobot.py --src <輸出資料夾> --repo so101_real8 --root <parts>/real8
```

`rl.py` 讀 npz 時只允許還原 numpy 陣列，不會執行檔案裡夾帶的其他東西。

## 訓練

```bash
OPENPI=~/openpi VLA=<這個 repo>/sim/vla \
OLD=<原本模擬資料的資料夾> NEW=<新模擬資料的資料夾> REAL=<parts>/real8 \
BASE=<mixH 的 5999 資料夾> WORK=<大容量快速磁碟> bash training/mix_and_train.sh
```

設定（和 mixH 那一輪相同）：

- 起點：mixH 的 checkpoint 5999；正規化統計沿用 `so101_cupbasket_v6`，沒有重算。
- 6000 步，學習率 2e-5（前 300 步暖身，之後 cosine 降到 1e-6），batch 128，不用 EMA。
- 動作：手臂關節與滑軌用相對目前狀態的差值，夾爪用絕對值；每段 30 步。這些在 SO-101 的基礎設定裡。
- 硬體：4 張 H100（各 80 GB），batch 平分到 4 張上。實際花了 2 小時 50 分。loss 從 0.0189 降到 0.0034。
- 每 1000 步存一次，只留最新的。一個含訓練狀態的 checkpoint 約 31 GB，存檔時新舊會同時存在。

訓練完成後，`<WORK>/ck/pi05_so101_coord/mixS/5999/` 裡的 `params` 和 `assets` 就是 Release `v3-mixS` 的內容。

## 踩過的坑

- **資料快取不要落在小磁碟**：資料集第一次載入時會建一份快取。第一次啟動時它寫在快滿的開機碟上，40 秒就因為空間不足失敗。`mix_and_train.sh` 已經把 `HF_DATASETS_CACHE` 指到 `WORK`。
- **起點換了要注意正規化**：`NV_ASSET` 要和起點 checkpoint 的 `assets/` 裡的資料夾名稱一致，否則會讀不到正規化統計。
