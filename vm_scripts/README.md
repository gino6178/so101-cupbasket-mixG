# 訓練機上的腳本（`vm_scripts/`）

訓練機家目錄裡所有的 `.sh` 和 `.py`，原樣複製（約 210 個檔）。路徑裡的使用者名稱已改成 `USER`。

**這是工作過程的原始紀錄，不是整理過的工具。** 檔名很短、沒有統一的介面，路徑都寫死成訓練機上的位置，其中不少是做完就沒再用的一次性實驗。放上來是為了讓每一個數字都查得到當時是怎麼跑的。

和 mixS 直接有關的：

| 腳本 | 用途 |
|---|---|
| `pipe2b.sh`、`mkpipe2b.sh` | 這次訓練與評估實際跑的流程，以及產生它的腳本。 |
| `recreal.sh`、`realgen2.sh`、`convreal2.sh` | 用實機外觀錄老師示範並轉檔。 |
| `v4go.sh` | 所有 Isaac 工作的共同入口。 |
| `serve.sh` | 開推論伺服器。 |
| `evss_na.sh`、`evss_ae.sh` | 固定 320 回合的評估，不開／開防碰過濾器。 |
| `evsplit.py` | 把評估結果分成單臂、雙臂、合計。 |
| `train.sh`、`mixmerge.sh`、`openpi_inst.sh`、`config_coord.py` | 之前各輪用的訓練啟動、資料合併、openpi 安裝與設定。 |

其餘大致分成幾類：

- **各輪 DAgger 與資料收集**：`dag*.sh`、`rec*.sh`、`conv*.sh`、`redag.sh`、`topup.sh`。
- **評估**：`ev*.sh`、`nestev*.sh`、`h9rq.sh`、`kcq.sh`、`zeval.sh`。
- **統計與失敗分析**：`failcat*.py`、`fcat.py`、`whyfail.py`、`posfail.py`、`scan*.py`、`slip.py`、`tdist.py`、`trana.py`、`*_sum.py`、`zsum.py`。
- **對模擬程式打的修改**：`*_patch.py`、`patch_*.py`（結果已經在 `../sim/` 裡）。
- **試過但沒有採用的方法**：DSRL（`dsrl*`、`evdsrl*`、`steer*`、`serve_noise_patch.py`）、πRL（`pirl_*`、`rlinf_setup.sh`、`rl*.sh`）、RECAP（`rc*.sh`、`recap_so101_patch.py`、`convert_to_lerobot_rc.py`）、Spatial Forcing（`sla_*.sh`）、高解析度輸入（`hx_patch.py`、`op_patch.py`）。這幾項的成績都沒有比原本的模型好。
- **更早期的殘差強化學習**：`v4res*.py`、`v4res_run.sh`、`task_residual_mn.sh`、`res_eval2.sh`。
- **影片與雜項**：權重平均（`soup*`）、`vid*.sh`、`polvid.sh`、`comp*.sh`、`ckprune.sh`、`keepck.sh`、`kill*.sh`、`stop6.sh`。
