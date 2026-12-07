# 模擬、老師與示範錄製（`sim/`）

這個資料夾是產生訓練資料和跑模擬評估用的程式，從訓練機上原樣複製（12/7 的狀態，也就是訓練和評估 mixS 時用的版本）。路徑裡的使用者名稱已改成 `USER`。

## 來源

底子是同事的公開 repo [yu9bryan/so101-v4-handoff](https://github.com/yu9bryan/so101-v4-handoff)（commit `70e1db7`）：V4 場景、滑軌雙臂、Fin-Ray 夾爪、IK 規劃器、錄製與轉檔流程都出自那裡。我們在上面加了雙臂協調器、疊放的閉迴路對準、接管示範、實機外觀等修改。

和同事原版比對的結果（其餘檔案和原版相同）：

| 資料夾 | 我們新增的檔案 | 我們改過的檔案 |
|---|---|---|
| `mj/` | `coord.py`（雙臂時空協調器）、`planner_orig.py`（改動前的規劃器備份） | `planner.py`、`run.py`、`scene.py` |
| `vla/` | | `convert_to_lerobot.py`、`merge_lerobot.py`、`serve_batch.py`（各幾行） |
| `bimanual/` | `aegis_arm.py`、`aegis_cbf.py`、`v4res.py`、`v4res_serial.py`、`wx_run.sh` | `cup_basket_env_cfg.py`、`oracle_cup_basket_v4.py`、`vla_record.py`、`wx_env.py`、`wx_real.py` |

- `bimanual/aegis_cbf.py` 的碰撞計算來自 [THU-RCSCT/vlsa-aegis](https://github.com/THU-RCSCT/vlsa-aegis)（MIT 授權，授權條文在本 repo 的 `aegis_real/LICENSE_vlsa-aegis`）。
- `bimanual/` 裡也留著專案早期其他任務（蓋子、長桿、箱子等）的環境與腳本，這次的杯碗入籃任務用不到。

## 各部分做什麼

- **`mj/`**：MuJoCo 裡的精確狀態規劃器，也就是老師。
  - `planner.py`：抓取姿態、IK、軌跡。
  - `run.py`：一個回合的流程、成功判定、疊杯疊碗的閉迴路對準與重抓。
  - `coord.py`：雙臂協調（先到先贏的時空規劃、延後出發、從上方越過、時間縮放、死結時後退）。
  - `scene.py`：場景與物件。
- **`bimanual/`**：Isaac Lab 的任務套件。放在 [IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial)（commit `2dd1765`）的 `src/isaaclab_tutorial/tasks/bimanual/` 底下。
  - `cup_basket_env_cfg.py`：杯碗入籃的環境（物件、籃子、相機、隨機化、實機外觀的顏色與尺寸）。
  - `oracle_cup_basket_v4.py`：把 `mj/` 的規劃器接到 Isaac 的物理上執行；也負責讓模型操作、老師接手，以及模擬評估。
  - `vla_record.py`：錄示範（三個相機影像、狀態、動作、指令）。
  - `aegis_arm.py`、`aegis_cbf.py`：模擬裡的雙臂防碰過濾器。
  - `wx_run.sh`：啟動一個 Isaac 工作的入口。
- **`vla/`**：資料與推論。
  - `convert_to_lerobot.py`、`merge_lerobot.py`：錄好的回合轉成 LeRobot 格式、合併。
  - `serve_batch.py`：批次推論伺服器，模擬評估時每張 GPU 開一個。
  - `openpi/`：openpi 的 SO-101 設定（同事原版，沒改）。
- **`layout/`、`cb3_geo.env`**：場景擺位與幾何參數（同事原版）。

## 這裡沒有的東西

- **3D 模型與機器人描述檔**：手臂、Fin-Ray 夾爪、場景的 CAD／USD／MJCF 檔沒有複製過來，它們在同事 repo 的 `cad/` 和 `third_party/`。啟動腳本裡 `MJ_SO101`、`MJ_FINRAY_DIR`、`WX_FINRAY_DIR` 這幾個變數就是指向那些檔案。
- **Isaac Sim／Isaac Lab 本體**和 openpi 的環境要自己裝。
- **訓練資料**（約 90 GB）和實機錄影沒有放上來。

所以這些程式不能下載後直接執行，要先照同事 repo 的說明把環境和模型檔備好，再把這裡的檔案蓋上去。

## 實際怎麼啟動的

啟動用的腳本在 [`../vm_scripts/`](../vm_scripts/)，常用的幾支：

| 腳本 | 用途 |
|---|---|
| `v4go.sh` | 設好路徑後呼叫 `bimanual/wx_run.sh`，所有 Isaac 工作都經過它。 |
| `recreal.sh` | 用老師錄示範（實機外觀），協調器的開關都寫在裡面。 |
| `realgen2.sh` | 16 個錄製程序 × 32 個環境錄老師示範，同時轉檔。 |
| `serve.sh` | 開推論伺服器。 |
| `evss_na.sh` | 固定 320 回合的模擬評估（不開防碰過濾器）。 |
| `pipe2b.sh` | 這次訓練和評估實際跑的流程（接管示範 → 合併 → 訓練 → 三項評估）。 |
