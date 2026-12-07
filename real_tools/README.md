# 實機資料工具（`real_tools/`）

12/6 拿到實機錄的回合之後寫的工具，從訓練機上原樣複製。用途是讓模擬看起來、量起來都像實機，以及把實機回合變成訓練資料。路徑裡的使用者名稱已改成 `USER`。

這些是當時邊做邊寫的腳本，路徑是訓練機上的路徑，沒有整理成可以直接重跑的樣子；實機錄影本身也沒有放上來。

| 類別 | 檔案 | 用途 |
|---|---|---|
| 數值換算 | `adapter.py`、`real2sim.py`、`rl.py` | 實機和模型之間的關節、夾爪數值換算（`adapter.py` 和 repo 根目錄的 `real_adapter.py` 內容相同）；`rl.py` 是只還原 numpy 陣列的安全讀檔。 |
| 讓模擬像實機 | `*_patch.py` | 對模擬程式打的修改：顏色（`realpal*`）、物件尺寸（`dims`）、擺位（`reallay`、`randlay`、`scatter`、`fixlay`）、曝光（`realexpo`）、手臂起始姿態（`homeq`）、手臂顏色（`armcol`）、把實機軌跡放進模擬重播（`playback`）。修改後的結果已經在 `../sim/` 裡。 |
| 參數檔 | `*.env`、`layout35*.json`、`chain.json` | 量到的顏色、相機位置、尺寸、擺位，以及手臂的運動鏈（`chain.json`）。訓練 mixS 用的是 `realscatD.env`。 |
| 錄示範與轉檔 | `recreal.sh`、`realgen*.sh`、`startgen.sh`、`convreal*.sh`、`convx.sh`、`stopr.sh` | 用實機外觀錄老師示範，轉成 LeRobot 格式。 |
| 訓練流程 | `pipe2.sh`、`mixr.sh`、`after_mixr*.sh` | mixS（`pipe2.sh`）和前一次小規模嘗試 mixR 的整條流程。 |
| 離線檢查 | `replay*.py`、`ana5.py` | 把實機畫面餵給模型、不接機器人的重播，以及夾爪時機的統計。主 README 裡 mixS 的重播成績就是 `replay3.py` 加 `ana5.py` 算出來的。 |
| 模擬與實機對照 | `simgrab*.py`、`simlay.py`、`simstats.py`、`tilts.py`、`wmodel.py` | 比對模擬和實機的畫面、擺位、抓取傾角、腕部相機位置。 |
| 其他 | `metachk.py`、`stale.py` | 檢查實機回合內容的小腳本。 |
