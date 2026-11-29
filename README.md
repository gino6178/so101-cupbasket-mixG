# so101-cupbasket-mixG：實機測試用

這是 SO-101 雙臂「把杯子／碗放進指定籃子」任務的 pi0.5 策略 **mixG**，用來做實機測試。

- 它是從 v6（checkpoint 53999）繼續訓練的。
- 架構、輸入輸出和正規化都和 v6 一樣，所以**換 checkpoint 路徑就能直接用**。
- 只支援籃子模式，不用杯架。

## 下載模型

模型放在 [Releases](../../releases) 裡，因為 GitHub 單一檔案不能超過 2 GB，所以切成 7 個檔：

- `deploy_mixG.tar.part00` 到 `part06`，合起來 12,440,801,280 bytes。
- `deploy_mixG.md5`：整包和每一個分檔的 md5。

把 7 個分檔和 `deploy_mixG.md5` 下載到同一個資料夾，再把本 repo 的 `join.ps1` 或 `join.sh` 放進去。

Windows：

```powershell
powershell -ExecutionPolicy Bypass -File join.ps1
```

Linux：

```bash
bash join.sh
```

腳本會做三件事：
1. 把分檔接回 `deploy_mixG.tar`。
2. 檢查 md5，正確值是 `777913897ba44e469957c1d9196c67fe`。
3. 解開成 `5999/` 資料夾，裡面有：
   - `5999/params`：模型參數。
   - `5999/assets/so101_cupbasket_v6/norm_stats.json`：正規化統計，沿用 v6 的，沒有改。

## 換上實機

把實機程式裡 v6 的 checkpoint 路徑換成解開後的 `5999` 資料夾即可。

- **openpi config**：用 `pi05_so101_coord` 或 v6 的 `pi05_so101_cupbasket_slide`。兩者的模型和資料轉換完全一樣，只差訓練資料設定。
- **正規化 asset 名稱**：`so101_cupbasket_v6`。
- **輸入：三張影像**，會被縮成 224×224：
  - `top`：D435 俯視
  - `wrist_left`
  - `wrist_right`
- **輸入：14 維狀態**：
  - 左手 6 維：pan、lift、elbow、wrist_flex、wrist_roll、gripper，單位弧度。
  - 右手 6 維，順序同左手。
  - 最後 2 維是左、右滑軌位置，單位公尺。
- **輸入：語音指令轉成的英文句子**，例如 `Put the red cup in the green basket. Place the pink bowl into the white basket.`
- **輸出**：每次推論出一段 14 維的絕對目標動作（關節、夾爪、滑軌），30 Hz。
  - **每段只執行前 10 步就重新推論，請維持 10 步，不要改小。**
  - 測過改成每 5 步重新推論：成功率從 .766 掉到 .648，而且更慢。

## 模擬成績

條件：
- 物理參數已修正，模擬步數 substeps 8，杯子不會再互相穿透。
- 共 320 回合：seed 5/6 各 64 回合，加上 seed 7 的 192 回合雙臂佈局。
- 時間是成功回合的平均完成時間；碰撞是兩手互碰的回合比例。

實機程式目前沒有 AEGIS 碰撞過濾器，所以**「mixG 不開 AEGIS」那一列才是實機會看到的情況**。

seed 5/6，128 回合：

| 模型 | 只有單臂動 | 雙臂同時動 | 合併 |
|---|---|---|---|
| v6 | .774，32.7 秒 | .705，51.2 秒，碰撞 0 | .750 |
| mixG 開 AEGIS | .845，36.0 秒 | .795，40.9 秒，碰撞 .023 | .828 |
| **mixG 不開 AEGIS** | **.821，34.6 秒** | **.705，36.5 秒，碰撞 0** | **.781** |

seed 7 雙臂集，192 回合：

| 模型 | 成功 | 時間 | 碰撞 |
|---|---|---|---|
| v6 | .703 | 51.5 秒 | .005 |
| mixG 開 AEGIS | .786 | 41.6 秒 | .016 |
| **mixG 不開 AEGIS** | **.745** | **40.8 秒** | **.078** |

全部 320 回合合計：

| 模型 | 成功率 |
|---|---|
| v6 | .722 |
| mixG 開 AEGIS | .803 |
| mixG 不開 AEGIS | .759 |

## 實機注意事項

- 不開 AEGIS 時，在 seed 7 雙臂集裡大約每 13 回合有 1 次兩手互碰（.078）。v6 是 .005。
- 建議第一輪先測只有單臂動的指令，也就是兩個物品在同一邊。
- 再測雙臂同時動的回合。測的時候先用低速或 dry run，手放在急停上。

## 已知的失敗類型（模擬，mixG 不開 AEGIS 的 77 個失敗回合）

一個回合可以同時屬於多種類型。

- **夾著東西卡住、手停在半空**：35 回合。
- **杯子／碗倒了**：33 回合。倒了之後策略不會重抓。
- **手幾乎沒動**：13 回合。
- **放到籃子旁邊但沒進去**：9 回合。
- **模擬器彈飛物品**：3 回合。

## 訓練方式（摘要）

- 從 v6 開始，在協調器老師（兩手保持 2 cm 安全距離）的示範上做 DAgger（Ross et al., 2011）。
- 先在原本的模擬器上訓練出 mixC。
- 再在修正物理後的模擬器上加一輪 DAgger 資料，訓練 6000 步，得到 mixG。
- 學習率 2e-5，batch 128。

模型基於 Physical Intelligence 的 [openpi](https://github.com/Physical-Intelligence/openpi) pi0.5。使用時請一併遵守 openpi 與其底層模型（PaliGemma / Gemma）的授權條款。
