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

## 建議開 AEGIS（`aegis_real/`）

開 AEGIS 在模擬裡比較好：
- 成功率 .803 對 .759。
- 雙臂集兩手互碰 .016 對 .078，少了約 5 倍。

AEGIS 是 GitHub 上 [THU-RCSCT/vlsa-aegis](https://github.com/THU-RCSCT/vlsa-aegis) 的碰撞過濾器（CBF-QP）。`aegis_real/` 是它的實機版：
- 輸入只需要兩隻手的關節和滑軌讀數，不需要相機，也不需要知道物體位置。
- 每一步把模型給的動作稍微修正，讓兩手保持距離。
- 夾爪不會被改。
- 碰撞計算是原作者的程式，直接照抄（`aegis_cbf.py`，MIT 授權）。
- 手臂幾何是從模擬匯出的（`geom/`）。

### 安裝與自我檢查

```bash
cd aegis_real
pip install -r requirements.txt
python selftest.py
```

`selftest.py` 會把 2 個模擬回合（3,601 步，其中 1,140 步有被 AEGIS 修正）重播一次，比對每一步的輸出是否和模擬裡的 AEGIS 一樣，並量計算時間。

- 開發機上的結果：
  - 最大差異 6.6e-7 弧度。
  - 有修正的步驟平均 8.7 ms，p99 16.5 ms，最慢 22.5 ms。
  - 在 30 Hz（每步 33 ms）內。
- 實機電腦上請先跑一次，看到 `SELFTEST PASS` 再用。
- 注意：`mujoco` 必須是 3.12.0，因為 `geom/` 的模型檔綁定這個版本。

### 接到實機程式

```python
from aegis_real import AegisReal

aeg = AegisReal()                 # 啟動時建一次（會先編譯 QP，約幾秒）

# 每個新指令／新回合開始時
aeg.reset()

# 30 Hz 控制迴圈，每一步：
#   state14  = 這一步量到的 14 維狀態（和送給模型的 state 是同一個向量、同樣單位）
#   action14 = 模型這段動作裡這一步的值（每 10 步重新推論一次，照舊）
cmd14 = aeg.filter(state14, action14)
send_to_robot(cmd14)              # 送出去的是過濾後的 cmd14
```

- `state14` 一定要是**量到的**關節位置，不是上一步下的指令。
- `filter` 出錯時會直接回傳原本的動作，不會卡住控制迴圈。
- 可以讀取 `aeg.last_ms`（這一步花了幾 ms）和 `aeg.n_active`（總共修正了幾步），寫進 log。

### 上機前先確認擺位和模擬一致

AEGIS 用的手臂位置是模擬裡的擺位：
- 左、右滑軌座中心沿 x 方向相距 52.0 cm。左臂座在 x = -9.02 cm，右臂座在 x = 43.02 cm。
- 兩臂面對面。
- 滑軌行程 ±11.2 cm。
- 全部關節為 0、滑軌在 0 時，兩肩相距 47.4 cm。

如果實機擺位不一樣，AEGIS 算出的距離就會錯。檢查方法：
1. 關掉馬達扭力。
2. 用手把兩隻手臂慢慢靠近，直到夾爪或手腕快碰到。
3. 一邊印出 `aeg.min_clearance(state14)`（兩臂最近距離，單位公尺）。

快碰到時，印出的值應該在 0 附近或略小於 0。這是因為它用膠囊體包住手臂，算出來會比實際距離保守一點。如果差到 2 cm 以上，代表擺位或關節零點和模擬不一致，先不要開。

## 實機注意事項

- 不開 AEGIS 時，在 seed 7 雙臂集裡大約每 13 回合有 1 次兩手互碰（.078）。v6 是 .005。
- 開 AEGIS 時，模擬裡是 .016，但實機還沒驗證過。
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
