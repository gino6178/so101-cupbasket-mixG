# 文件（`docs/`）

12/6 寫的報告和簡報，原樣放上來。**全部都是在 mixS 訓練完成之前寫的**，所以裡面沒有 mixS 的成績；mixS 的結果請看 repo 首頁的 README。

## 簡報（英文，決賽用）

| 檔案 | 說明 |
|---|---|
| `BiNest_final_presentation_EN_v4.pptx`／`.pdf` | **最新版**。18 頁主簡報加 13 頁附錄，照評分項目分四段。 |
| `BiNest_final_presentation_EN_v3.pptx`／`.pdf` | 上一版，頁數相同，第二段（技術實現）的編排不同。 |
| `BiNest_final_presentation_EN_v2.pptx`／`.pdf` | 21 頁主簡報加 12 頁附錄。 |
| `BiNest_final_presentation_EN.pptx`／`.pdf` | 第一版，29 頁，偏論文口頭報告的寫法。 |

## 報告（中文）

| 檔案 | 說明 |
|---|---|
| `BiNest_report_ICRA_20261206.pdf` | 雙欄論文格式，12 頁。每項技術都有公式和演算法。原始檔在 `BiNest_ICRA_src/`。 |
| `BiNest_report_paper_20261206.pdf` | 論文體例的成果報告，12 頁，公式較少。 |
| `BiNest_finals_report_draft_20261206.pdf` | 對照決賽評分項目的報告草稿，10 頁。 |
| `so101_sim2real_paper_20261206.pdf` | 用少量實機示範校準模擬的過程與量測，11 頁。 |
| `so101_tech_summary_20261206.pdf` | 技術彙整，7 頁。 |

## 產生這些文件的原始檔

- `BiNest_ICRA_src/`：`binest.tex` 和用到的三張圖，用 XeLaTeX 編譯。
- `BiNest_deck_src/`：簡報的產生程式（pptxgenjs）。`build4.js` 加 `extra3.js`、`extra4.js` 產生 v4；`mkeq.py` 把公式轉成圖（`eq/`）；`img/` 是簡報用的圖。
- `make_paper.py`、`make_final.py`、`make_pdf.py`：其餘三份中文 PDF 的產生程式（reportlab）。

這些程式裡的路徑是當時那台電腦上的路徑（使用者名稱改成 `USER`），圖檔和字型的位置要自己改才能重跑。

## 已知還沒補或要更正的地方

- **簡報裡的方括號是待填欄位**：實機閉迴路的成功次數、Jetson 上的推論時間、部署用的裝置與程式架構、指令輸入方式、現場展示用的 checkpoint 等，寫文件時都還沒有量到或確定。
- **沒有 mixS**：簡報和報告裡「真機外觀這一輪」都寫成進行中。
- **一個用詞要改**：簡報寫訓練是「FSDP on 4 × H100」，實際上是把 batch 平分到 4 張 GPU，沒有用 FSDP。
- **所有成績都是模擬或離線重播**，文件裡沒有實機閉迴路的結果。
