"""make_pdf.py <out pdf>: technical summary (Traditional Chinese) of the SO-101 cup/bowl-to-basket work, state of 12/6."""
import sys, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from PIL import Image as PI

pdfmetrics.registerFont(TTFont("JH", "C:/Windows/Fonts/msjh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("JHB", "C:/Windows/Fonts/msjhbd.ttc", subfontIndex=0))
INK, MUTE, ACC, LINE, SOFT = colors.HexColor("#1b1f24"), colors.HexColor("#5b6470"), colors.HexColor("#0b5cad"), colors.HexColor("#c9d1da"), colors.HexColor("#f2f5f8")
P = ParagraphStyle("p", fontName="JH", fontSize=9.6, leading=15.5, textColor=INK, alignment=TA_LEFT, wordWrap="CJK", spaceAfter=3)
B = ParagraphStyle("b", parent=P, leftIndent=11, bulletIndent=1, spaceAfter=1.5)
H1 = ParagraphStyle("h1", fontName="JHB", fontSize=14, leading=20, textColor=ACC, spaceBefore=10, spaceAfter=5, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="JHB", fontSize=11, leading=16, textColor=INK, spaceBefore=7, spaceAfter=3, keepWithNext=1)
T0 = ParagraphStyle("t0", fontName="JHB", fontSize=20, leading=27, textColor=INK, spaceAfter=2)
SUB = ParagraphStyle("sub", parent=P, textColor=MUTE, fontSize=9.5)
C = ParagraphStyle("c", parent=P, fontSize=8.6, leading=12.6, spaceAfter=0)
CH = ParagraphStyle("ch", parent=C, fontName="JHB")
CAP = ParagraphStyle("cap", parent=P, fontSize=8.4, leading=12, textColor=MUTE, spaceAfter=8)
W = A4[0] - 36 * mm
S = "D:/NV_comp/real/so101_real_20261206_ep35/sheets/"
S44 = "D:/NV_comp/real/so101_real_20261206_keep_ep44-58/sheets/"
story = []


def p(t): story.append(Paragraph(t, P))
def h1(t): story.append(Paragraph(t, H1))
def h2(t): story.append(Paragraph(t, H2))
def bl(items):
    for t in items: story.append(Paragraph(t, B, bulletText="•"))
    story.append(Spacer(1, 3))
def tb(rows, widths, head=True):
    data = [[Paragraph(str(c), CH if (head and i == 0) else C) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if head else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head: st += [("BACKGROUND", (0, 0), (-1, 0), SOFT), ("LINEBELOW", (0, 0), (-1, 0), 0.8, MUTE)]
    t.setStyle(TableStyle(st)); story.append(t); story.append(Spacer(1, 7))
def fig(path, cap, frac=1.0, maxh=95 * mm):
    if not os.path.exists(path):
        story.append(Paragraph(f"（圖檔不存在：{path}）", CAP)); return
    w0, h0 = PI.open(path).size; w = W * frac; h = w * h0 / w0
    if h > maxh: h = maxh; w = h * w0 / h0
    story.append(KeepTogether([Image(path, width=w, height=h), Paragraph(cap, CAP)]))


story.append(Paragraph("SO-101 雙臂杯碗入籃：技術彙整", T0))
story.append(Paragraph("狀態日期 2026-12-06（台灣時間晚間）｜內容：系統與訓練流程、實機落差分析、模擬對齊方法、目前進行中的訓練", SUB))
story.append(Spacer(1, 6))

h1("1. 一頁摘要")
bl(["<b>目標：</b>一個 pi0.5 模型控制兩隻 SO-101 手臂，依語言指令把杯子、碗放進指定的籃子，比同仁的 v6 更快、手臂互撞更少、兩臂可同時動作。",
    "<b>模擬裡最好的模型是 mixH：</b>固定 320 回合評估，單臂 .881、雙臂 .835、合計 .847（v6 為 .774／.703／.722）。之後 8 次改進嘗試在模擬裡都沒有贏過它。",
    "<b>實機問題：</b>mixH 在實機上夾不到。用實機畫面離線重播，IK 開始閉合夾爪時 mixH 只有 1/19 次跟著閉合。",
    "<b>今天的工作：</b>把模擬逐項對到實機，包含顏色、頂部相機位姿、桌面擺放、物件尺寸、夾取姿勢、指令用詞，並做出「同場景、同關節角」的重疊比對工具。頂部相機整段動作可重疊到幾個像素內；腕部相機仍有 7–12 像素偏移。",
    "<b>進行中：</b>用對齊後的模擬產 1600 回合老師示範，接著收學生接管的補救資料，再和 8 個實機回合、原本的模擬資料一起訓練新版（暫稱 mixS）。預計台灣時間 12/7 凌晨 2–3 點出結果。"])

h1("2. 系統")
tb([["項目", "內容"],
    ["手臂", "兩隻 SO-101（各 5 軸＋夾爪），各自裝在一條直線滑軌上；Fin-Ray 軟性夾爪"],
    ["相機", "頂部 RealSense D435（輸入 320×180）；左右腕部相機各一（224×168）"],
    ["物件", "3 個杯子（紅、黃、藍）、3 個碗（紅、粉、水綠）、3 個籃子（白、深藍、綠）"],
    ["模型", "pi0.5（openpi）。輸入：3 張影像＋14 維狀態（左 5 軸＋夾爪、右 5 軸＋夾爪、兩條滑軌）＋文字指令。輸出：30 步的動作序列，每執行 10 步重新推論一次"],
    ["模擬", "Isaac Lab 負責渲染與物理；MuJoCo 上的規劃器當「老師」，產生示範並在學生失誤時接管"],
    ["老師 v9", "雙臂協調規劃＋閉迴路疊杯（杯底對準下方杯口 2 mm 內才放）。固定 320 回合成功率 .98／.96／.96"]], [0.16, 0.84])

h1("3. 訓練與評估流程")
h2("3.1 資料怎麼來")
bl(["<b>老師示範：</b>規劃器在隨機場景完成任務，錄下影像、關節狀態、指令與動作。",
    "<b>學生接管（DAgger）：</b>讓學生模型自己開 2–30 秒，再由老師從學生造成的狀態接手完成。這類資料教模型「偏掉之後怎麼救回來」，是 mixG、mixH 進步的主要來源。",
    "<b>混合訓練：</b>把歷次資料合併，從上一版權重微調 6000 步（學習率 2e-5、批次 128、4 張 H100，每步約 1.5 秒，約 2.5 小時）。"])
h2("3.2 評估方式")
p("固定的 320 個模擬回合，不開安全護欄（AEGIS），每次都分「只動一隻手臂的回合」與「兩臂同時動作的回合」報告。")
tb([["模型", "單臂（84）", "雙臂（236）", "合計（320）", "備註"],
    ["v6（同仁基準）", ".774", ".703", ".722", "成功回合平均 46.2 秒"],
    ["mixG", ".821", ".737", ".759", "修正模擬後的 DAgger 一輪"],
    ["mixH（12/1）", ".905", ".801", ".828", "加入閉迴路疊杯老師的接管資料"],
    ["mixH（12/5 重測）", ".881", ".835", ".847", "同一模型重跑，成功回合平均 37.1 秒"],
    ["老師 v9", ".98", ".96", ".96", "模仿學習的上限參考"]], [0.24, 0.14, 0.14, 0.14, 0.34])
h2("3.3 mixH 之後試過、但沒有變好的方法")
tb([["方法", "合計成功率", "說明"],
    ["448 解析度輸入（mixI）", ".738", "對準誤差沒有改善"],
    ["針對疊放事件的 DAgger（mixJ）", ".756", "疊杯成功率仍低"],
    ["失敗狀態補救的 DAgger（mixK）", ".763", "—"],
    ["DSRL（在凍結模型的雜訊空間做強化學習）", ".57–.69", "比較基準 .85"],
    ["RECAP（RLinf 官方實作）", ".781", "比較基準 .816（同一評估路徑）"],
    ["Spatial Forcing 輔助損失", ".766", "比較基準 .847，配對檢定 p=.007"],
    ["mixR（混入 6 個實機回合）", ".772", "模擬變差，但實機畫面重播大幅改善，見第 4 節"]], [0.42, 0.16, 0.42])
p("另外 πRL（RLinf 的 PPO 微調）也試過，同樣沒有超過 mixH。共同現象：從 mixH 再微調，訓練損失會下降，但閉迴路成功率不升反降。")

h1("4. 實機資料與落差分析")
h2("4.1 手上的實機資料")
tb([["批次", "回合", "內容", "備註"],
    ["ep24–33", "10（8 成功）", "單臂把一個碗放進籃子", "籃子是青色與深藍（後來換掉）；夾取近垂直"],
    ["ep35", "1", "左臂把黃杯放進白籃", "籃子換成綠、深藍、白；今天對齊的主要依據"],
    ["ep44–58", "9", "每回合兩個任務、兩臂各搬一個碗", "最新；籃子位置與角度每回合不同；夾取傾角 42°"]], [0.14, 0.16, 0.34, 0.36])
p("這些都是實機 IK 規劃器驅動的示範，不是模型控制的回合。模型自己控制實機時的錄影目前還沒有。")
h2("4.2 數值轉接（部署時必須做）")
bl(["<b>關節零點慣例：</b>實機資料的關節角 = 模型用的關節角 - DQ，DQ =（0, 0, -0.1117, 0, 0.0128）弧度（肘、腕旋轉兩軸）。不換算的話夾爪尖端位置差約 3 cm。",
    "<b>夾爪範圍：</b>實機張開讀值約 0.28、夾住時約 -0.165；模擬是 0.40 與 -0.34，需要分段比例換算。",
    "已寫成 real_adapter.py（狀態進模型前、動作送實機前各轉一次）。"])
h2("4.3 離線重播：把實機畫面餵給模型，看它輸出什麼")
tb([["模型", "IK 開始閉合時模型也開始閉合", "搬運途中保持閉合"],
    ["mixH（只加數值轉接）", "1/19", ".89"],
    ["mixR（混入 6 個實機回合 ×100）", "19/19（沒看過的兩回合 5/5）", "1.00"]], [0.4, 0.34, 0.26])
p("結論：少量實機資料就能讓模型在實機畫面上做出正確的夾取決策，但這是離線重播，不等於實機閉迴路成功；同時模擬成績下降（.847 → .772）。")
h2("4.4 量到的模擬／實機落差")
tb([["項目", "實機", "原本的模擬", "處理"],
    ["籃子顏色", "綠、深藍、白", "紫、淺綠、白", "已改"],
    ["顏色鮮豔度", "飽和、桌布純黑", "發白、桌布深灰", "已改（見 5.1）"],
    ["頂部相機", "比設計位置近 5 cm、高 4 cm", "設計位置", "已改（見 5.2）"],
    ["籃子擺放", "位置、角度、順序每回合不同", "固定排成一排", "已改（見 5.3）"],
    ["物件尺寸", "杯口 58 mm、碗口 92 mm、籃內長 189 mm", "50、80、180 mm", "已改（見 5.4）"],
    ["夾取傾角", "早期 20°，最新 42°", "碗 42°、杯 52°", "照最新實機，維持原設定"],
    ["指令用詞", "深藍籃叫 violet、水綠碗叫 blue", "violet 指紫色籃；水綠碗叫 aqua／mint", "已改：深藍籃沿用 violet，碗以 blue 為主"],
    ["關節追蹤誤差", "指令與讀值差中位數 0.106 弧度", "0.030 弧度", "未處理"],
    ["腕部相機視角", "—", "偏 7–12 像素；停靠姿勢偏 25–45 像素", "未解決（見 5.6）"]], [0.17, 0.33, 0.28, 0.22])

h1("5. 模擬對齊的方法與結果")
h2("5.1 顏色")
bl(["<b>根因：</b>渲染器把表面顏色當線性值再轉成 sRGB 顯示，而原本的程式把色票值套 1.0–2.2 的隨機次方。次方接近 1 時，畫面顏色變成色票的約 0.45 次方，整體發白。",
    "<b>做法：</b>直接從實機頂部畫面量每個物件的顏色（色相分群取中位數），次方固定在 2.2 附近（1.9–2.5），飽和度、色相、亮度的隨機幅度收窄；桌布反射率從 0.012–0.07 降到 0.002–0.012。",
    "光影、色溫、曝光、雜訊、模糊等影像層增強全部保留。"])
tb([["物件", "紅", "粉", "水綠", "黃", "藍", "綠籃", "深藍籃"],
    ["實機量到的 sRGB", ".50 .04 .04", ".96 .77 .84", ".37 .78 .75", ".70 .59 .06", ".01 .35 .57", ".25 .53 .27", ".07 .11 .21"]], [0.2, 0.11, 0.115, 0.115, 0.115, 0.115, 0.115, 0.115])
h2("5.2 頂部相機位姿")
bl(["<b>對應點：</b>實機 ep35 中左臂夾著黃杯移動的那段，用關節角正向運動學算出夾爪尖端的 3D 位置，對應畫面裡黃色色塊的中心；再加上兩個定位標籤。",
    "<b>求解：</b>限制相機不滾轉、焦距用 D435 的 69°，解出相機位置與朝向。重投影誤差 2.7 像素。焦距從這些點解不出來（解會發散），所以沿用規格值。",
    "<b>驗證：</b>模擬用新位姿渲染，標籤落在 (72.9, 147.2)／(234.0, 150.4)，實機是 (71.5, 148.8)／(234.8, 150.9)。"])
h2("5.3 桌面擺放")
bl(["<b>不靠相機的量法：</b>直接用關節角算每次夾取與放下時夾爪尖端的位置，就知道物件和籃子實際在哪。早期實機回合的籃子排比模擬往後約 15 cm，物件都在籃子前方。",
    "<b>使用者確認實機會任意擺放</b>，所以模擬改成三個籃子各自隨機位置與角度（中心左右 12 cm、前後 62 cm 的範圍，角度 ±34°，彼此至少隔 2 cm），杯碗放在任何空位。",
    "最新 9 個實機回合的 27 個籃子位置，25 個落在這個範圍內，另外 2 個超出不到 3 cm。"])
h2("5.4 物件尺寸（用影像估計）")
tb([["物件", "實機估計", "模擬原值", "估法"],
    ["杯子", "杯口直徑約 58 mm、高約 60 mm", "50 mm、55 mm", "腕部近拍的輪廓擬合＋頂部畫面，兩者一致"],
    ["碗", "碗口直徑約 92 mm、高約 35 mm", "80 mm、35 mm", "頂部畫面輪廓擬合"],
    ["籃子", "內長約 189 mm", "180 mm", "頂部畫面方盒擬合；寬與壁高分不開，沿用原值"]], [0.12, 0.33, 0.18, 0.37])
p("交叉驗證：實機兩個碗並排剛好塞滿一個籃子（2×92 mm 小於 189 mm）。誤差約半徑 ±2 mm、高度 ±5 mm。套用後，同樣關節角下模擬杯子在腕部畫面的直徑是 57.1 像素，實機 56.7 像素。")
h2("5.5 夾取姿勢")
tb([["資料", "夾爪傾角（中位數）", "相機側抬高（中位數）"],
    ["實機 ep24–35", "20°", "15°"],
    ["實機 ep44–58（最新）", "42°", "38°"],
    ["模擬老師原設定", "48°（碗 42°、杯 52°）", "42°"]], [0.4, 0.3, 0.3])
p("使用者指示照最新實機資料，所以模擬老師維持原設定。規劃器可用參數把傾角降到 20° 左右，但規劃時間會變 4–5 倍。")
h2("5.6 同場景重建與關節重播")
bl(["<b>同場景重建：</b>從實機第 1 張畫面量出 3 個籃子與 6 個杯碗的座標，模擬照同一組座標擺放、手臂停在同樣姿勢、關閉所有隨機化後渲染。",
    "<b>關節重播：</b>模擬手臂每一步都擺到實機當時的關節角，再渲染三個相機，可逐格和實機重疊比對。",
    "<b>結果：</b>頂部相機整段都疊得上。左腕作業中內容相同，但模擬的夾爪高約 12 像素、遠處物件偏約 7 像素，兩者方向相反，不是單純轉相機能修。停靠姿勢時兩腕都差 25–45 像素，原因未定。"])
fig(S + "exact_top.jpg", "圖 1　同場景重建：左上實機、右上模擬、左下各 50% 疊合、右下實機畫面加模擬輪廓線。", 1.0, 98 * mm)
fig(S + "pb2sum_wristL.jpg", "圖 2　關節重播的左腕畫面（每列：實機｜模擬｜50% 疊合）。套用實機尺寸後杯子大小一致，位置仍有固定偏移。", 0.78, 150 * mm)
fig(S + "scat_top.jpg", "圖 3　實機（最左）與任意擺放設定下的模擬畫面（右三欄）。", 1.0, 70 * mm)
fig(S44 + "ep44_58_top0.jpg", "圖 4　最新 9 個實機回合的起始畫面：籃子順序、位置、角度各不相同。", 1.0, 100 * mm)
h2("5.7 過程中另外發現的事")
bl(["模擬每回合頂部相機的前 3 張畫面顯示的是重置前的舊場景（相機延遲模型造成，舊資料也有），約佔每回合 0.5%。",
    "模擬兩個定位標籤渲染成同一個編號，實機是 0 和 1。",
    "實機關節的追蹤誤差是模擬的 3.5–4 倍，目前沒有便宜的修法。"])

h1("6. 進行中：新資料與新模型（mixS）")
tb([["資料", "數量", "設定與狀態"],
    ["新模擬老師示範", "1600 回合", "實機顏色、尺寸、頂部相機、任意擺放、42° 夾法、實機用詞。老師成功率約 93–94%。產生中"],
    ["新模擬學生接管", "目標 800 回合", "由 mixH 當學生在新外觀模擬裡開 2–30 秒後老師接管。老師資料產完後自動開始"],
    ["實機回合", "8 個訓練、2 個留出", "ep35 與 ep44–58；ep52、ep58 不進訓練，當驗證"],
    ["原本的模擬資料", "5896 回合", "保留疊杯與補救行為"]], [0.2, 0.18, 0.62])
bl(["<b>混合比例（依畫面數）：</b>舊模擬約 50%、新模擬約 40%、實機約 10%。這個比例是判斷，沒有實驗依據。",
    "<b>訓練：</b>從 mixH 微調 6000 步，和 mixH、mixR 同一配方。",
    "<b>評估三項：</b>實機畫面離線重播（含留出的 2 回合，並和 mixH 比）、新外觀模擬的閉迴路成功率（新模型與 mixH 用同一批場景）、原本的固定 320 回合。",
    "<b>時程：</b>接管資料最多 2 小時、合併約 20 分鐘、訓練約 2.5 小時、評估約 1.5 小時，預計台灣時間 12/7 凌晨 2–3 點出結果。機器被雲端回收或登入過期會再延後。"])
p("要注意：接管資料用的學生是 mixH，它沒看過新外觀，失誤型態可能和新模型不同。若第一版結果顯示補救能力不足，下一步是用新模型自己當學生再收一輪。")

h1("7. 尚未解決的問題")
bl(["<b>腕部相機：</b>作業中 7–12 像素的固定偏移與停靠姿勢的大偏差，需要腕部相機的安裝位置或型號資料，或更多實機回合才能解。",
    "<b>沒有模型控制實機的錄影：</b>目前所有實機驗證都是離線重播，無法確認閉迴路時真正卡在哪。",
    "<b>物件尺寸是影像估計：</b>用尺量一次可以取代；籃子的寬與壁高尚未確認。",
    "<b>實機追蹤誤差大：</b>模擬的手臂跟得比實機緊。",
    "<b>從 mixH 微調在模擬裡常變差：</b>mixS 在舊場景的成績可能低於 mixH，要看的是新外觀模擬與實機畫面上的表現。"])

h1("8. 檔案位置")
tb([["內容", "位置"],
    ["實機資料與比對圖", "D:\\NV_comp\\real\\so101_real_20261206_ep24-33、…_ep35、…_keep_ep44-58"],
    ["對齊工具與設定檔", "D:\\NV_comp\\real\\so101_real_20261206_ep35\\tools（相機校正 topcal.py、尺寸估計 cupfit2.py／topfit.py／bowlfit.py、腕部相機模型 wmodel.py、姿勢量測 tilts.py、設定檔 realscatD.env）"],
    ["部署用數值轉接", "D:\\NV_comp\\deploy\\real_adapter.py"],
    ["模型權重", "mixH：GitHub so101-cupbasket-mixG 的 v2-mixH 發行版；mixR、mixS：雲端機器 t4 的開機碟"],
    ["新模擬資料", "t4 開機碟 ~/v4w/lerobot/so101_coord_real2_*（老師）、so101_coord_dagr1_*（接管）"]], [0.22, 0.78])


def deco(c, d):
    c.saveState(); c.setFont("JH", 8); c.setFillColor(MUTE)
    c.drawString(18 * mm, 10 * mm, "SO-101 雙臂杯碗入籃　技術彙整　2026-12-06"); c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{d.page}")
    c.restoreState()


doc = SimpleDocTemplate(sys.argv[1], pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=17 * mm,
                        title="SO-101 雙臂杯碗入籃：技術彙整", author="")
doc.build(story, onFirstPage=deco, onLaterPages=deco)
print("PDF_OK", sys.argv[1], os.path.getsize(sys.argv[1]))
