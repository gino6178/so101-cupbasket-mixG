"""make_paper.py <out pdf>: the 12/6 technical summary rewritten in the form of a paper (Traditional Chinese)."""
import sys, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from PIL import Image as PI

pdfmetrics.registerFont(TTFont("MING", "C:/Windows/Fonts/mingliu.ttc", subfontIndex=1))
pdfmetrics.registerFont(TTFont("JH", "C:/Windows/Fonts/msjh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("JHB", "C:/Windows/Fonts/msjhbd.ttc", subfontIndex=0))
INK, MUTE, LINE, SOFT = colors.HexColor("#111111"), colors.HexColor("#555555"), colors.HexColor("#9aa3ad"), colors.HexColor("#eef1f4")
W = A4[0] - 44 * mm
P = ParagraphStyle("p", fontName="MING", fontSize=10.3, leading=16.2, textColor=INK, alignment=TA_JUSTIFY, wordWrap="CJK", firstLineIndent=20.6, spaceAfter=2.5)
P0 = ParagraphStyle("p0", parent=P, firstLineIndent=0)
TT = ParagraphStyle("tt", fontName="JHB", fontSize=17, leading=24, alignment=TA_CENTER, textColor=INK, spaceAfter=4)
AU = ParagraphStyle("au", fontName="JH", fontSize=9.5, leading=14, alignment=TA_CENTER, textColor=MUTE, spaceAfter=8)
AB = ParagraphStyle("ab", parent=P0, fontSize=9.6, leading=15, leftIndent=9 * mm, rightIndent=9 * mm)
H1 = ParagraphStyle("h1", fontName="JHB", fontSize=12.5, leading=18, textColor=INK, spaceBefore=11, spaceAfter=4, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="JHB", fontSize=10.6, leading=16, textColor=INK, spaceBefore=6, spaceAfter=2, keepWithNext=1)
C = ParagraphStyle("c", fontName="MING", fontSize=8.9, leading=12.6, textColor=INK, wordWrap="CJK")
CH = ParagraphStyle("ch", parent=C, fontName="JHB", fontSize=8.6)
CAP = ParagraphStyle("cap", fontName="JH", fontSize=8.8, leading=13, textColor=INK, alignment=TA_LEFT, wordWrap="CJK", spaceBefore=3, spaceAfter=3, keepWithNext=1)
CAPF = ParagraphStyle("capf", parent=CAP, keepWithNext=0, spaceAfter=9)
EQ = ParagraphStyle("eq", fontName="JH", fontSize=9.8, leading=15, alignment=TA_CENTER, textColor=INK, spaceBefore=2, spaceAfter=5)
RF = ParagraphStyle("rf", parent=P0, fontSize=8.9, leading=13.2, leftIndent=17, firstLineIndent=-17, alignment=TA_LEFT)
S = "D:/NV_comp/real/so101_real_20261206_ep35/sheets/"
S44 = "D:/NV_comp/real/so101_real_20261206_keep_ep44-58/sheets/"
story = []
nt = [0]; nf = [0]


def p(t, first=True): story.append(Paragraph(t, P if first else P0))
def h1(t): story.append(Paragraph(t, H1))
def h2(t): story.append(Paragraph(t, H2))
def eq(t): story.append(Paragraph(t, EQ))
def tb(cap, rows, widths):
    nt[0] += 1
    data = [[Paragraph(str(c), CH if i == 0 else C) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK), ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6)]))
    story.append(Paragraph(f"<font name='JHB'>表 {nt[0]}</font>　{cap}", CAP)); story.append(t); story.append(Spacer(1, 8))
def fig(path, cap, frac=1.0, maxh=95 * mm):
    nf[0] += 1; w0, h0 = PI.open(path).size; w = W * frac; h = w * h0 / w0
    if h > maxh: h = maxh; w = h * w0 / h0
    im = Image(path, width=w, height=h); im.hAlign = "CENTER"
    story.append(KeepTogether([Spacer(1, 4), im, Paragraph(f"<font name='JHB'>圖 {nf[0]}</font>　{cap}", CAPF)]))


def pipeline():
    nf[0] += 1; d = Drawing(W, 150)
    def box(x, y, w, h, lines, fill=SOFT):
        d.add(Rect(x, y, w, h, fillColor=fill, strokeColor=INK, strokeWidth=0.7, rx=3, ry=3))
        for i, t in enumerate(lines):
            d.add(String(x + w / 2, y + h - 13 - i * 11.5, t, fontName="JHB" if i == 0 else "JH", fontSize=8.2 if i == 0 else 7.4, textAnchor="middle", fillColor=INK))
    def arr(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=INK, strokeWidth=0.8))
        import math
        a = math.atan2(y2 - y1, x2 - x1); s = 4.5
        d.add(Polygon([x2, y2, x2 - s * math.cos(a - 0.45), y2 - s * math.sin(a - 0.45), x2 - s * math.cos(a + 0.45), y2 - s * math.sin(a + 0.45)], fillColor=INK, strokeColor=INK))
    bw = (W - 4 * 14) / 5; y1 = 88; hh = 56
    xs = [i * (bw + 14) for i in range(5)]
    box(xs[0], y1, bw, hh, ["實機示範", "IK 規劃器驅動", "影像＋關節角＋指令", "共 20 回合"], colors.white)
    box(xs[1], y1, bw, hh, ["落差量測", "正向運動學、PnP", "輪廓擬合、色彩統計", "（第 5 節）"])
    box(xs[2], y1, bw, hh, ["模擬校準", "顏色、相機、擺放", "幾何、姿勢、用詞", "（第 6 節）"])
    box(xs[3], y1, bw, hh, ["重疊驗證", "同場景重建", "關節軌跡重播", "（第 6.7 節）"])
    box(xs[4], y1, bw, hh, ["校準後模擬", "老師示範 1600", "學生接管 800", "（第 7.5 節）"], colors.white)
    for i in range(4): arr(xs[i] + bw, y1 + hh / 2, xs[i + 1], y1 + hh / 2)
    y2 = 10; h2_ = 50; bw2 = (W - 2 * 22) / 3; xs2 = [i * (bw2 + 22) for i in range(3)]
    box(xs2[0], y2, bw2, h2_, ["混合資料", "舊模擬 50%、新模擬 40%、實機 10%", "（依畫面數）"])
    box(xs2[1], y2, bw2, h2_, ["微調 pi0.5 學生", "自 mixH 起 6000 步", "批次 128、學習率 2e-5"])
    box(xs2[2], y2, bw2, h2_, ["評估", "實機畫面離線重播、新外觀模擬閉迴路", "固定 320 回合"], colors.white)
    arr(xs[4] + bw / 2, y1, xs2[2] + bw2 * 0.25, y2 + h2_ + 12); d.add(Line(xs2[2] + bw2 * 0.25, y2 + h2_ + 12, xs2[0] + bw2 / 2, y2 + h2_ + 12, strokeColor=INK, strokeWidth=0.8)); arr(xs2[0] + bw2 / 2, y2 + h2_ + 12, xs2[0] + bw2 / 2, y2 + h2_)
    d.add(Line(xs[0] + bw / 2, y1, xs[0] + bw / 2, y2 + h2_ + 20, strokeColor=INK, strokeWidth=0.8, strokeDashArray=[2, 2])); d.add(Line(xs[0] + bw / 2, y2 + h2_ + 20, xs2[0] + bw2 * 0.3, y2 + h2_ + 20, strokeColor=INK, strokeWidth=0.8, strokeDashArray=[2, 2])); arr(xs2[0] + bw2 * 0.3, y2 + h2_ + 20, xs2[0] + bw2 * 0.3, y2 + h2_)
    arr(xs2[0] + bw2, y2 + h2_ / 2, xs2[1], y2 + h2_ / 2); arr(xs2[1] + bw2, y2 + h2_ / 2, xs2[2], y2 + h2_ / 2)
    story.append(KeepTogether([d, Paragraph(f"<font name='JHB'>圖 {nf[0]}</font>　方法流程。上排：以少量實機示範量測落差、校準模擬並以重疊比對驗證；下排：以校準後的模擬資料、既有模擬資料與實機示範（虛線）共同微調學生模型。", CAPF)]))


# ------------------------------------------------------------------ title and abstract
story.append(Paragraph("以少量實機示範校準模擬：<br/>SO-101 雙臂杯碗入籃任務之模擬到實機落差量測與對齊", TT))
story.append(Paragraph("技術報告　2026 年 12 月 6 日　（第 7.5 節之實驗進行中，結果待補）", AU))
story.append(Paragraph("<font name='JHB'>摘要</font>　本報告處理一個在模擬中訓練的視覺語言動作模型移到實機後無法完成夾取的問題。任務是以兩隻裝在滑軌上的 SO-101 手臂，"
    "依語言指令把杯子與碗放入指定的籃子。學生模型 mixH 在模擬的固定 320 回合評估達到 0.847 的成功率，但在實機上夾不到物件；以實機畫面離線重播時，"
    "規劃器開始閉合夾爪的 19 個時刻中，模型只有 1 次跟著閉合。我們的出發點是：由規劃器驅動的少量實機示範同時記錄了影像與關節角，"
    "足以在不加裝任何量測設備的情況下逐項量出模擬與實機的差異。據此我們提出一套量測與校準程序，涵蓋渲染色彩、頂部相機外參、桌面擺放、物件幾何、夾取姿勢與指令用詞，"
    "並以「同場景重建」與「關節軌跡重播」把模擬畫面直接疊在實機畫面上驗證。校準後，模擬定位標籤與實機相差 2 像素以內，腕部畫面中杯子的直徑為 57.1 對 56.7 像素，"
    "頂部視角在整段動作中皆可重疊；老師規劃器在新的任意擺放分布下仍有 94% 的成功率。另一方面，僅混入 6 個實機示範共同訓練，就使離線重播的閉合一致率由 1/19 提高到 19/19，"
    "但模擬成功率由 0.847 降至 0.772。腕部相機仍有 7 至 12 像素的固定偏移，且目前沒有模型在實機上閉迴路執行的紀錄，這兩點是本報告的主要限制。", AB))
story.append(Paragraph("<font name='JHB'>關鍵詞</font>　模擬到實機；視覺語言動作模型；模仿學習；DAgger；相機校正；雙臂操作", AB))
story.append(Spacer(1, 6))

# ------------------------------------------------------------------ 1
h1("1　緒論")
p("以大型視覺語言動作模型（vision-language-action model，VLA）控制低成本手臂，是目前桌面操作研究的常見做法 [1, 14]。在實機上蒐集大量示範成本高，"
  "因此我們採用模擬中的「老師–學生」流程：以具備完整狀態資訊的規劃器當老師產生示範，再以 DAgger [2] 讓學生在自己造成的狀態上接受老師修正。"
  "這個流程在模擬中運作良好，學生模型 mixH 在固定 320 回合評估的成功率為 0.847，高於基準模型 v6 的 0.722。")
p("問題出在移到實機之後：同一個模型在實機上無法完成夾取。常見的對策是加大領域隨機化 [3]，但隨機化只能涵蓋「範圍以內」的差異；"
  "若模擬的中心值本身偏離實機（例如物件尺寸差 15%、籃子位置差 15 公分），再大的隨機範圍也難以補救，而且過大的隨機化會降低任務成功率。"
  "另一個對策是加入實機資料共同訓練 [15]，但我們手上只有十餘個實機回合，而且全部是規劃器驅動的示範。")
p("本報告的核心觀察是：這些規劃器驅動的實機示範雖然數量少，卻同時包含三視角影像與精確的關節角。有了關節角，就能用正向運動學得到夾爪在空間中的位置，"
  "進而把實機場景的幾何（物件在哪、相機在哪、物件多大）逐項反推出來，再據以修正模擬的中心值，而不是只擴大隨機範圍。圖 1 為整體流程。")
p("本報告的貢獻如下。（一）提出一套只依賴少量實機示範的落差量測程序，包含以夾持物軌跡求解頂部相機外參、以正向運動學量測桌面擺放、以輪廓擬合估計物件尺寸。"
  "（二）找出模擬色彩發白的根因在於反射率的次方設定，並以實測色值修正。（三）建立「同場景重建」與「關節軌跡重播」兩個驗證工具，使模擬與實機畫面可逐格重疊比對。"
  "（四）報告共同訓練的正反兩面結果：少量實機示範大幅改善實機畫面上的夾取決策，但會降低模擬成功率。此外我們也完整列出八種未帶來改進的方法，供後續工作避免重複。")
pipeline()

# ------------------------------------------------------------------ 2
h1("2　相關研究")
p("<font name='JHB'>視覺語言動作模型與動作分段。</font>pi0.5 [1] 以流匹配產生連續動作序列，其開源實作 openpi [10] 是本報告的訓練框架。"
  "動作分段（action chunking）由 ACT [14] 推廣，本報告的學生一次輸出 30 步、每執行 10 步重新推論。")
p("<font name='JHB'>模仿學習中的分布偏移。</font>純行為複製在學生偏離示範分布後缺乏修正資料，DAgger [2] 以老師標註學生造訪的狀態來緩解。"
  "本報告沿用其「學生執行、老師接管」的變體，並在第 7.5 節把它搬到校準後的模擬中。")
p("<font name='JHB'>以強化學習或輔助損失改進已訓練的 VLA。</font>DSRL [4] 在凍結策略的輸入雜訊空間進行強化學習；piRL [5] 對流匹配策略做線上微調；"
  "RECAP [6] 以優勢條件化利用含失敗的資料；Spatial Forcing [7] 以空間表徵對齊作為訓練時的輔助損失；RLinf [9] 提供其中數種方法的實作。"
  "我們在本任務上逐一嘗試了這些方法，結果列於第 7.2 節。AimBot [8] 以夾爪指向的視覺標記輔助對準，但需要逐幀的相機外參，我們先前的模擬資料沒有記錄，故未能套用。")
p("<font name='JHB'>多臂協調。</font>共用工作空間的多臂規劃常以優先權規劃 [17] 與協調圖 [18] 處理：先承諾計畫者優先，其餘手臂在時間上讓路。"
  "後續工作加入對方佔據的時間索引預測 [19, 20]、時間緩衝 [21]、只在衝突時改道 [22]、操作中的手臂優先並重新計時 [23]，以及保證不互卡的等待位置 [24]；"
  "路徑與速度分解 [25] 則讓讓路以沿原路徑減速的方式實現。學習式策略方面，AEGIS [26] 以控制障礙函數在推論時過濾動作。本報告的老師協調器整合了上述數項想法（第 4.2 節）。")
p("<font name='JHB'>模擬到實機。</font>領域隨機化 [3] 以擴大模擬的變化範圍換取遷移能力；共同訓練 [15] 則直接混入實機資料。"
  "本報告的做法介於兩者之間：先以實機示範校準模擬的中心值，再保留原有的隨機化，最後才混入實機資料。")

# ------------------------------------------------------------------ 3
h1("3　系統與問題設定")
p("硬體為兩隻 SO-101 手臂（各五個旋轉關節與一個夾爪），各自安裝在一條直線滑軌上，夾爪為 Fin-Ray 軟性指。感測為一台頂部 RealSense D435 與左右各一的腕部相機。"
  "桌面上有三個杯子、三個碗與三個籃子，指令形如「把粉色的碗放進綠色的籃子，並把藍色的碗放進白色的籃子」，同色系的杯子可以疊放。表 1 整理觀測與動作的定義。")
tb("系統規格與學生模型的輸入輸出。", [["項目", "內容"],
    ["觀測", "頂部影像 320×180；左右腕部影像各 224×168；14 維狀態（左臂 5 關節＋夾爪、右臂 5 關節＋夾爪、兩條滑軌位置）；文字指令"],
    ["動作", "14 維絕對位置目標，一次輸出 30 步，每執行 10 步重新推論"],
    ["學生模型", "pi0.5 [1]，以 openpi [10] 微調；資料格式為 LeRobot [16]"],
    ["模擬", "Isaac Lab [12] 負責渲染與物理；規劃器在 MuJoCo [11] 的運動學模型上求解"],
    ["老師", "雙臂協調規劃器（第 9 版），疊杯時以閉迴路把杯底對準下方杯口 2 mm 以內才放開"]], [0.16, 0.84])

# ------------------------------------------------------------------ 4
h1("4　基礎方法：老師–學生訓練、雙臂協調與評估協定")
h2("4.1　資料、訓練與評估")
p("資料來源有兩類。第一類是老師示範：規劃器在隨機場景中完成任務，同步錄下影像、狀態、指令與動作。第二類是學生接管示範：讓學生自行控制 2 至 30 秒後由老師從當下狀態接手完成，"
  "只保留老師接手後成功的片段；這類資料提供偏離後的修正行為。每一輪把新資料與歷次資料合併，從上一版權重微調 6000 步，學習率 2e-5、批次 128，在四張 H100 上約需 2.5 小時。")
p("評估使用固定的 320 個模擬回合，不啟用安全護欄，並分別報告只需一隻手臂的 84 回合與兩臂同時動作的 236 回合。固定回合使不同模型之間可做配對符號檢定。")
h2("4.2　雙臂協調規劃器")
p("兩隻手臂共用籃子上方的空間。最保守的做法是輪流作業，即一隻手臂完成整段任務後另一隻才動，並對籃子列加互斥鎖；這樣不會相撞，但每回合兩臂同時在動的時間只有約 1.6 秒。"
  "老師改用一個時空協調器，使兩臂同時作業、只在會相撞的時段讓路。")
p("協調器採優先權式的時空規劃 [17, 18]：一隻手臂的計畫只有在其膠囊體（含手上的物件）於每個時間取樣都與對方已承諾的計畫鏈保持 2 cm 以上、且前後留 0.25 秒的時間緩衝 [21] 時才被接受；"
  "正在放置的手臂優先於搬運中的手臂。對方的佔據範圍以時間索引預測 [19, 20]，包含其目前計畫與可預期的後續。被擋住時只改搬運段 [22, 23]："
  "候選為原路徑、抬高到 27 或 30 cm 從對方手腕上方飛越，以及延後 0 至 6 秒出發，取最早完成者。等待時退到位於對方所有路徑之外的姿勢 [24]，並在雙方互等超過 1.5 秒時由低優先者退開。"
  "執行期每 3 個控制步檢查未來 0.6 秒，低優先的手臂沿原路徑減速 [25] 而非急停；連續的自由運動段另以時間最佳化的方式重新計時 [23]，把每個任務的停頓由 8.2 次降到 3.7 次。")
p("表 2 為老師在兩種模式下的比較。協調器把完成時間縮短約三分之一而互碰仍為零。值得注意的是，把安全距離由 2 cm 加大到 5 或 8 cm 後，學生出現兩臂互等的僵局"
  "（雙臂回合成功率降至 0.18 至 0.47），因為老師的讓路決定取決於「誰先承諾計畫」這個影像無法觀測的內部狀態；因此示範維持 2 cm。部署時另可加上 AEGIS 安全層 [26]，"
  "以兩臂膠囊體為障礙對模型輸出做最小修正。", False)
tb("老師在輪流作業與時空協調器下的表現（相同場景）。", [["設定", "成功率", "平均完成時間", "兩臂互碰", "測試"],
    ["輪流作業", ".952", "35.1 秒", "0", "Isaac Lab，459 個場景"],
    ["時空協調器＋重新計時", ".946", "22.9 秒", "0", "同上"],
    ["輪流作業", ".914", "32.1 秒", "0", "MuJoCo，256 回合"],
    ["時空協調器", ".910", "28.3 秒", "0", "同上"],
    ["不加協調（對照）", ".859", "—", "28% 的回合", "Isaac Lab，64 回合"]], [0.3, 0.12, 0.2, 0.16, 0.22])

# ------------------------------------------------------------------ 5
h1("5　模擬到實機落差的量測")
h2("5.1　實機示範資料")
p("實機資料共三批（表 3），皆由實機端的 IK 規劃器驅動，每一步記錄三視角影像、關節讀值、關節指令與規劃階段。三批之間實機配置有變動：籃子顏色在第一批之後更換，夾取姿勢在第三批改變。"
  "因此本報告的校準以最新的兩批為準，第一批只用於分析與早期實驗。")
tb("實機示範資料。", [["批次", "回合數", "內容", "備註"],
    ["ep24–33", "10（8 成功）", "單臂把一個碗放入籃子", "籃子為青色與深藍；夾爪近垂直"],
    ["ep35", "1", "左臂把黃杯放入白籃", "籃子改為綠、深藍、白"],
    ["ep44–58", "9", "每回合兩個任務，兩臂各搬一個碗", "籃子位置與角度逐回合變化；夾爪傾角 42 度"]], [0.14, 0.17, 0.35, 0.34])
h2("5.2　數值慣例的轉換")
p("比對之前必須先統一數值慣例。實機記錄的關節角與模型訓練用的關節角在肘關節與腕旋轉關節上差一個固定零點，夾爪的行程範圍也不同：")
eq("q(模型) = q(實機) + DQ，　DQ = (0, 0, -0.1117, 0, 0.0128) 弧度")
eq("夾爪：張開 0.28 對應 0.40；夾持 -0.165 對應 -0.34（分段線性）")
p("以正向運動學驗證：加上 DQ 之後，八個實機回合中夾取時的指令夾爪高度一致為 28.6 mm；不加則散布在 10 至 21 mm。忽略此轉換會造成約 3 公分的夾爪位置誤差。", False)
h2("5.3　離線重播指標")
p("由於沒有模型在實機上執行的紀錄，我們以離線重播作為替代指標：把實機示範的影像與狀態每 10 格送入模型，檢查模型輸出的動作序列是否在規劃器開始閉合夾爪的時刻也開始閉合"
  "（閉合一致率），以及在搬運途中是否維持閉合。這個指標只衡量模型在實機觀測上的決策，不涵蓋閉迴路的累積誤差。")
h2("5.4　落差清單")
p("表 4 列出量到的差異。其中擺放、尺寸與相機三項都不是隨機化範圍不足，而是模擬的中心值偏離實機。")
tb("模擬與實機的差異及處理方式。", [["項目", "實機", "校準前的模擬", "處理"],
    ["籃子顏色", "綠、深藍、白", "紫、淺綠、白", "依實測色值修正"],
    ["色彩飽和度", "飽和；桌布純黑", "發白；桌布深灰", "修正反射率次方（6.1）"],
    ["頂部相機", "較設計位置近 5 cm、高 4 cm", "設計位置", "以 PnP 求解（6.2）"],
    ["桌面擺放", "籃子位置、角度、順序逐回合不同", "固定排成一列", "改為任意擺放（6.3）"],
    ["物件尺寸", "杯口 58 mm；碗口 92 mm；籃內長 189 mm", "50；80；180 mm", "輪廓擬合（6.4）"],
    ["夾取傾角", "第一、二批 20 度；第三批 42 度", "碗 42 度、杯 52 度", "依最新一批，維持原設定（6.5）"],
    ["指令用詞", "深藍籃稱 violet；水綠碗稱 blue", "violet 指紫色籃；碗稱 aqua", "依實機用詞（6.6）"],
    ["關節追蹤誤差", "指令與讀值差之中位數 0.106 弧度", "0.030 弧度", "未處理"],
    ["腕部相機", "—", "作業中偏 7–12 像素；停靠姿勢偏 25–45 像素", "未解決（第 8 節）"]], [0.15, 0.31, 0.29, 0.25])

# ------------------------------------------------------------------ 6
h1("6　以實機示範校準模擬")
h2("6.1　渲染色彩")
p("校準前的模擬畫面整體發白。追查後發現原因在材質設定：渲染器把反射率當作線性值，輸出時再轉為 sRGB，而原程式把色票值 s 取 1.0 至 2.2 之間的隨機次方後作為反射率。"
  "次方為 2.2 時畫面色值約等於 s；次方接近 1 時畫面色值約為 s 的 0.45 次方，顏色因此偏淡。")
p("修正方式是直接量測實機頂部畫面中各物件的色值（以色相分群後取中位數，表 5），以此作為色票值，並把次方限制在 1.9 至 2.5；飽和度、色相與亮度的擾動幅度同步收窄，"
  "桌布反射率由 0.012–0.07 降至 0.002–0.012。影像層的色溫、曝光、陰影、雜訊與模糊等擾動全部保留，以維持對光照變化的容忍度。")
tb("實機頂部畫面量得的 sRGB 色值（0 至 1）。", [["紅", "粉", "水綠", "黃", "藍", "綠籃", "深藍籃"],
    [".50 .04 .04", ".96 .77 .84", ".37 .78 .75", ".70 .59 .06", ".01 .35 .57", ".25 .53 .27", ".07 .11 .21"]], [1 / 7] * 7)
h2("6.2　頂部相機外參")
p("頂部相機沒有標定資料，畫面中可靠的已知點只有兩個定位標籤，不足以決定六個自由度。我們利用示範本身補足對應點：在 ep35 中左臂夾著黃杯移動的 89 格畫面裡，"
  "以正向運動學算出夾爪尖端的三維位置 p，並以黃色區塊的中心作為其影像位置 u。加上兩個標籤後，在相機不滾轉、焦距取 D435 規格值（水平視角 69 度）的限制下，求解相機位置 c 與注視點：")
eq("最小化　Σ || π( R(c, 注視點) · (p - c) ) - u ||²　　（π 為針孔投影）")
p("解得的相機比設計位置近 5 公分、高 4 公分、偏右 2 公分，俯角不變，重投影誤差的均方根為 2.7 像素。焦距無法由這組點決定（放開焦距時解會發散），故沿用規格值。"
  "以新外參渲染後，模擬的標籤中心為 (72.9, 147.2) 與 (234.0, 150.4)，實機為 (71.5, 148.8) 與 (234.8, 150.9)。", False)
h2("6.3　桌面擺放")
p("擺放的量測不依賴相機：對每個實機回合，以正向運動學計算夾爪閉合與張開瞬間的尖端位置，即得物件與籃子的實際位置。在前兩批資料中，"
  "籃子列的中心比模擬遠約 15 公分，物件全部位於籃子前方，而模擬把物件放在籃子列的前後兩端。相機求解對「滑軌零點偏移 15 公分」這個替代假設給出不合理的位姿（俯角 23 度、誤差加倍），因此可以排除。")
p("第三批資料顯示實機的擺放會任意變化。我們因此把模擬改為三個籃子各自取樣位置與角度（中心範圍左右 12 公分、前後 62 公分，角度正負 34 度，彼此間隔至少 2 公分），"
  "杯碗放在任何不重疊的空位。以方盒擬合第三批的 27 個籃子，有 25 個落在此範圍內，其餘 2 個超出不到 3 公分。")
h2("6.4　物件幾何")
p("物件尺寸以輪廓擬合估計。把物件參數化為圓台（上緣半徑、底部半徑、高度），在已知相機位姿下投影成輪廓，與影像中的色彩遮罩比較交併比。"
  "為了排除位置誤差的影響，擬合前先把投影輪廓平移到遮罩的質心，只比較形狀：")
eq("最大化　IoU( 平移後的 S(r_top, h), M )　　（r_bottom 與 r_top 維持原比例）")
p("杯子使用左腕近距離的靜止畫面（解析度約每像素 0.7 mm），並以頂部畫面交叉檢查；碗與籃子使用頂部畫面。需要注意的是，杯緣過曝後不再飽和，"
  "若以飽和度作為遮罩條件會使杯子被低估約 25%，必須改用「明亮且偏暖」的條件。結果列於表 6；兩個碗並排的寬度 184 mm 恰小於籃內長 189 mm，與實機畫面一致。", False)
tb("以影像估計的物件尺寸（半徑誤差約正負 2 mm，高度約正負 5 mm）。", [["物件", "實機估計", "校準前的模擬", "依據"],
    ["杯子", "上緣直徑 58 mm、高 60 mm", "50 mm、55 mm", "腕部近距離輪廓，頂部畫面交叉檢查"],
    ["碗", "上緣直徑 92 mm、高 35 mm", "80 mm、35 mm", "頂部畫面輪廓"],
    ["籃子", "內長 189 mm", "180 mm", "頂部畫面方盒擬合；寬度與壁高無法分離，沿用原值"]], [0.11, 0.31, 0.2, 0.38])
h2("6.5　夾取姿勢")
p("夾取姿勢以夾爪軸線與鉛直方向的夾角衡量，同樣由關節角計算（表 7）。前兩批實機資料的傾角中位數為 20 度，第三批為 42 度，與模擬老師夾碗時的 42 度相同。"
  "依使用者指示以最新一批為準，因此老師維持原設定。規劃器可經由候選傾角清單把傾角降到 21 度，但規劃時間增為 4 至 5 倍。")
tb("夾取瞬間的夾爪姿勢（中位數）。", [["資料", "夾爪傾角", "相機側抬高角"],
    ["實機 ep24–35", "20 度", "15 度"], ["實機 ep44–58", "42 度", "38 度"], ["模擬老師（原設定）", "48 度（碗 42、杯 52）", "42 度"]], [0.4, 0.3, 0.3])
h2("6.6　指令用詞")
p("實機指令沿用了舊色票的名稱：深藍色的籃子在指令中稱為 violet，水綠色的碗稱為 blue，綠色籃子則有 jade green、green、lime green 三種說法。"
  "校準後的模擬依此產生指令，使訓練與部署時的語言輸入一致。")
h2("6.7　驗證：同場景重建與關節軌跡重播")
p("上述各項是否真的對齊，需要直接的畫面比對。同場景重建把實機第一格畫面中三個籃子與六個杯碗的位置量出，在模擬中依同一組座標擺放，並關閉所有隨機化後渲染（圖 2）。"
  "關節軌跡重播則讓模擬手臂每一步都擺到實機當時的關節角，再渲染三個視角，使整段動作可逐格重疊（圖 3）。")
p("重播顯示頂部視角在整段動作中都能重疊，手臂輪廓與實機一致。套用表 6 的尺寸後，腕部畫面中杯子的直徑由約 50 像素變為 57.1 像素，實機為 56.7 像素。"
  "腕部視角仍有殘差，於第 8 節討論。此外，重播也揭露模擬每回合頂部影像的前三格顯示的是重置前的場景，這是相機延遲模型的副作用，約佔每回合 0.5%。")
fig(S + "exact_top.jpg", "同場景重建。左上：實機 ep35 第一格；右上：依實測座標重建的模擬；左下：兩者各半疊合；右下：實機畫面加上模擬的輪廓線。", 0.86, 82 * mm)
fig(S + "pb2sum_wristL.jpg", "關節軌跡重播的左腕視角（每列由左至右：實機、模擬、各半疊合）。杯子大小一致，位置仍有固定偏移。", 0.56, 98 * mm)

# ------------------------------------------------------------------ 7
h1("7　實驗與結果")
h2("7.1　模擬基準")
p("表 8 為各版學生在固定 320 回合上的成功率。mixH 是目前模擬中最好的模型，同一權重兩次評估相差約 2 個百分點，可作為評估雜訊的參考。")
tb("固定 320 回合的成功率（不啟用安全護欄）。", [["模型", "單臂（84）", "雙臂（236）", "合計（320）", "說明"],
    ["v6（基準）", ".774", ".703", ".722", "成功回合平均 46.2 秒"],
    ["mixG", ".821", ".737", ".759", "修正物理參數後的一輪接管資料"],
    ["mixH", ".905", ".801", ".828", "加入閉迴路疊杯老師的接管資料"],
    ["mixH（重測）", ".881", ".835", ".847", "成功回合平均 37.1 秒"],
    ["老師（第 9 版）", ".98", ".96", ".96", "模仿學習的上限參考"]], [0.22, 0.14, 0.14, 0.15, 0.35])
h2("7.2　未帶來改進的方法")
p("在 mixH 之後，我們嘗試了八種改進方式（表 9），在模擬中都沒有超過 mixH。共同的現象是訓練損失下降而閉迴路成功率不升反降，"
  "顯示在本任務上，單純延續微調或加入輔助目標並不足以改善閉迴路表現。")
tb("mixH 之後的嘗試（合計成功率；比較基準為同一評估路徑下的 mixH）。", [["方法", "合計", "基準", "備註"],
    ["448 解析度輸入", ".738", ".828", "疊杯對準誤差未改善"],
    ["針對疊放事件的接管資料", ".756", ".828", "—"],
    ["針對失敗狀態的接管資料", ".763", ".828", "—"],
    ["DSRL [4]", ".57–.69", ".85", "取代或殘差兩種形式"],
    ["piRL [5]（RLinf [9]）", "未超過基準", "—", "線上 PPO 微調"],
    ["RECAP [6]（RLinf [9]）", ".781", ".816", "配對檢定 p = .27"],
    ["Spatial Forcing [7]", ".766", ".847", "配對檢定 p = .007"],
    ["混入 6 個實機回合（mixR）", ".772", ".847", "配對檢定 p = .009；見 7.3"]], [0.38, 0.16, 0.12, 0.34])
h2("7.3　少量實機示範的共同訓練")
p("mixR 把第一批中的 6 個實機回合轉成模型慣例後重複 100 次（約佔畫面數的 15%），與 mixH 的模擬資料混合，自 mixH 微調 6000 步。"
  "表 10 顯示兩個方向相反的結果：在實機畫面上，閉合一致率由 1/19 提高到 19/19，未參與訓練的兩個回合為 5/5；在模擬中，合計成功率由 0.847 降至 0.772。"
  "這表示模型缺的不是能力而是對實機觀測的適應，但直接混入實機資料會損及模擬中的行為。")
tb("mixR 與 mixH 的比較。離線重播使用第一批的 8 個成功回合。", [["模型", "閉合一致率", "搬運中維持閉合", "模擬單臂", "模擬雙臂", "模擬合計"],
    ["mixH", "1/19", ".89", ".881", ".835", ".847"], ["mixR", "19/19", "1.00", ".821", ".754", ".772"]], [0.16, 0.18, 0.2, 0.15, 0.15, 0.16])
h2("7.4　校準品質與校準後的老師表現")
p("表 11 彙整校準的量化驗證。更動物件尺寸與擺放分布後必須確認老師仍能完成任務：在任意擺放與實機尺寸下，老師成功率為 94%，失敗集中在碗（未夾到，或放下後傾斜）。")
tb("校準的量化驗證。", [["檢查項目", "模擬", "實機", "差異"],
    ["定位標籤中心（像素）", "(72.9, 147.2)、(234.0, 150.4)", "(71.5, 148.8)、(234.8, 150.9)", "2 像素以內"],
    ["頂部相機求解的重投影誤差", "—", "—", "均方根 2.7 像素"],
    ["黃杯位置：影像反投影與運動學", "—", "—", "5 mm"],
    ["腕部畫面中杯子直徑（像素）", "57.1（校準前約 50）", "56.7", "0.4"],
    ["第三批籃子位置落在取樣範圍內", "—", "25/27", "其餘超出小於 3 cm"],
    ["老師成功率（任意擺放＋實機尺寸）", "84/89 測試；1600 回合產生過程中約 93%", "—", "—"]], [0.34, 0.28, 0.23, 0.15])
fig(S + "scat_top.jpg", "實機（最左）與校準後、任意擺放設定下的模擬畫面（右三欄）。上列為起始，下列為搬運中。", 1.0, 72 * mm)
fig(S44 + "ep44_58_top0.jpg", "第三批 9 個實機回合的起始畫面，籃子的順序、位置與角度各不相同。", 0.86, 92 * mm)
h2("7.5　校準後模擬上的訓練（進行中）")
p("我們正以校準後的模擬訓練新一版學生（暫稱 mixS）。資料組成見表 12：新模擬的老師示範與學生接管示範、第二與第三批中的 8 個實機回合，以及原有的模擬資料。"
  "接管示範由 mixH 擔任學生；它未見過新的外觀，其失誤型態未必與新模型相同，這是此設計的已知弱點。")
tb("mixS 的訓練資料（比例依畫面數）。", [["資料", "數量", "比例", "說明"],
    ["校準後模擬：老師示範", "1600 回合", "合計約 40%", "任意擺放、實機尺寸與色彩、實機用詞"],
    ["校準後模擬：學生接管示範", "目標 800 回合", "", "mixH 執行 2–30 秒後由老師接管"],
    ["實機示範", "8 回合（另留 2 回合驗證）", "約 10%", "ep35 與 ep44–58"],
    ["原有模擬資料", "5896 回合", "約 50%", "保留疊杯與修正行為"]], [0.28, 0.24, 0.14, 0.34])
p("評估包含三項：（一）實機畫面離線重播，含未參與訓練的兩個回合，並與 mixH 比較；（二）校準後模擬中的閉迴路成功率，mixS 與 mixH 使用同一批場景；"
  "（三）原有的固定 320 回合。結果將於訓練完成後補入本節。", False)

# ------------------------------------------------------------------ 8
h1("8　討論與限制")
p("<font name='JHB'>校準中心值與擴大隨機範圍。</font>本報告量到的主要差異（物件大 15%、籃子遠 15 公分、相機近 5 公分）都屬於中心值偏移。"
  "這類差異若只靠擴大隨機範圍處理，需要的範圍會大到影響老師的成功率；先校準中心值再保留原有擾動，是成本較低的做法。")
p("<font name='JHB'>腕部相機尚未對齊。</font>在作業姿勢下，模擬的夾爪在畫面中比實機高約 12 像素，遠處物件則偏約 7 像素，兩者方向相反，無法以單一的相機旋轉解釋，"
  "可能來自相機安裝位置或夾爪長度的差異。在停靠姿勢下，兩個腕部視角的遠處物件偏移達 25 至 45 像素，而夾爪只偏約 10 像素；"
  "單一靜止姿勢無法區分相機安裝角與關節零點偏差，以多回合擬合的結果雜訊過大而不採用。目前這部分只靠安裝擾動涵蓋。")
p("<font name='JHB'>缺少實機閉迴路驗證。</font>所有實機相關的數字都來自離線重播。離線重播的觀測跟隨規劃器的軌跡，無法反映模型自己執行時的累積誤差，"
  "也無法確認第 5.4 節中未處理的追蹤誤差（實機為模擬的 3.5 至 4 倍）影響多大。")
p("<font name='JHB'>物件尺寸為影像估計。</font>籃子的寬度與壁高在斜視角下無法分離；實機資料中只有一個搬杯子的回合，且沒有疊放，杯子相關行為在實機觀測上的適應缺乏資料支撐。")
p("<font name='JHB'>微調造成的退步。</font>自 mixH 延續微調在模擬中多次造成退步（表 9），mixS 在原有 320 回合上的成績可能低於 mixH；判斷其價值應以校準後模擬與實機畫面上的表現為主。")

# ------------------------------------------------------------------ 9
h1("9　結論")
p("本報告說明，十餘個由規劃器驅動的實機示範已足以量出模擬與實機之間的主要差異，並把模擬的色彩、相機、擺放、物件幾何與指令逐項校準到可以與實機畫面重疊的程度。"
  "共同訓練的結果顯示學生模型對實機觀測的適應只需要很少的實機資料，但會犧牲模擬中的表現；在校準後的模擬上重新蒐集老師與接管示範，是我們用來兼顧兩者的做法，其結果待補。"
  "後續工作依序為：取得模型在實機上閉迴路執行的紀錄、完成腕部相機的校準、以新模型擔任學生再蒐集一輪接管示範，以及補充搬杯子與疊放的實機示範。")

# ------------------------------------------------------------------ refs
h1("參考文獻")
for r in ["[1] Physical Intelligence. pi0.5: a Vision-Language-Action Model with Open-World Generalization. arXiv:2504.16054, 2025.",
          "[2] S. Ross, G. Gordon, D. Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS, 2011.",
          "[3] J. Tobin et al. Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. IROS, 2017.",
          "[4] DSRL: Steering Your Diffusion Policy with Latent Space Reinforcement Learning. arXiv:2506.15799, CoRL 2025.",
          "[5] piRL: Online RL Fine-tuning for Flow-based Vision-Language-Action Models. arXiv:2510.25889, 2025.",
          "[6] Physical Intelligence. pi*0.6 (RECAP): a VLA That Learns From Experience. arXiv:2511.14759, 2025.",
          "[7] Spatial Forcing: Implicit Spatial Representation Alignment for Vision-Language-Action Models. arXiv:2510.12276, ICLR 2026.",
          "[8] AimBot: A Simple Auxiliary Visual Cue to Enhance Spatial Awareness of Visuomotor Policies. arXiv:2508.08113, CoRL 2025.",
          "[9] RLinf: Reinforcement Learning Infrastructure for Embodied AI. https://github.com/RLinf/RLinf",
          "[10] Physical Intelligence. openpi. https://github.com/Physical-Intelligence/openpi",
          "[11] E. Todorov, T. Erez, Y. Tassa. MuJoCo: A Physics Engine for Model-Based Control. IROS, 2012.",
          "[12] M. Mittal et al. Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments. IEEE RA-L, 2023.（Isaac Lab）",
          "[13] E. Olson. AprilTag: A Robust and Flexible Visual Fiducial System. ICRA, 2011.",
          "[14] T. Zhao et al. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. RSS, 2023.",
          "[15] Sim-and-Real Co-Training: A Simple Recipe for Vision-Based Robotic Manipulation. arXiv:2503.24361, 2025.",
          "[16] LeRobot: State-of-the-art Machine Learning for Real-World Robotics. https://github.com/huggingface/lerobot"]:
    story.append(Paragraph(r, RF))
for r in ["[17] M. Erdmann, T. Lozano-Perez. On Multiple Moving Objects. Algorithmica, 1987.",
          "[18] A. Kimmel, K. Bekris. Scheduling Pick-and-Place Tasks for Dual-arm Manipulators using Incremental Search on Coordination Diagrams. ICAPS PlanRob Workshop, 2016.",
          "[19] J. Mainprice, D. Berenson. Human-Robot Collaborative Manipulation Planning Using Early Prediction of Human Motion. IROS, 2013.",
          "[20] S. Li, J. Shah. Safe and Efficient High Dimensional Motion Planning in Space-Time with Time Parameterized Prediction. ICRA, 2019.",
          "[21] Flowers et al. STAP. arXiv:2307.03909, 2023.",
          "[22] Guo, Kingston, Hang, Kavraki. StAC. arXiv:2412.00366, 2024.",
          "[23] Gao et al. MODAP. arXiv:2404.06758, 2024.",
          "[24] M. Cap et al. Prioritized Planning Algorithms for Trajectory Coordination of Multiple Mobile Robots. IEEE T-ASE, 2015.",
          "[25] K. Kant, S. Zucker. Toward Efficient Trajectory Planning: The Path-Velocity Decomposition. IJRR, 1986.",
          "[26] AEGIS / VLSA: a plug-and-play control-barrier-function safety layer for VLA policies. arXiv:2512.11891, 2025."]:
    story.append(Paragraph(r, RF))
story.append(Paragraph("註：文獻 [4]–[8]、[15]、[21]–[23]、[26] 的題名依筆者筆記所載，引用前請以所附 arXiv 編號核對。", ParagraphStyle("nt", parent=RF, textColor=MUTE, spaceBefore=4)))

# ------------------------------------------------------------------ appendix
h1("附錄 A　重現資訊")
tb("檔案與設定。", [["內容", "位置"],
    ["實機資料與比對圖", "D:\\NV_comp\\real\\so101_real_20261206_ep24-33、…_ep35、…_keep_ep44-58"],
    ["量測與校準工具", "…_ep35\\tools：topcal.py（相機）、layout.py（擺放）、cupfit2.py／topfit.py／bowlfit.py（尺寸）、tilts.py（姿勢）、wmodel.py（腕部相機模型）、pbcmp.py（重播比對）"],
    ["校準後模擬的設定檔", "…_ep35\\tools\\realscatD.env；一條龍流程 pipe2.sh"],
    ["部署用數值轉換", "D:\\NV_comp\\deploy\\real_adapter.py"],
    ["權重", "mixH：GitHub so101-cupbasket-mixG 之 v2-mixH 發行版；mixR、mixS：雲端機器開機碟"]], [0.24, 0.76])


def deco(c, d):
    c.saveState(); c.setFont("JH", 8); c.setFillColor(MUTE); c.drawCentredString(A4[0] / 2, 11 * mm, f"{d.page}"); c.restoreState()


doc = SimpleDocTemplate(sys.argv[1], pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm, topMargin=20 * mm, bottomMargin=20 * mm,
                        title="以少量實機示範校準模擬：SO-101 雙臂杯碗入籃任務之模擬到實機落差量測與對齊")
doc.build(story, onFirstPage=deco, onLaterPages=deco)
print("PAPER_OK", sys.argv[1], os.path.getsize(sys.argv[1]))
