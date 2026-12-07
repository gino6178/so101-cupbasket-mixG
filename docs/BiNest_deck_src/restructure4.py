"""restructure4.py: build3.js -> build4.js (v4: Section 2 reworked around four algorithm pillars)."""
src = open('build3.js', encoding='utf-8').read()
n = 0


def rep(a, b):
    global src, n
    assert src.count(a) == 1, (src.count(a), a[:80])
    src = src.replace(a, b); n += 1


rep('let SEC = "", TIME = "";', 'let SEC = "", TIME = "", KICK = "", LAST = null;')
rep('  s.addText(SEC.toUpperCase(), { placeholder: "body" });', '  s.addText(SEC.toUpperCase() + (KICK ? "  |  " + KICK.toUpperCase() : ""), { placeholder: "body" });\n  LAST = s;')
i = src.index('const E = require("./extra3.js")'); j = src.index('(async () => {')
order = '''const XX = { pres, C, H, THEME, MX, CW, SW, slide, card, txt, head, eq, img, line, path2, box, stat, steps, table, nm, CHART, sec: () => SEC };
const E = require("./extra3.js")(XX);
const F = require("./extra4.js")(XX);
const T = (t, f, k) => { TIME = t; KICK = k || ""; f(); TIME = ""; KICK = ""; };
section("1. Goal & delivery");
S_1_title(); T("0:25", S_2_task); T("0:30", E.proposal); T("0:25", E.overview);
section("2. Robot learning");
T("0:40", F.teacher, "Algorithm 1: teacher manipulation");
T("0:40", F.coordination, "Algorithm 2: space-time coordination");
T("0:35", F.student, "Algorithm 3: takeover imitation learning");
T("0:55", F.takeover, "Algorithm 3: takeover imitation learning");
T("0:30", S_15_calibration_method, "Algorithm 4: real-to-sim calibration");
LAST.addText("Forward kinematics of planner-driven demos as a 3D geometric probe: no calibration board, only the two table tags.", { x: MX, y: 1.36, w: CW, h: 0.26, isTextBox: true, margin: 0, fontSize: 12, italic: true, color: C.accent6, valign: "middle", objectName: "Subtitle" });
T("0:20", S_16_calibration_check, "Algorithm 4: real-to-sim calibration");
T("0:45", F.tradeoffs, "Deployment");
section("3. Experiments");
T("0:35", E.mainresults); T("0:30", E.breakdown); T("0:40", E.ablations); T("0:30", E.realobs);
section("4. Challenges & learnings");
T("0:40", E.challenges); T("0:25", S_24_limitations); E.conclusion();
section("Appendix");
S_5_grasp(); S_6_null_space(); S_7_nesting(); S_8_release_kick(); E.coordmath(); S_14_simulation(); S_17_safety(); S_22_extensions_results(); S_23_extension_formulations(); S_appendix();

'''
src = src[:i] + order + src[j:]
open('build4.js', 'w', encoding='utf-8').write(src)
print('edits', n)
