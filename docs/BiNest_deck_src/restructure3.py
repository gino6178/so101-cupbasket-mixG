"""restructure3.py: build.js -> build3.js (v3: 18 main slides in rubric order + appendix A1-A13)."""
import re

src = open('build.js', encoding='utf-8').read()
n = 0


def esc(t):
    return ''.join(c if ord(c) < 128 else (chr(92) + 'u%04X' % ord(c)) for c in t)


def rep(a, b):
    global src, n
    if src.count(a) == 0:
        a, b = esc(a), esc(b)
    assert src.count(a) == 1, (src.count(a), a[:80])
    src = src.replace(a, b); n += 1


# target time goes in front of the speaker notes
rep('  if (notes) s.addNotes(notes);', '  if (notes) s.addNotes((TIME ? "[Target " + TIME + "] " : "") + notes);')
rep('let SEC = "";', 'let SEC = "", TIME = "";')
rep('s.addNotes("BiNest tidies cups and bowls', 's.addNotes("[Target 0:15] BiNest tidies cups and bowls')
# titles of the reused main slides
rep('slide("Task: tidy cups and bowls on command",', 'slide("Task & four hardware-level bottlenecks",')
rep('slide("Student: π0.5 with flow-matching action chunks",', 'slide("Student: π0.5 flow-matching VLA",')
rep('slide("Calibrating the simulation from real demos",', 'slide("Real-to-sim calibration from planner demos",')
rep('slide("Calibration check: the simulation overlays reality",', 'slide("Calibration check: pixel-level overlay",')
rep('slide("Limitations and next steps",', 'slide("Limitations & concrete engineering roadmap",')
# roadmap: every limitation gets a matching step
rep('{ t: "Resolve the wrist-camera offset with a mount and joint-zero calibration", h: 0.55 }',
    '{ t: "Hardware system identification: measure servo backlash and PD lag to close the 3.5–4× tracking gap; calibrate the wrist-camera mount and joint zeros" }')
rep('{ t: "Close the loop on nesting for the student, where images alone do not give 4.5 mm", h: 0.55 }',
    '{ t: "Close the nesting loop: wrist-view crop-zoom or a short visual servo at the final release" }')
rep('card(s, MX, 1.65, W2, 5.2); card(s, MX + W2 + 0.3, 1.65, W2, 5.2, "DDF2EA");', 'card(s, MX, 1.65, W2, 5.0); card(s, MX + W2 + 0.3, 1.65, W2, 5.0, "DDF2EA");') if 'W2, 5.2, "DDF2EA"' in src else None
# appendix titles
rep('slide("Grasp planning for a 5-DoF arm",', 'slide("A1  Grasp planning for a 5-DoF arm",')
rep('slide("Hinge model and null-space uprighting",', 'slide("A2  Hinge model and null-space uprighting",')
rep('slide("Closed-loop nesting within 4.5 mm",', 'slide("A3  Closed-loop nesting within 4.5 mm",')
rep('slide("Release-swing compensation and re-pick",', 'slide("A4  Release-swing compensation and re-pick",')
rep('slide("Simulation engine: randomize, then fix the physics",', 'slide("A6  Simulation: randomization and the physics fix",')
rep('slide("Safety layer: barrier functions on joint readings",', 'slide("A7  Safety layer: barrier functions on joints",')
rep('slide("Extension modules validated in simulation",', 'slide("A8  Explored modules: the hierarchical line",')
rep('slide("Extension modules: formulations",', 'slide("A9  Explored modules: formulations",')
rep('slide("Problem formulation and evaluation protocol",', 'slide("A10  Problem formulation and evaluation protocol",')
rep('slide("Hyperparameters",', 'slide("A11  Hyperparameters",')
rep('slide(`References (${p + 1}/2)`,', 'slide(`A${12 + p}  References (${p + 1}/2)`,')

MARK = '// =================================================================== '
head_part, rest = src.split(MARK, 1)
tail_i = rest.index('(async () => {')
body, tail = rest[:tail_i], rest[tail_i:]
chunks = (MARK + body).split(MARK)[1:]
funcs = []
for ch in chunks:
    label, code = ch.split('\n', 1)
    name = 'S_' + re.sub(r'[^a-z0-9]+', '_', label.strip().lower()).strip('_')
    code = re.sub(r'^section\(".*?"\);\n', '', code, flags=re.M)
    funcs.append(f'{MARK}{label}\nfunction {name}() {{\n{code}}}\n')
order = '''
const E = require("./extra3.js")({ pres, C, H, THEME, MX, CW, SW, slide, card, txt, head, eq, img, line, path2, box, stat, steps, table, nm, CHART, sec: () => SEC });
const T = (t, f) => { TIME = t; f(); TIME = ""; };
section("1. Goal & delivery");
S_1_title(); T("0:25", S_2_task); T("0:35", E.proposal); T("0:35", E.overview);
section("2. Robot learning");
T("0:35", E.teacher); T("0:40", E.coordination); T("0:35", S_12_student); T("0:40", E.takeover); T("0:30", S_15_calibration_method); T("0:25", S_16_calibration_check); T("0:45", E.tradeoffs);
section("3. Experiments");
T("0:35", E.mainresults); T("0:35", E.breakdown); T("0:40", E.ablations); T("0:35", E.realobs);
section("4. Challenges & learnings");
T("0:45", E.challenges); T("0:30", S_24_limitations); E.conclusion();
section("Appendix");
S_5_grasp(); S_6_null_space(); S_7_nesting(); S_8_release_kick(); E.coordmath(); S_14_simulation(); S_17_safety(); S_22_extensions_results(); S_23_extension_formulations(); S_appendix();

'''
open('build3.js', 'w', encoding='utf-8').write(head_part + ''.join(funcs) + order + tail)
print('edits', n, 'blocks', len(funcs))
