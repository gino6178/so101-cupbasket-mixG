"""restructure.py: build.js -> build2.js. Each slide block becomes a function; slides are re-ordered into the four rubric
sections; formula-heavy slides go to the appendix; extra.js supplies the new slides."""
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


def rep_span(start, end, new):
    """Replace from the unique `start` up to and including the first `end` after it."""
    global src, n
    if src.count(start) == 0:
        start = esc(start)
    assert src.count(start) == 1, (src.count(start), start[:80])
    i = src.index(start); j = src.index(end, i) + len(end)
    src = src[:i] + new + src[j:]; n += 1


# ---- slide 20: differences instead of a bare reference column
rep_span('  table(s, [["Method", "Result", "Reference"]', '{ rowH: 0.52, fs: 13 });',
         '''  table(s, [["Method", "Result", "BiNest, same eval", "Difference"], ["DSRL: noise-space RL", ".57–.69", ".85", "−.16 to −.28"], ["πRL: online fine-tuning", ".779", ".873", "−.094"],
            ["RECAP: advantage conditioning", ".781", ".816", "−.035"], ["Spatial Forcing: alignment loss", ".766", ".847", "−.081"],
            ["Extra takeovers, stacking events", ".756", ".828", "−.072"], ["Extra takeovers, failure states", ".763", ".828", "−.065"]],
    RX, 2.1, RW, [2.48, 0.85, 1.05, 1.3], { rowH: 0.52, fs: 12 });''')
rep_span('  txt(s, "Reference = BiNest on the same evaluation path', '{ fontSize: 13, valign: "middle" });',
         '''  txt(s, "Every method is compared with BiNest re-evaluated under that method's own evaluation setting, so the reference differs by row; the difference column is the fair reading. DSRL and πRL share one symptom: success drops as soon as exploration noise is added.", MX + 0.25, 5.95, CW - 0.5, 0.9, { fontSize: 13, valign: "middle" });''')
# ---- slide 18: rounds note
rep_span('  txt(s, [{ text: "Teacher upper bound: "', '{ fontSize: 13, paraSpaceAfter: 6 });',
         '''  txt(s, [{ text: "Rounds: ", options: { bold: true, color: C.text2 } }, { text: "v6, then mixG (+1,056 takeover demos on fixed physics), then BiNest (+1,056 with the nesting teacher).", options: { breakLine: true } },
          { text: "Teacher upper bound: ", options: { bold: true, color: C.text2 } }, { text: "0.963, 26.1 s, no contacts.", options: { breakLine: true } },
          { text: "Evaluation noise: ", options: { bold: true, color: C.text2 } }, { text: "the same weights scored 0.828 and 0.847." }], RX + 0.2, 5.22, RW - 0.4, 1.56, { fontSize: 12, paraSpaceAfter: 4 });''')
# ---- slide 22: position the extension modules
rep('const s = slide("Extension modules validated in simulation",', 'const s = slide("Explored modules: the hierarchical line",')
# ---- slide 25: conclusion with the hand-off to the live demo
rep('x, y: 1.9, w: W3, h: 3.5, rectRadius: 0.08, fill: { color: "1B2B4D" }', 'x, y: 1.65, w: W3, h: 3.05, rectRadius: 0.08, fill: { color: "1B2B4D" }')
rep('txt(s, c[0], x + 0.3, 2.1, W3 - 0.6, 0.8, { fontSize: 20, bold: true, color: C.accent4 });', 'txt(s, c[0], x + 0.3, 1.82, W3 - 0.6, 0.75, { fontSize: 19, bold: true, color: C.accent4 });')
rep('txt(s, c[1], x + 0.3, 3.05, W3 - 0.6, 2.2, { fontSize: 16, color: C.background1 }); });', 'txt(s, c[1], x + 0.3, 2.65, W3 - 0.6, 1.95, { fontSize: 15, color: C.background1 }); });')
rep_span('  txt(s, "One model, two arms, one sentence: cups and bowls in the right baskets."', 'txt(s, "Team BiNest", MX, 6.45, CW, 0.35, { fontSize: 14, color: C.accent4 });',
         '''  txt(s, "One model, two arms, one sentence: cups and bowls in the right baskets.", MX, 4.95, CW, 0.45, { fontSize: 20, bold: true, color: C.background1 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 5.6, w: CW, h: 1.2, rectRadius: 0.08, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: nm("Card") });
  txt(s, "Next: live demo", MX + 0.3, 5.68, 3.2, 1.04, { fontSize: 22, bold: true, color: C.background1, valign: "middle", fontFace: THEME.headFontFace });
  txt(s, "Objects and baskets placed arbitrarily. (1) One object, one arm. (2) Two objects, both arms at once. (3) Two same-type objects nested in one basket.", MX + 3.6, 5.68, CW - 3.9, 1.04, { fontSize: 15, color: C.background1, valign: "middle" });''')

# ---- split into blocks
MARK = '// =================================================================== '
head_part, rest = src.split(MARK, 1)
tail_i = rest.index('(async () => {')
body, tail = rest[:tail_i], rest[tail_i:]
chunks = (MARK + body).split(MARK)[1:]
funcs, names = [], []
for ch in chunks:
    label, code = ch.split('\n', 1)
    name = 'S_' + re.sub(r'[^a-z0-9]+', '_', label.strip().lower()).strip('_')
    code = re.sub(r'^section\(".*?"\);\n', '', code, flags=re.M)
    names.append(name)
    funcs.append(f'{MARK}{label}\nfunction {name}() {{\n{code}}}\n')
print(names)
order = '''
const EX = require("./extra.js")({ pres, C, H, THEME, MX, CW, SW, slide, card, txt, head, eq, img, line, path2, box, stat, steps, table, nm, CHART });
section("1. Goal & delivery");
S_1_title(); S_2_task(); S_3_results_at_a_glance(); EX.proposal(); S_4_system_overview();
section("2. Robot learning");
EX.teacher(); S_7_nesting(); S_9_coordination(); S_11_coordinator_results(); S_12_student(); S_13_takeover(); S_15_calibration_method(); S_16_calibration_check(); EX.choices();
section("3. Experiments");
S_18_main_results(); S_19_categories(); S_20_ablations(); S_21_real_observations();
section("4. Challenges & learnings");
EX.challenges(); S_24_limitations(); S_25_conclusion();
section("Appendix");
S_5_grasp(); S_6_null_space(); S_8_release_kick(); S_10_yield_without_stopping(); S_14_simulation(); S_17_safety(); S_22_extensions_results(); S_23_extension_formulations(); S_appendix();

'''
out = head_part + ''.join(funcs) + order + tail
open('build2.js', 'w', encoding='utf-8').write(out)
print('edits', n, 'blocks', len(funcs))
