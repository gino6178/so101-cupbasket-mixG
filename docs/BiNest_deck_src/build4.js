// build.js: BiNest final presentation (English, 16:9 wide). node build.js <out.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SK = "C:/Users/USER/AppData/Local/Claude-Data/claude_pzs8sxrjxfjjc/local-agent-mode-sessions/skills-plugin/9907ff4d-2eb5-459a-b68b-d3edeec11940/6d51147f-9983-426d-9866-dccef703e2f1/skills/pptx";
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const HERE = __dirname;
const OUT = process.argv[2] || path.join(HERE, "BiNest.pptx");
const EQ = JSON.parse(fs.readFileSync(path.join(HERE, "eq/manifest.json"), "utf8"));

const THEME = {
  name: "BiNest", headFontFace: "Arial", bodyFontFace: "Calibri",
  colors: { dk1: "0F1B33", lt1: "FFFFFF", dk2: "14532D", lt2: "EEF3F7", accent1: "1F8A70", accent2: "D99A00", accent3: "2B6CB0",
            accent4: "5EC8BF", accent5: "C0392B", accent6: "64748B", hlink: "2B6CB0", folHlink: "64748B" },
};
const H = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "BiNest: Language-Driven Bimanual Cup and Bowl Tidying";
pres.author = "Team BiNest";
const C = pres.SchemeColor;
const SW = 13.33, MX = 0.6, CW = SW - 2 * MX;

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: H.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.35, w: 6.6, h: 1.2, fontSize: 60, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 2.65, w: 6.6, h: 0.9, fontSize: 24, color: C.accent4, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: H.lt1 },
  objects: [
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 0.32, w: 8, h: 0.3, fontSize: 12, bold: true, color: C.accent1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.62, w: CW, h: 0.8, fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "BiNest", options: { x: MX, y: 7.05, w: 3, h: 0.3, fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 12.03, y: 7.05, w: 0.7, h: 0.3, fontSize: 10, color: H.accent6, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK", background: { color: H.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.62, w: CW, h: 0.8, fontSize: 32, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.03, y: 7.05, w: 0.7, h: 0.3, fontSize: 10, color: H.accent4, align: "right" },
});

const MAXS = +(process.env.MAXS || 999), MINS = +(process.env.MINS || 1), NOTHEME = process.env.NOTHEME === "1";
{ const realAdd = pres.addSlide.bind(pres); let cnt = 0; const dummy = new Proxy({}, { get: () => () => dummy });
  pres.addSlide = (o) => { cnt++; return (cnt > MAXS || cnt < MINS) ? dummy : realAdd(o); }; }
// ------------------------------------------------------------------ helpers
let SEC = "", TIME = "", KICK = "", LAST = null;
function section(t) { SEC = t; pres.addSection({ title: t }); }
function slide(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC });
  s.addText(SEC.toUpperCase() + (KICK ? "  |  " + KICK.toUpperCase() : ""), { placeholder: "body" });
  LAST = s;
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes((TIME ? "[Target " + TIME + "] " : "") + notes);
  return s;
}
let NID = 0;
const nm = (p) => `${p} ${++NID}`;
function card(s, x, y, w, h, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2, width: 0.5 }, objectName: nm("Card") });
}
function txt(s, t, x, y, w, h, o = {}) {
  s.addText(t, Object.assign({ x, y, w, h, isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", align: "left", objectName: nm("Text") }, o));
}
const head = (s, t, x, y, w, o = {}) => txt(s, t, x, y, w, 0.32, Object.assign({ fontSize: 16, bold: true, color: C.text2, valign: "middle" }, o));
function eq(s, key, x, y, maxW, o = {}) {
  const m = EQ[key]; if (!m) throw new Error("no equation " + key);
  let sc = o.scale || 1.5; let w = (m.w / 600) * sc, h = (m.h / 600) * sc;
  if (w > maxW) { const k = maxW / w; w *= k; h *= k; sc *= k; }
  if (o.maxH && h > o.maxH) { const k = o.maxH / h; w *= k; h *= k; sc *= k; }
  if (sc < 1.15) console.log(`WARN eq ${key} scale ${sc.toFixed(2)}`);
  const xx = o.center ? x + (maxW - w) / 2 : x;
  s.addImage({ path: path.join(HERE, "eq", key + ".png"), x: xx, y, w, h, altText: "Equation: " + (o.alt || key), objectName: nm("Equation") });
  return { w, h, bottom: y + h };
}
function img(s, file, x, y, w, h, alt) { s.addImage({ path: path.join(HERE, "img", file), x, y, w, h, altText: alt, objectName: nm("Picture") }); }
function line(s, x1, y1, x2, y2, o = {}) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1,
    line: { color: o.color || C.text1, width: o.width || 1.25, dashType: o.dash ? "dash" : "solid", endArrowType: o.arrow === false ? "none" : "triangle" }, objectName: nm("Connector") });
}
function path2(s, pts, o = {}) { for (let i = 0; i < pts.length - 1; i++) line(s, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], Object.assign({}, o, { arrow: i === pts.length - 2 })); }
function box(s, x, y, w, h, title, lines, fill, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: fill || C.background2 }, line: { color: C.accent6, width: 0.75 }, objectName: nm("Box") });
  const runs = [{ text: title, options: { bold: true, fontSize: o.ts || 13, color: C.text1, breakLine: lines.length > 0 } }];
  lines.forEach((l, i) => runs.push({ text: l, options: { fontSize: o.ls || 11, color: C.text1, breakLine: i < lines.length - 1 } }));
  s.addText(runs, { x: x + 0.05, y, w: w - 0.1, h, isTextBox: true, margin: 0, align: "center", valign: "middle", objectName: nm("Box text") });
}
function stat(s, x, y, w, h, big, label, o = {}) {
  card(s, x, y, w, h, o.fill);
  txt(s, big, x + 0.25, y + 0.18, w - 0.5, o.bh || 0.75, { fontSize: o.bs || 36, bold: true, color: o.color || C.accent1, valign: "middle", fontFace: THEME.headFontFace });
  txt(s, label, x + 0.25, y + 0.18 + (o.bh || 0.75) + 0.05, w - 0.5, h - (o.bh || 0.75) - 0.4, { fontSize: o.ls || 14, color: o.lc || C.text1 });
}
function steps(s, items, x, y, w, o = {}) { // numbered algorithm steps
  const fs = o.fs || 14, gap = o.gap || 0.12; let yy = y;
  items.forEach((it, i) => {
    const tt = it.t || it; const cpl = Math.floor((w - 0.45) * 11.5 * 14 / fs); const hh = Math.ceil(tt.length / cpl) * 0.265 + 0.04;
    s.addShape(pres.shapes.OVAL, { x, y: yy + 0.02, w: 0.32, h: 0.32, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: nm("Step marker") });
    s.addText(String(i + 1), { x, y: yy + 0.02, w: 0.32, h: 0.32, isTextBox: true, margin: 0, align: "center", valign: "middle", fontSize: 12, bold: true, color: C.background1, objectName: nm("Step number") });
    txt(s, it.t || it, x + 0.45, yy, w - 0.45, hh, { fontSize: fs });
    yy += hh + gap;
  });
  return yy;
}
function table(s, rows, x, y, w, colW, o = {}) {
  const fs = o.fs || 13;
  const data = rows.map((r, i) => r.map((c, j) => ({ text: String(c), options: {
    bold: i === 0 || (o.boldRow === i), color: i === 0 ? H.lt1 : H.dk1, fill: { color: i === 0 ? H.dk1 : (i % 2 === 0 ? H.lt2 : H.lt1) },
    fontSize: fs, align: j === 0 ? "left" : (o.align || "center"), valign: "middle" } })));
  s.addTable(data, { x, y, w, colW, rowH: o.rowH || 0.38, border: { type: "solid", pt: 0.5, color: "D5DCE4" }, margin: [0.04, 0.08, 0.04, 0.08], autoPage: false, objectName: nm("Table") });
}
const CHART = { catAxisLabelColor: H.dk1, valAxisLabelColor: H.dk1, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: H.dk1, legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: H.dk1, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: H.dk1,
  valGridLine: { color: "D5DCE4", size: 0.5 }, catGridLine: { style: "none" }, showValue: true, dataLabelPosition: "outEnd", showTitle: true, showLegend: true, legendPos: "b" };

// =================================================================== 1 title
function S_1_title() {
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: SEC });
  s.addText("BiNest", { placeholder: "title" });
  s.addText("Language-driven bimanual\ncup and bowl tidying", { placeholder: "body" });
  txt(s, "One vision-language-action policy, trained with a space-time coordinating teacher, takeover imitation learning and a real-calibrated simulation", 0.7, 3.75, 6.3, 1.3, { fontSize: 18, color: C.background1 });
  txt(s, "Team BiNest  |  Final presentation  |  December 2026", 0.7, 6.35, 6.6, 0.35, { fontSize: 14, color: C.accent4 });
  img(s, "top_real.jpg", 7.75, 0.95, 4.98, 2.63, "Top camera view of the real two-arm cell with baskets, cups and bowls");
  img(s, "top_sim.jpg", 7.75, 3.78, 4.98, 2.63, "The same scene rebuilt in the calibrated simulation");
  txt(s, "Real cell (top) and its calibrated simulation twin (bottom)", 7.75, 6.5, 4.98, 0.3, { fontSize: 11, color: C.accent4 });
  s.addNotes("[Target 0:15] BiNest tidies cups and bowls into baskets with two SO-ARM101 arms from a spoken or typed instruction. A single pi0.5 policy drives both arms. Everything it learned comes from an automated simulation pipeline that we calibrated against the real cell.");
}

}
// =================================================================== 2 task
function S_2_task() {
{
  const s = slide("Task & four hardware-level bottlenecks", "Three baskets, three cups and three bowls are placed anywhere on the table. One sentence names up to two object-basket pairs; same-type objects in one basket must nest. Four things make this hard: millimetre nesting tolerance, a shared workspace, five-joint arms and training data that can only come from simulation.");
  img(s, "top_real.jpg", MX, 1.65, 5.3, 2.8, "Real cell seen from the top camera");
  card(s, MX, 4.65, 5.3, 2.2);
  txt(s, [
    { text: "\u201CPlace the yellow cup into the white basket.\u201D", options: { italic: true, bold: true, color: C.text2, breakLine: true } },
    { text: "Up to two (object, basket) pairs per sentence", options: { bullet: true, breakLine: true } },
    { text: "Same-type objects in one basket must nest", options: { bullet: true, breakLine: true } },
    { text: "RGB only: one top camera, two wrist cameras", options: { bullet: true, breakLine: true } },
    { text: "Two 5-DoF SO-ARM101 arms on linear slides, 30 Hz", options: { bullet: true } },
  ], MX + 0.25, 4.8, 4.8, 1.9, { fontSize: 14, paraSpaceAfter: 4 });
  const X = 6.3, W2 = 3.07, H2 = 2.5, G = 0.3;
  const ch = [["4.5 mm", "Nesting tolerance", "A cup pinched at the rim swings on the contact while it is carried."],
              ["2 arms", "One shared workspace", "Taking turns doubles the time; moving together risks contact and deadlock."],
              ["5 DoF", "Under-actuated arms", "Most gripper orientations are unreachable, so a grasp pose cannot be prescribed."],
              ["Sim only", "Training data", "Geometry and appearance gaps make a simulation-trained policy fail on the robot."]];
  ch.forEach((c, i) => {
    const x = X + (i % 2) * (W2 + G), y = 1.65 + Math.floor(i / 2) * (H2 + 0.2);
    card(s, x, y, W2, H2);
    txt(s, c[0], x + 0.25, y + 0.2, W2 - 0.5, 0.7, { fontSize: 36, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
    txt(s, c[1], x + 0.25, y + 0.95, W2 - 0.5, 0.35, { fontSize: 16, bold: true, color: C.text2 });
    txt(s, c[2], x + 0.25, y + 1.35, W2 - 0.5, 1.0, { fontSize: 14 });
  });
}

}
// =================================================================== 3 results at a glance
function S_3_results_at_a_glance() {
{
  const s = slide("Results at a glance", "The headline numbers. In simulation the policy succeeds in 84.7 percent of 320 fixed episodes against 72.2 for the baseline, finishes nine seconds faster, and the arms touch in 2.5 percent of two-arm episodes without any safety layer. The coordinator and the closed-loop nesting are the two teacher improvements behind it. On real camera frames the model's grasp timing matches the planner after adding six real demonstrations.");
  const st = [["0.847", "Task success on 320 fixed simulated episodes (baseline 0.722)"],
              ["37.1 s", "Mean completion time of successful episodes (baseline 46.2 s)"],
              ["2.5%", "Two-arm episodes with arm-arm contact, no safety layer"],
              ["\u221235%", "Teacher completion time with the space-time coordinator, zero contacts"],
              ["0.58 \u2192 0.94", "Cup-in-cup teacher success with closed-loop nesting"],
              ["1/19 \u2192 19/19", "Grasp timing agreement on real observations after adding 6 real demos"]];
  const W3 = 3.84, H3 = 2.45, G = 0.3;
  st.forEach((c, i) => stat(s, MX + (i % 3) * (W3 + G), 1.65 + Math.floor(i / 3) * (H3 + 0.3), W3, H3, c[0], c[1], { bs: 40, bh: 0.9, ls: 15, color: i < 3 ? C.accent1 : C.accent3 }));
}

}
// =================================================================== 4 system overview
function S_4_system_overview() {
{
  const s = slide("System overview: data, learning, deployment", "Top row: the simulation data engine. A privileged teacher planner produces demonstrations; the student is then run in simulation and the teacher takes over from the states the student reached. Middle row: real demonstrations calibrate the simulation and are mixed into the dataset that fine-tunes pi0.5. Bottom row: at deployment the observation passes a numeric adapter, the policy re-infers every ten steps, and an optional safety layer filters the action.");
  const bw = 2.5, bh = 1.15, x0 = 1.95, px = 2.76, ys = [1.75, 3.6, 5.45];
  const X = (i) => x0 + i * px;
  ["DATA", "LEARNING", "DEPLOY"].forEach((t, i) => txt(s, t, MX, ys[i], 1.2, bh, { fontSize: 12, bold: true, color: C.accent1, valign: "middle" }));
  const A = [["Random scenes", ["Arbitrary baskets, cups, bowls", "Image, timing, physics randomization"]], ["Teacher planner", ["Grasp search, null-space uprighting", "Closed-loop nesting, coordination"]],
             ["Teacher demos", ["Images, state, instruction, action", "Noise injected on execution"]], ["Takeover demos", ["Student runs until a trigger", "Teacher finishes from that state"]]];
  const B = [["Real demos", ["IK-planner driven", "Images and joint angles"]], ["Sim calibration", ["Camera, layout, geometry", "Colour, posture, wording"]],
             ["Mixed dataset", ["Sim demos, takeover demos", "Real demos"]], ["\u03C00.5 student", ["3 images, state, language", "30-step action chunks"]]];
  const D = [["Observation", ["Top and wrist images", "Joint and slide readings"]], ["Numeric adapter", ["Joint zeros", "Gripper range"]],
             ["\u03C00.5 inference", ["Re-infer every 10 steps", "30 Hz control"]], ["Safety layer (optional)", ["Control-barrier-function QP", "on joint readings"]]];
  A.forEach((b, i) => box(s, X(i), ys[0], bw, bh, b[0], b[1], H.lt2));
  B.forEach((b, i) => box(s, X(i), ys[1], bw, bh, b[0], b[1], i < 2 ? "FBEFD5" : "DDF2EA"));
  D.forEach((b, i) => box(s, X(i), ys[2], bw, bh, b[0], b[1], i === 2 ? "DDF2EA" : H.lt1));
  for (let i = 0; i < 3; i++) { line(s, X(i) + bw, ys[0] + bh / 2, X(i + 1), ys[0] + bh / 2); line(s, X(i) + bw, ys[2] + bh / 2, X(i + 1), ys[2] + bh / 2); }
  line(s, X(0) + bw, ys[1] + bh / 2, X(1), ys[1] + bh / 2); line(s, X(2) + bw, ys[1] + bh / 2, X(3), ys[1] + bh / 2);
  const mid01 = (ys[0] + bh + ys[1]) / 2, mid12 = (ys[1] + bh + ys[2]) / 2;
  line(s, X(2) + bw / 2, ys[0] + bh, X(2) + bw / 2, ys[1]);                                                      // teacher demos -> dataset
  path2(s, [[X(3) + 0.6, ys[0] + bh], [X(3) + 0.6, mid01], [X(2) + bw - 0.5, mid01], [X(2) + bw - 0.5, ys[1]]]);  // takeover demos -> dataset
  line(s, X(3) + bw - 0.6, ys[1], X(3) + bw - 0.6, ys[0] + bh);                                                   // student -> back to sim
  txt(s, "student runs in sim", X(3) + bw - 0.5, mid01 - 0.13, 1.4, 0.26, { fontSize: 10, color: C.accent6 });
  path2(s, [[X(1) + bw / 2, ys[1]], [X(1) + bw / 2, mid01], [X(0) + bw / 2, mid01], [X(0) + bw / 2, ys[0] + bh]], { dash: true }); // calibration -> scenes
  path2(s, [[X(0) + bw / 2, ys[1] + bh], [X(0) + bw / 2, mid12 - 0.12], [X(2) + 0.5, mid12 - 0.12], [X(2) + 0.5, ys[1] + bh]]);    // real demos -> dataset
  path2(s, [[X(3) + bw / 2, ys[1] + bh], [X(3) + bw / 2, mid12 + 0.12], [X(2) + bw / 2, mid12 + 0.12], [X(2) + bw / 2, ys[2]]]);   // weights -> inference
  txt(s, "Dashed: calibration updates the simulation", X(0), 6.72, 5, 0.26, { fontSize: 10, color: C.accent6 });
}

}
// =================================================================== 5 grasp
function S_5_grasp() {
{
  const s = slide("A1  Grasp planning for a 5-DoF arm", "The teacher plans on a kinematic model with full state. Inverse kinematics is a bounded nonlinear least-squares problem over five joints and the slide, solved with an analytic Jacobian. Because five revolute joints cannot reach every orientation, we do not prescribe one grasp pose: 18 rim azimuths times 4 leans are solved and the cheapest feasible one is taken. The frame keeps the jaws parallel to the wall and leans about the closing axis so the wrist camera faces up.");
  const LW = 5.95, RX = 6.85, RW = 5.88;
  card(s, MX, 1.65, LW, 5.2);
  head(s, "Bounded inverse kinematics", MX + 0.25, 1.8, LW - 0.5);
  let b = eq(s, "ik", MX + 0.25, 2.25, LW - 0.5, { alt: "bounded least-squares IK with position, rotation and slide-preference residuals" });
  b = eq(s, "ikjac", MX + 0.25, b.bottom + 0.25, LW - 0.5, { alt: "analytic Jacobian with the inverse left Jacobian of SO(3)" });
  txt(s, [
    { text: "Trust-region least squares from several seeds; weights 100, 1 and 30 on position, rotation and slide preference", options: { bullet: true, breakLine: true } },
    { text: "x = 5 joints + slide; the slide preference makes the arm translate first, then reach forward", options: { bullet: true, breakLine: true } },
    { text: "The remaining pose error is passed on to the candidate search", options: { bullet: true } },
  ], MX + 0.25, b.bottom + 0.3, LW - 0.5, 1.9, { paraSpaceAfter: 5 });
  card(s, RX, 1.65, RW, 2.55);
  head(s, "Rim-pinch grasp frame", RX + 0.25, 1.8, RW - 0.5);
  b = eq(s, "frame1", RX + 0.25, 2.2, RW - 0.5, { scale: 1.3, alt: "fingertip target on the inner wall at pinch depth" });
  b = eq(s, "frame3a", RX + 0.25, b.bottom + 0.2, RW - 0.5, { scale: 1.3, alt: "gripper axes parallel to the wall" });
  b = eq(s, "frame3b", RX + 0.25, b.bottom + 0.15, RW - 0.5, { scale: 1.3, alt: "rotation leaned by beta about the closing axis" });
  txt(s, "Jaws parallel to the wall (\u03BA = 0.5); lean \u03B2 raises the camera side", RX + 0.25, b.bottom + 0.15, RW - 0.5, 0.3, { fontSize: 12, color: C.accent6 });
  card(s, RX, 4.4, RW, 2.45);
  head(s, "Candidate selection: 18 azimuths \u00D7 4 leans", RX + 0.25, 4.5, RW - 0.5);
  b = eq(s, "gcost", RX + 0.25, 4.95, RW - 0.5, { alt: "grasp cost: position error, rotation error, camera penalty, pan, clearance, place reachability" });
  txt(s, "Feasible only if", RX + 0.25, b.bottom + 0.18, 1.5, 0.3, { fontSize: 14 });
  eq(s, "gfeas", RX + 1.75, b.bottom + 0.2, RW - 2.0, { alt: "rotation error at most 10 degrees, camera side up at least 20 degrees, lens forward" });
}

}
// =================================================================== 6 null space
function S_6_null_space() {
{
  const s = slide("A2  Hinge model and null-space uprighting", "A rim pinch is a hinge about the rim tangent: the vessel hangs fifty to seventy degrees below the jaws. During the carry we constrain only the pad position and use the remaining freedom to turn the gripper against the measured vessel tilt. The Fin-Ray blades are simulated as a pseudo-rigid-body chain, and every motion segment is a minimum-jerk quintic timed by joint and slide speed limits.");
  const LW = 6.35, RX = 7.25, RW = 5.48;
  card(s, MX, 1.65, LW, 3.75);
  head(s, "Uprighting in the null space of the position task", MX + 0.25, 1.8, LW - 0.5);
  txt(s, "The vessel hangs 50\u201370\u00B0 below the jaws. The carry constrains the pad position only (3 DoF) and spends the rest on turning the gripper against the measured tilt.", MX + 0.25, 2.2, LW - 0.5, 0.85);
  let b = eq(s, "null1", MX + 0.25, 3.15, LW - 0.5);
  b = eq(s, "null2", MX + 0.25, b.bottom + 0.22, LW - 0.5);
  b = eq(s, "null3", MX + 0.25, b.bottom + 0.22, LW - 0.5);
  txt(s, "\u03BB = 1e-4, \u03BC = 1e-3, uprighting gain 0.3", MX + 0.25, b.bottom + 0.15, LW - 0.5, 0.3, { fontSize: 12, color: C.accent6 });
  stat(s, MX, 5.6, LW, 1.25, "30.3% \u2192 54.3%", "Scripted teacher success with uprighting", { bs: 28, bh: 0.5, ls: 14 });
  card(s, RX, 1.65, RW, 2.3);
  head(s, "Fin-Ray blade: pseudo-rigid-body chain", RX + 0.25, 1.8, RW - 0.5);
  b = eq(s, "prb", RX + 0.25, 2.3, RW - 0.5);
  txt(s, "Rigid segments joined by torsional springs. The blade wraps the rim, so the gripper always closes fully on a shallow pinch.", RX + 0.25, b.bottom + 0.2, RW - 0.5, 0.9);
  card(s, RX, 4.15, RW, 2.7);
  head(s, "Minimum-jerk segments", RX + 0.25, 4.3, RW - 0.5);
  b = eq(s, "quintic", RX + 0.25, 4.8, RW - 0.5);
  b = eq(s, "segT", RX + 0.25, b.bottom + 0.22, RW - 0.5);
  txt(s, "Joint limit 2.0 rad/s (0.8 holding a vessel), slide 0.09 m/s", RX + 0.25, b.bottom + 0.18, RW - 0.5, 0.3, { fontSize: 12, color: C.accent6 });
}

}
// =================================================================== 7 nesting
function S_7_nesting() {
{
  const s = slide("A3  Closed-loop nesting within 4.5 mm", "A cup goes into another cup only if its bottom centre is within 4.5 millimetres of the lower cup's axis. Open-loop placement misses by 6.7 millimetres in the median because of joint steady-state error and arm sag. The teacher therefore hovers 8 millimetres above the lower rim and runs an integral servo on the measured vessel positions, plunges when the error is small and the cup is still, and checks again before opening.");
  const LW = 6.6, RX = 7.5, RW = 5.23;
  card(s, MX, 1.65, LW, 5.2);
  head(s, "Integral tip servo on measured vessel poses", MX + 0.25, 1.8, LW - 0.5);
  txt(s, "Tolerance", MX + 0.25, 2.33, 1.2, 0.3); eq(s, "nesttol", MX + 1.5, 2.33, 3.5);
  txt(s, "Error", MX + 0.25, 3.0, 1.2, 0.3); let b = eq(s, "nesterr", MX + 1.5, 2.85, 4.0);
  txt(s, "Correction", MX + 0.25, b.bottom + 0.32, 1.2, 0.3); b = eq(s, "nestint", MX + 0.25, b.bottom + 0.7, LW - 0.5);
  txt(s, "Plunge when", MX + 0.25, b.bottom + 0.25, 1.4, 0.3); b = eq(s, "nesttrig", MX + 0.25, b.bottom + 0.62, LW - 0.5);
  txt(s, "Gain 1 /s, speed cap 8 mm/s, hover 8 mm, trigger at max(2 mm, 0.4 \u00D7 tolerance)", MX + 0.25, b.bottom + 0.2, LW - 0.5, 0.3, { fontSize: 12, color: C.accent6 });
  head(s, "Algorithm: closed-loop nest release", RX, 1.7, RW);
  const yy = steps(s, [{ t: "Arrive 15 mm high and hover above the lower rim", h: 0.3 }, { t: "Servo the fingertip until the trigger holds (plan clock paused)", h: 0.55 },
    { t: "Plunge in 0.3 s while still correcting the horizontal error", h: 0.55 }, { t: "Open only if the error is within tolerance \u2212 0.5 mm; otherwise back up and retry, at most 3 times" }], RX, 2.15, RW);
  const W3 = (RW - 0.3) / 2;
  stat(s, RX, 5.0, W3, 1.85, "0.58 \u2192 0.94", "Cup-in-cup teacher success (0.90 on 134 held-out scenes)", { bs: 20, bh: 0.5, ls: 13 });
  stat(s, RX + W3 + 0.3, 5.0, W3, 1.85, "6.7 \u2192 1.9 mm", "Median error at release", { bs: 20, bh: 0.5, ls: 13, color: C.accent3 });
}

}
// =================================================================== 8 release kick
function S_8_release_kick() {
{
  const s = slide("A4  Release-swing compensation and re-pick", "When the jaws open, the vessel swings back along the fixed jaw. For a bowl on a bowl we measured about ten millimetres radially. A bowl inside a bowl does not centre itself, so that offset alone reaches the tilt limit. We shift the servo target by the measured swing, release higher so the blade is not trapped between the bowls, and re-pick once if the vessel is still not placed.");
  const LW = 6.2, RX = 7.1, RW = 5.63;
  card(s, MX, 1.65, LW, 5.2);
  head(s, "The vessel swings back when the jaws open", MX + 0.25, 1.8, LW - 0.5);
  txt(s, [
    { text: "Bowl on bowl: 10.3 \u00B1 2.4 mm radial, 3.9 \u00B1 3.4 mm tangential", options: { bullet: true, breakLine: true } },
    { text: "No self-centring: 0.033 rad of tilt per mm, so 10 mm reaches the 0.35 rad limit", options: { bullet: true } },
  ], MX + 0.25, 2.25, LW - 0.5, 1.1, { paraSpaceAfter: 5 });
  txt(s, "Servo target shifted along the tip-to-vessel direction:", MX + 0.25, 3.45, LW - 0.5, 0.3);
  const b = eq(s, "kick", MX + 0.25, 3.9, LW - 0.5);
  txt(s, [
    { text: "Release height 22.4 mm keeps the blade above the lower rim", options: { bullet: true, breakLine: true } },
    { text: "Trigger and release thresholds 3 mm and 5 mm", options: { bullet: true, breakLine: true } },
    { text: "Re-pick once if not placed, tilt < 1.2 rad and height < 12 cm", options: { bullet: true } },
  ], MX + 0.25, b.bottom + 0.3, LW - 0.5, 1.6, { paraSpaceAfter: 5 });
  s.addChart(pres.charts.BAR, [{ name: "Open loop", labels: ["Cup in cup (93 scenes)", "Bowl in bowl (84 scenes)"], values: [0.581, 0.75] },
                               { name: "Closed loop", labels: ["Cup in cup (93 scenes)", "Bowl in bowl (84 scenes)"], values: [0.935, 0.93] }],
    Object.assign({}, CHART, { x: RX, y: 1.65, w: RW, h: 4.0, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [H.accent6, H.accent1], title: "Teacher success in nesting scenes",
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", dataLabelFormatCode: "0.00", objectName: "Nesting chart" }));
  stat(s, RX, 5.8, RW, 1.05, "3 mm", "Median offset of the released bowl", { bs: 24, bh: 0.4, ls: 13 });
}

}
// =================================================================== 9 coordination
function S_9_coordination() {
{
  const s = slide("Dual-arm coordination in space-time", "Both arms share the space above the baskets. Each arm's plan comes from the planner; the coordinator decides when it starts, which carry path it uses and whether it slows down. Arms are capsule sets. A candidate, which is a path variant times a start delay, is accepted only if it clears the partner's committed plan chain by two centimetres at every time sample with a quarter-second temporal padding. The earliest finish wins.");
  const bw = 1.95, bh = 1.25, gx = 0.28, x0 = MX, y1 = 1.9, y2 = 4.15;
  const X = (i) => x0 + i * (bw + gx);
  box(s, X(0), y1, bw, bh, "Partner chain", ["committed plan plus", "predicted follow-up"], "DCE8F5");
  box(s, X(1), y1, bw, bh, "Candidates", ["nominal, fly-over 27/30 cm", "\u00D7 delays 0\u20136 s"], H.lt1);
  box(s, X(2), y1, bw, bh, "Space-time check", ["clearance \u2265 2 cm", "time padding \u00B10.25 s"], H.lt1);
  box(s, X(0), y2, bw, bh, "Commit earliest", ["warp or wait", "then retime"], "DDF2EA");
  box(s, X(1), y2, bw, bh, "No candidate", ["hold 0.4 s, retry", "deadlock: slave retreats"], "FBEFD5");
  box(s, X(2), y2, bw, bh, "Execution shield", ["look ahead 0.2\u20130.6 s", "slow along the path"], "FBEFD5");
  line(s, X(0) + bw, y1 + bh / 2, X(1), y1 + bh / 2); line(s, X(1) + bw, y1 + bh / 2, X(2), y1 + bh / 2);
  const ym = (y1 + bh + y2) / 2;
  path2(s, [[X(2) + bw / 2, y1 + bh], [X(2) + bw / 2, ym], [X(0) + bw / 2, ym], [X(0) + bw / 2, y2]]);
  line(s, X(1) + bw / 2, ym, X(1) + bw / 2, y2);
  path2(s, [[X(0) + bw / 2, y2 + bh], [X(0) + bw / 2, y2 + bh + 0.3], [X(2) + bw / 2, y2 + bh + 0.3], [X(2) + bw / 2, y2 + bh]]);
  txt(s, "Priority: placing > carrying > rest; the earlier commitment wins a tie. The master avoids the slave's current pose; the slave avoids the master's whole chain.", MX, 5.95, 6.4, 0.9, { fontSize: 13 });
  const RX = 7.45, RW = 5.28;
  card(s, RX, 1.65, RW, 5.2);
  head(s, "Clearance between capsule sets", RX + 0.25, 1.8, RW - 0.5);
  let b = eq(s, "clear", RX + 0.25, 2.25, RW - 0.5);
  txt(s, "Links, blade segments and the held vessel; within 3 mm of exact mesh distance", RX + 0.25, b.bottom + 0.12, RW - 0.5, 0.5, { fontSize: 12, color: C.accent6 });
  head(s, "Feasibility of candidate (k, \u03B4)", RX + 0.25, b.bottom + 0.75, RW - 0.5);
  b = eq(s, "feas", RX + 0.25, b.bottom + 1.2, RW - 0.5);
  txt(s, "D = 2 cm, time padding 0.25 s, sampled every 0.1 s", RX + 0.25, b.bottom + 0.12, RW - 0.5, 0.3, { fontSize: 12, color: C.accent6 });
  head(s, "Earliest finish wins", RX + 0.25, b.bottom + 0.55, RW - 0.5);
  eq(s, "choose", RX + 0.25, b.bottom + 1.0, RW - 0.5);
}

}
// =================================================================== 10 yield without stopping
function S_10_yield_without_stopping() {
{
  const s = slide("Yielding without stopping", "Three mechanisms keep the arms moving. A delay is absorbed by warping the plan clock along the unchanged path instead of waiting at the start. During execution a shield looks 0.2 to 0.6 seconds ahead and slows the lower-priority arm's plan clock. And chains of free-motion segments are retimed as one path, so the arm cruises through junctions instead of stopping at each.");
  const G = 0.3, Y = 1.65, HH = 4.2, WS = [3.13, 4.07, 4.33];
  const cols = [["Path time warp", ["warp2"], "A delay δ is absorbed by slowing along the unchanged path (window W = 3δ) instead of waiting at the start."],
                ["Execution shield", ["shield2", "rate2"], "Every 3 control steps the lower-priority arm slows its plan clock when the look-ahead clearance falls below D (γ = 5 /s)."],
                ["Path retiming", ["vmax", "fwdbwd2"], "Chained free-motion segments become one path with rounded corners; a forward-backward pass keeps each segment's own limits."]];
  let cx = MX;
  cols.forEach((c, i) => {
    const x = cx, W3 = WS[i]; cx += W3 + G;
    card(s, x, Y, W3, HH);
    head(s, c[0], x + 0.2, Y + 0.15, W3 - 0.4);
    txt(s, c[2], x + 0.2, Y + 0.6, W3 - 0.4, 1.35);
    let yy = Y + 2.1;
    c[1].forEach((k) => { const b = eq(s, k, x + 0.2, yy, W3 - 0.4, { scale: 1.3 }); yy = b.bottom + 0.3; });
  });
  const W2 = (CW - G) / 2;
  card(s, MX, 6.05, W2, 0.8);
  txt(s, [{ text: "Waiting pose  ", options: { bold: true, color: C.text2 } }, { text: "shoulder tucked 0.6 rad: idle distance between the arms 4.8 \u2192 13 cm" }], MX + 0.25, 6.05, W2 - 0.5, 0.8, { valign: "middle" });
  card(s, MX + W2 + G, 6.05, W2, 0.8);
  txt(s, [{ text: "Deadlock  ", options: { bold: true, color: C.text2 } }, { text: "master blocked for 1.5 s: the slave retreats and replans" }], MX + W2 + G + 0.25, 6.05, W2 - 0.5, 0.8, { valign: "middle" });
}

}
// =================================================================== 11 coordinator results
function S_11_coordinator_results() {
{
  const s = slide("Coordinator: 35% faster, zero contacts", "Against strict turn-taking on the same scenes, the coordinator cuts the teacher's completion time from 35.1 to 22.9 seconds in Isaac Lab with no arm contact and the same success rate. Without any coordination, 28 percent of episodes have a contact. The student that imitates these demonstrations improves on two-arm episodes from 0.703 to 0.835.");
  s.addChart(pres.charts.BAR, [{ name: "Turn-taking", labels: ["Isaac Lab, 459 scenes (with retiming)", "MuJoCo, 256 episodes"], values: [35.1, 32.1] },
                               { name: "Space-time coordinator", labels: ["Isaac Lab, 459 scenes (with retiming)", "MuJoCo, 256 episodes"], values: [22.9, 28.3] }],
    Object.assign({}, CHART, { x: MX, y: 1.65, w: 6.3, h: 5.2, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [H.accent6, H.accent1], title: "Teacher completion time (s)",
      valAxisMinVal: 0, valAxisMaxVal: 40, valAxisMajorUnit: 10, dataLabelFormatCode: "0.0", objectName: "Coordinator time chart" }));
  const RX = 7.2, RW = 5.53;
  table(s, [["Setting", "Success", "Contacts"], ["Turn-taking (Isaac Lab)", ".952", "0"], ["Coordinator + retiming", ".946", "0"], ["Turn-taking (MuJoCo)", ".914", "0"], ["Coordinator", ".910", "0"], ["No coordination (64 ep.)", ".859", "28% of ep."]],
    RX, 1.65, RW, [2.93, 1.2, 1.4]);
  const W2 = (RW - 0.3) / 2;
  stat(s, RX, 4.2, W2, 1.25, "1.6 \u2192 6.6 s", "both arms moving per episode", { bs: 22, bh: 0.45, ls: 13 });
  stat(s, RX + W2 + 0.3, 4.2, W2, 1.25, "8.2 \u2192 3.7", "stops per task with retiming", { bs: 22, bh: 0.45, ls: 13 });
  stat(s, RX, 5.6, RW, 1.25, "0.703 \u2192 0.835", "student success on two-arm episodes after imitating the coordinator", { bs: 22, bh: 0.45, ls: 13, color: C.accent3 });
}

}
// =================================================================== 12 student
function S_12_student() {
{
  const s = slide("Student: \u03C00.5 flow-matching VLA", "The student is pi0.5 fine-tuned with the open-source implementation. Three images, the instruction and the discretized state go through the PaliGemma backbone; the action expert integrates a flow-matching velocity field from noise to a thirty-step chunk of fourteen-dimensional actions. Joints are predicted as deltas to the current state, the gripper as an absolute value. We execute ten steps and re-infer.");
  const ih = 0.62, iw = 2.3, ix = MX, iy = [1.7, 2.42, 3.14, 3.86];
  [["Top image", "320 \u00D7 180"], ["Left wrist image", "224 \u00D7 168"], ["Right wrist image", "224 \u00D7 168"], ["Instruction + state", "14-d, discretized tokens"]].forEach((b, i) => box(s, ix, iy[i], iw, ih, b[0], [b[1]], H.lt1, { ts: 12, ls: 10 }));
  const ex = 3.3, ew = 1.95; box(s, ex, 1.7, ew, 2.06, "Vision encoder", ["SigLIP", "one pass per image"], "DCE8F5");
  const vx = 5.65, vw = 2.2; box(s, vx, 1.7, vw, 2.78, "VLM backbone", ["PaliGemma", "image + text tokens", "prefix representation"], "DCE8F5");
  const ax = 8.25, aw = 2.2; box(s, ax, 1.7, aw, 1.6, "Action expert", ["flow-matching velocity", "10 Euler steps"], "DDF2EA");
  box(s, ax, 3.6, aw, 0.88, "Noise \u03B5 ~ N(0, I)", ["flow time 1 \u2192 0"], H.lt1, { ts: 12, ls: 10 });
  const ox = 10.85, ow = SW - MX - 10.85; box(s, ox, 1.7, ow, 1.15, "Action chunk", ["30 \u00D7 14: joint deltas,", "grippers, slides"], H.lt1, { ts: 12, ls: 10 });
  box(s, ox, 3.2, ow, 1.28, "Execute 10 steps", ["restore absolute targets,", "then re-infer"], "FBEFD5", { ts: 12, ls: 10 });
  for (let i = 0; i < 3; i++) line(s, ix + iw, iy[i] + ih / 2, ex, iy[i] + ih / 2);
  line(s, ix + iw, iy[3] + ih / 2, vx, iy[3] + ih / 2); line(s, ex + ew, 2.73, vx, 2.73); line(s, vx + vw, 2.5, ax, 2.5);
  line(s, ax + aw / 2, 3.6, ax + aw / 2, 3.3); line(s, ax + aw, 2.27, ox, 2.27); line(s, ox + ow / 2, 2.85, ox + ow / 2, 3.2);
  const W3 = 3.84, G = 0.3, Y = 4.8, HH = 2.05;
  [["Training objective", "fm2"], ["Inference", "euler2"], ["Action representation", "delta"]].forEach((c, i) => {
    const x = MX + i * (W3 + G); card(s, x, Y, W3, HH); head(s, c[0], x + 0.2, Y + 0.12, W3 - 0.4);
    eq(s, c[1], x + 0.2, Y + 0.62, W3 - 0.4, { scale: 1.3, maxH: 0.6 });
  });
  txt(s, "Flow matching between noise and the demonstrated chunk", MX + 0.2, Y + 1.3, W3 - 0.4, 0.6, { fontSize: 12, color: C.accent6 });
  txt(s, "H = 30, executed K = 10; K = 5 was worse (0.648 vs 0.766)", MX + W3 + G + 0.2, Y + 1.3, W3 - 0.4, 0.6, { fontSize: 12, color: C.accent6 });
  txt(s, "m = 0 on gripper dims (absolute), 1 elsewhere (delta to the state)", MX + 2 * (W3 + G) + 0.2, Y + 1.3, W3 - 0.4, 0.6, { fontSize: 12, color: C.accent6 });
}

}
// =================================================================== 13 takeover
function S_13_takeover() {
{
  const s = slide("Takeover data collection", "A student trained only on teacher demonstrations has no data for the states it drifts into. Classic DAgger queries the teacher at every visited state, but our teacher is a planner with internal plans, so per-step labels would be incoherent. Instead the teacher takes over from the state the student produced and finishes the task. Takeover is triggered by a random time or by a detected failure state, and only successful episodes are kept.");
  const LW = 5.9, RX = 6.85, RW = 5.88;
  head(s, "Algorithm: one takeover round", MX, 1.7, LW);
  steps(s, [{ t: "Sample a scene and an instruction; draw the takeover time from U(2, 30) s" }, { t: "The student drives both arms (K = 10, safety layer on)", h: 0.55 },
    { t: "Stop at the takeover time or when a failure state is detected" }, { t: "The teacher replans from the current state and finishes; a held vessel goes straight to placing", h: 0.8 },
    { t: "Keep the teacher segment only if the episode succeeds", h: 0.3 }, { t: "Fine-tune the next student from the current weights", h: 0.3 }], MX, 2.15, LW, { gap: 0.14 });
  card(s, RX, 1.65, RW, 4.15);
  head(s, "Aggregated dataset", RX + 0.25, 1.8, RW - 0.5);
  let b = eq(s, "dset", RX + 0.25, 2.25, RW - 0.5);
  head(s, "Failure-state trigger (vessel at rest)", RX + 0.25, b.bottom + 0.25, RW - 0.5);
  b = eq(s, "fail", RX + 0.25, b.bottom + 0.7, RW - 0.5);
  txt(s, "tilted, perched or displaced; or held still in the air (stall)", RX + 0.25, b.bottom + 0.1, RW - 0.5, 0.3, { fontSize: 12, color: C.accent6 });
  head(s, "Teacher demos: noise on execution, clean labels", RX + 0.25, b.bottom + 0.5, RW - 0.5);
  eq(s, "dart", RX + 0.25, b.bottom + 0.95, RW - 0.5);
  card(s, MX, 6.0, CW, 0.85);
  txt(s, "Training set: 5,896 simulated episodes, 3.57 M frames, three takeover rounds.  Each round: 6,000 steps, lr 2e-5, batch 128, 4 \u00D7 H100, about 2.5 h.", MX + 0.25, 6.0, CW - 0.5, 0.85, { valign: "middle" });
}

}
// =================================================================== 14 simulation
function S_14_simulation() {
{
  const s = slide("A6  Simulation: randomization and the physics fix", "All data come from Isaac Lab with the Newton physics backend and three rendered cameras per environment. Every episode resamples scene layout, appearance, image formation, camera poses, timing and dynamics. One physics detail mattered: the solver clamps the soft-contact time constant to twice the step, which made cups interpenetrate and get ejected. Eight physics substeps removed it and restored the gain of a takeover round.");
  const W3 = 2.2, HH = 1.6, G = 0.2, X0 = MX;
  const cats = [["Scene", "Baskets sampled in 12 \u00D7 62 cm, yaw \u00B134\u00B0; objects in any free spot"], ["Appearance", "Object hue, saturation, value, albedo exponent; arm colours; backgrounds"],
                ["Image", "Colour temperature 2700\u20137000 K, exposure 0.5\u20131.8\u00D7, shadows, noise, blur"], ["Cameras", "Top \u00B13 cm, \u00B13\u00B0; wrist mount \u00B14 mm, \u00B14\u00B0, lens distortion"],
                ["Timing", "Top frames 2\u20134 steps late, wrist 1\u20133, actions 0\u20132"], ["Body and physics", "Encoder ticks, PD gains \u00B130%, mass \u00B130%, friction 0.3\u20130.9"]];
  cats.forEach((c, i) => { const x = X0 + (i % 3) * (W3 + G), y = 1.65 + Math.floor(i / 3) * (HH + G); card(s, x, y, W3, HH);
    txt(s, c[0], x + 0.15, y + 0.12, W3 - 0.3, 0.3, { fontSize: 14, bold: true, color: C.text2 }); txt(s, c[1], x + 0.15, y + 0.47, W3 - 0.3, HH - 0.55, { fontSize: 12 }); });
  txt(s, "Platform: Isaac Lab with the Newton physics backend; teacher kinematics planned on a MuJoCo model and executed in Isaac Lab; vessels built from 16 thin wall segments.", MX, 5.25, 7.0, 0.9, { fontSize: 13 });
  const RX = 8.0, RW = 4.73;
  card(s, RX, 1.65, RW, 2.3);
  head(s, "Sensor and timing models", RX + 0.25, 1.8, RW - 0.5);
  let b = eq(s, "lat", RX + 0.25, 2.3, RW - 0.5);
  txt(s, "Delayed frames; quantized, biased, noisy encoders", RX + 0.25, b.bottom + 0.15, RW - 0.5, 0.3, { fontSize: 12, color: C.accent6 });
  card(s, RX, 4.15, RW, 2.7);
  head(s, "Contact time constant", RX + 0.25, 4.3, RW - 0.5);
  b = eq(s, "solref", RX + 0.25, 4.78, RW - 0.5);
  txt(s, "The solver clamps soft contacts to twice the step: cups interpenetrated and were ejected. With 8 substeps per control step this disappeared (+3.7 points for the same takeover round).", RX + 0.25, b.bottom + 0.18, RW - 0.5, 1.5, { fontSize: 13 });
}

}
// =================================================================== 15 calibration method
function S_15_calibration_method() {
{
  const s = slide("Real-to-sim calibration from planner demos", "Randomization only covers differences inside its range. If the centre of the simulated distribution is off, widening the range does not help. The real demonstrations are driven by an IK planner and record images together with joint angles, so forward kinematics tells us where things are in the real scene. From twenty such episodes we identify the joint conventions, the top-camera pose, the table layout distribution, object sizes, colours, and the wording and grasp posture.");
  const W3 = 3.84, HH = 2.5, G = 0.3;
  const it = [["Joint and gripper conventions", "adapter", "Zero offsets from grasp heights: \u0394q = (0, 0, \u22120.1117, 0, 0.0128) rad"],
              ["Top-camera extrinsics", "pnp", "FK fingertip vs image blob while carrying, plus tags; no roll, known focal"],
              ["Object geometry", "iou", "Frustum silhouette fitted to the image mask"],
              ["Table layout", null, "FK fingertip at jaw close and open gives each episode's object start and drop point; baskets fitted as boxes. Their statistics define the sampled layout."],
              ["Colour", "albedo", "Measured sRGB as paint; the old exponent range U(1, 2.2) washed colours out"],
              ["Wording and posture", null, "Instruction vocabulary and the 42\u00B0 median grasp lean match the real demos; the scene is then rebuilt and the joint trajectory replayed for an overlay check."]];
  it.forEach((c, i) => {
    const x = MX + (i % 3) * (W3 + G), y = 1.65 + Math.floor(i / 3) * (HH + 0.2);
    card(s, x, y, W3, HH);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.17, w: 0.34, h: 0.34, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: nm("Step marker") });
    s.addText(String(i + 1), { x: x + 0.2, y: y + 0.17, w: 0.34, h: 0.34, isTextBox: true, margin: 0, align: "center", valign: "middle", fontSize: 12, bold: true, color: C.background1, objectName: nm("Step number") });
    txt(s, c[0], x + 0.65, y + 0.17, W3 - 0.85, 0.34, { fontSize: 15, bold: true, color: C.text2, valign: "middle" });
    if (c[1]) { const b = eq(s, c[1], x + 0.2, y + 0.7, W3 - 0.4, { scale: 1.3, maxH: 0.85 }); txt(s, c[2], x + 0.2, y + 1.65, W3 - 0.4, 0.8, { fontSize: 12, color: C.accent6 }); }
    else txt(s, c[2], x + 0.2, y + 0.7, W3 - 0.4, 1.7, { fontSize: 13 });
  });
}

}
// =================================================================== 16 calibration check
function S_16_calibration_check() {
{
  const s = slide("Calibration check: pixel-level overlay", "To verify, we rebuild one real episode from the measured coordinates and replay the recorded joint trajectory in simulation. The top view overlays over the whole episode. The wrist view matches in object size; a residual offset of seven to twelve pixels remains at working poses, which we list as a limitation.");
  const RW = 2.6, RX = SW - MX - RW, g = 0.15, X0 = MX, iw = (RX - 0.3 - MX - 2 * g) / 3;
  ["Real", "Simulation", "50% blend"].forEach((t, i) => txt(s, t, X0 + i * (iw + g), 1.6, iw, 0.28, { fontSize: 12, bold: true, color: C.accent6 }));
  const th = iw / (1280 / 676);
  ["top_real.jpg", "top_sim.jpg", "top_blend.jpg"].forEach((f, i) => img(s, f, X0 + i * (iw + g), 1.92, iw, th, ["Real top view", "Simulated top view of the rebuilt scene", "Half-and-half blend of real and simulated top views"][i]));
  const wh = iw / (672 / 468), wy = 1.92 + th + 0.5;
  txt(s, "Left wrist camera, joint trajectory replayed", X0, wy - 0.33, 6, 0.28, { fontSize: 12, bold: true, color: C.accent6 });
  ["wrist1_real.jpg", "wrist1_sim.jpg", "wrist1_blend.jpg"].forEach((f, i) => img(s, f, X0 + i * (iw + g), wy, iw, wh, ["Real wrist view of a yellow cup", "Simulated wrist view at the same joint angles", "Blend of real and simulated wrist views"][i]));
  txt(s, "One real episode rebuilt from measured coordinates; the recorded joint trajectory is replayed in simulation.", X0, wy + wh + 0.15, RX - 0.3 - MX, 0.3, { fontSize: 12, color: C.accent6 });
  const st = [["2.7 px", "top-camera reprojection RMS"], ["≤ 2 px", "tag positions, sim vs real"], ["57.1 vs 56.7 px", "cup diameter in the wrist view"], ["25 / 27", "real baskets inside the sampled layout"], ["93–94%", "teacher success, calibrated layouts (1,600 ep.)"]];
  st.forEach((c, i) => { const y = 1.65 + i * 1.05; card(s, RX, y, RW, 0.95);
    txt(s, c[0], RX + 0.2, y + 0.08, RW - 0.4, 0.4, { fontSize: 18, bold: true, color: C.accent1, valign: "middle", fontFace: THEME.headFontFace });
    txt(s, c[1], RX + 0.2, y + 0.5, RW - 0.4, 0.4, { fontSize: 12, valign: "top" }); });
}

}
// =================================================================== 17 safety
function S_17_safety() {
{
  const s = slide("A7  Safety layer: barrier functions on joints", "The safety layer is an optional action filter in the form of VLSA/AEGIS. We changed the obstacle from a static object to the other arm and the control input from an end-effector twist to the twelve joint and slide velocities. It needs only the measured joint angles. The module is ported as a stand-alone filter: it reproduces the simulated filter over twenty-five thousand steps and solves within the control period on a development PC.");
  const LW = 6.9, RX = 7.8, RW = 4.93;
  card(s, MX, 1.65, LW, 3.75);
  head(s, "Ellipsoid barrier and QP over both arms' velocities", MX + 0.25, 1.8, LW - 0.5);
  let b = eq(s, "hij", MX + 0.25, 2.3, LW - 0.5);
  b = eq(s, "qp", MX + 0.25, b.bottom + 0.3, LW - 0.5);
  txt(s, "u: the 12 joint and slide velocities of both arms; \u03B1 = 10; each capsule is wrapped in an ellipsoid", MX + 0.25, b.bottom + 0.2, LW - 0.5, 0.5, { fontSize: 12, color: C.accent6 });
  card(s, MX, 5.6, LW, 1.25);
  txt(s, "Policy shield (no solver): hold neither, one or both arms", MX + 0.25, 5.68, LW - 0.5, 0.3, { fontSize: 14, bold: true, color: C.text2 });
  eq(s, "pshield", MX + 0.25, 6.08, LW - 0.5, { scale: 1.3, maxH: 0.62 });
  head(s, "Algorithm: per control step", RX, 1.7, RW);
  steps(s, [{ t: "Capsules of both arms from measured joints, wrapped in ellipsoids", h: 0.55 }, { t: "Keep at most 6 pairs closer than 10 cm", h: 0.3 },
    { t: "If the policy command violates a row, solve the QP with OSQP", h: 0.55 }, { t: "Integrate the separating directions; output s + u* \u0394t", h: 0.55 }], RX, 2.15, RW, { gap: 0.14 });
  const W2 = (RW - 0.3) / 2;
  stat(s, RX, 5.0, W2, 1.85, "6.6e-7 rad", "max deviation from the simulated filter over 25,000 replayed steps", { bs: 20, bh: 0.45, ls: 12 });
  stat(s, RX + W2 + 0.3, 5.0, W2, 1.85, "17 ms", "99th-percentile QP time on a development PC (33 ms cycle)", { bs: 20, bh: 0.45, ls: 12, color: C.accent3 });
}

}
// =================================================================== 18 main results
function S_18_main_results() {
{
  const s = slide("Main result: 0.847 success on 320 episodes", "Evaluation uses 320 fixed simulated episodes: 84 need one arm, 236 need both. No safety layer, sixty-second limit. BiNest gains 12.5 points over the baseline, finishes nine seconds faster and has contact in 2.5 percent of two-arm episodes. Fixed scenes allow a paired sign test: against the intermediate model it wins 50 and loses 28 episodes, p equals 0.017.");
  const L = ["Single-arm (84)", "Two-arm (236)", "All (320)"];
  s.addChart(pres.charts.BAR, [{ name: "Baseline v6", labels: L, values: [0.774, 0.703, 0.722] }, { name: "mixG (intermediate)", labels: L, values: [0.821, 0.737, 0.759] }, { name: "BiNest", labels: L, values: [0.881, 0.835, 0.847] }],
    Object.assign({}, CHART, { x: MX, y: 1.65, w: 7.2, h: 5.2, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [H.accent6, H.accent4, H.accent1], title: "Success rate by episode type",
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", dataLabelFormatCode: "0.000", objectName: "Main result chart" }));
  const RX = 8.1, RW = SW - MX - 8.1, W2 = (RW - 0.3) / 2;
  stat(s, RX, 1.65, W2, 1.55, "+12.5 pts", "success vs baseline", { bs: 24, bh: 0.5, ls: 13 });
  stat(s, RX + W2 + 0.3, 1.65, W2, 1.55, "\u22129.1 s", "completion time (46.2 \u2192 37.1 s)", { bs: 24, bh: 0.5, ls: 13 });
  stat(s, RX, 3.4, W2, 1.55, "2.5%", "contact episodes (mixG 6.4%)", { bs: 24, bh: 0.5, ls: 13 });
  stat(s, RX + W2 + 0.3, 3.4, W2, 1.55, "p = 0.017", "paired sign test vs mixG, 50 W / 28 L", { bs: 22, bh: 0.5, ls: 13, color: C.accent3 });
  card(s, RX, 5.15, RW, 1.7);
  txt(s, [{ text: "Teacher upper bound: ", options: { bold: true, color: C.text2 } }, { text: "0.963 success, 26.1 s, no contacts.", options: { breakLine: true } },
          { text: "Evaluation noise: ", options: { bold: true, color: C.text2 } }, { text: "two independent runs of the same weights gave 0.828 and 0.847." }], RX + 0.2, 5.25, RW - 0.4, 1.5, { fontSize: 13, paraSpaceAfter: 6 });
}

}
// =================================================================== 19 categories
function S_19_categories() {
{
  const s = slide("Where the student falls short of the teacher", "By task category, the student is close to the teacher everywhere except nesting two cups, where it succeeds in 4 of 22 episodes against 20 for the teacher. The student's aim error before release is about fourteen millimetres against a 4.5 millimetre tolerance: one top-image pixel spans six to nine millimetres and the wrist view is blocked by the held cup at that moment.");
  const L = ["Cup + cup, nested (22)", "Bowl + bowl, nested (24)", "Cup + bowl, same basket (49)", "Two tasks, one arm (21)", "Two arms, different baskets (150)", "Single task (54)"];
  s.addChart(pres.charts.BAR, [{ name: "BiNest", labels: L, values: [4 / 22, 17 / 24, 42 / 49, 16 / 21, 139 / 150, 53 / 54] }, { name: "Teacher", labels: L, values: [20 / 22, 19 / 24, 47 / 49, 20 / 21, 148 / 150, 54 / 54] }],
    Object.assign({}, CHART, { x: MX, y: 1.65, w: 7.6, h: 5.2, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 45, chartColors: [H.accent1, H.accent6], title: "Success rate by task category",
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", dataLabelFormatCode: "0.00", dataLabelPosition: "inEnd", dataLabelColor: H.lt1, objectName: "Category chart" }));
  const RX = 8.5, RW = SW - MX - 8.5;
  stat(s, RX, 1.65, RW, 1.6, "4 / 22 vs 20 / 22", "cup-in-cup: student vs teacher", { bs: 26, bh: 0.55, ls: 14, color: C.accent5 });
  stat(s, RX, 3.45, RW, 1.6, "14 mm vs 4.5 mm", "student aim error before release vs nesting tolerance", { bs: 26, bh: 0.55, ls: 14, color: C.accent5 });
  card(s, RX, 5.25, RW, 1.6);
  txt(s, "One top-image pixel spans 6\u20139 mm, and the wrist view is blocked by the held cup during the approach. Totals: 271 / 320 for BiNest, 308 / 320 for the teacher.", RX + 0.2, 5.35, RW - 0.4, 1.4, { fontSize: 13 });
}

}
// =================================================================== 20 ablations
function S_20_ablations() {
{
  const s = slide("Ablations and other improvement methods", "Left: design choices. Re-inferring every ten steps beats every five. Teaching with a larger safety margin makes the student's two arms wait for each other, because who yields depends on commitment order, which the images do not show. The safety layer helps the weaker model and is no longer needed by BiNest. Right: published methods applied on top of BiNest with their public code; none exceeded it on this task.");
  const LW = 6.15, RX = 7.05, RW = SW - MX - 7.05;
  head(s, "Design choices (overall success unless noted)", MX, 1.65, LW);
  table(s, [["Comparison", "Result"], ["Re-inference interval K = 10 vs 5", ".766 vs .648"], ["Teacher margin 2 / 5 / 8 cm (two-arm ep.)", ".74 / .47 / .49"], ["Takeover round after the physics fix", "+3.7 points"],
            ["Safety layer off / on, mixG", "contacts 15 / 4; .759 / .803"], ["Safety layer off / on, BiNest", "contacts 6 / 6; .828 / .809"], ["Input resolution 224 vs 448", ".828 vs .738"]],
    MX, 2.1, LW, [3.45, 2.7], { rowH: 0.52, fs: 13 });
  head(s, "Methods applied on top of BiNest", RX, 1.65, RW);
  table(s, [["Method", "Result", "Reference"], ["DSRL: noise-space RL", ".57\u2013.69", ".85"], ["\u03C0RL: online fine-tuning", ".779", ".873"], ["RECAP: advantage conditioning", ".781", ".816"],
            ["Spatial Forcing: alignment loss", ".766", ".847"], ["Extra takeovers at stacking events", ".756", ".828"], ["Extra takeovers at failure states", ".763", ".828"]],
    RX, 2.1, RW, [3.28, 1.1, 1.3], { rowH: 0.52, fs: 13 });
  card(s, MX, 5.95, CW, 0.9);
  txt(s, "Reference = BiNest on the same evaluation path as each method. DSRL and \u03C0RL share one symptom: the policy is sensitive to exploration noise, so success drops during RL training.", MX + 0.25, 5.95, CW - 0.5, 0.9, { fontSize: 13, valign: "middle" });
}

}
// =================================================================== 21 real observations
function S_21_real_observations() {
{
  const s = slide("Real observations: grasp timing 1/19 \u2192 19/19", "We have not yet measured closed-loop success on the robot, so this is an offline test. Real demonstration frames and states are fed to the model through the adapter, and we check whether the model starts closing the gripper when the planner did and keeps it closed while carrying. The simulation-only model did so once in nineteen cases; with six real demonstrations co-trained it is nineteen of nineteen, including episodes held out from training. Mixing them in directly lowered simulated success, which is why we regenerate demonstrations in the calibrated simulation instead.");
  const LW = 6.4, RX = 7.3, RW = SW - MX - 7.3;
  txt(s, "Offline replay: real frames and states go through the adapter into the model; we check whether it starts closing the gripper when the planner did and keeps it closed while carrying.", MX, 1.65, LW, 1.15);
  table(s, [["Model", "Starts closing", "Stays closed", "Sim success"], ["BiNest (sim data only)", "1 / 19", ".89", ".847"], ["+ 6 real demos co-trained", "19 / 19", "1.00", ".772"]],
    MX, 2.95, LW, [2.6, 1.4, 1.2, 1.2], { rowH: 0.5, fs: 13 });
  stat(s, MX, 4.75, 3.05, 2.1, "5 / 5", "on real episodes held out from training", { bs: 30, bh: 0.6, ls: 14 });
  card(s, MX + 3.35, 4.75, 3.05, 2.1);
  txt(s, "A few real demos fix the decisions on real frames, but direct mixing cost simulated success. We therefore regenerate demos in the calibrated simulation.", MX + 3.55, 4.87, 2.65, 1.9, { fontSize: 13 });
  const iw = (RW - 0.15) / 2, ih = iw / (640 / 360);
  txt(s, "Real cell and the calibrated arbitrary-layout simulation", RX, 1.6, RW, 0.28, { fontSize: 12, bold: true, color: C.accent6 });
  ["scat0.jpg", "scat1.jpg", "scat2.jpg", "scat3.jpg"].forEach((f, i) => img(s, f, RX + (i % 2) * (iw + 0.15), 1.92 + Math.floor(i / 2) * (ih + 0.15), iw, ih, i === 0 ? "Real top view" : "Simulated top view with randomized layout and lighting"));
  txt(s, "Top-left: real. Others: simulated scenes with random layout, lighting and backgrounds.", RX, 1.92 + 2 * ih + 0.25, RW, 0.5, { fontSize: 11, color: C.accent6 });
}

}
// =================================================================== 22 extensions results
function S_22_extensions_results() {
{
  const s = slide("A8  Explored modules: the hierarchical line", "Beyond the end-to-end policy, these modules were each validated in simulation and form the hierarchical and perception side of the project: a fine-tuned vision-language planner, residual reinforcement learning on a frozen imitation policy, a reset curriculum, memory-based imitation, a synthetic localization noise model, gripper trigger shields, arm de-occlusion and a policy shield.");
  const W3 = 3.84, HH = 1.6, G = 0.3;
  const it = [["Language task planner", "6.3% \u2192 98.8%", "exact plans on 3,257 held-out samples; Qwen3-VL + LoRA; failure detection 99.0%"],
              ["Bounded residual PPO", "32.1% \u2192 87.2%", "on a frozen LSTM policy; 8 nodes \u00D7 16,384 envs"],
              ["Memory imitation", "0% \u2192 32.1%", "memoryless MLP vs LSTM with 3 DAgger rounds"],
              ["Mid-demo reset curriculum", "27.1% \u2192 38.1%", "at equal training budget"],
              ["Synthetic localization noise", "78.7\u201381.3%", "downstream success; rendered perception 77.3%"],
              ["Gripper trigger shield", "42\u201346% \u2192 61.9%", "bias on close and open decisions"],
              ["Arm de-occlusion", "49.3% \u2192 90.1%", "hidden-object pixels: inpainting vs backward query + surface map"],
              ["Policy shield", "3/64 \u2192 1/64", "contact episodes"],
              ["Student capacity", "26.1% \u2192 36.1%", "LSTM 512 \u00D7 2 vs 1024 \u00D7 3"]];
  it.forEach((c, i) => { const x = MX + (i % 3) * (W3 + G), y = 1.65 + Math.floor(i / 3) * (HH + 0.2); card(s, x, y, W3, HH);
    txt(s, c[0], x + 0.2, y + 0.1, W3 - 0.4, 0.3, { fontSize: 14, bold: true, color: C.text2 });
    txt(s, c[1], x + 0.2, y + 0.42, W3 - 0.4, 0.5, { fontSize: 24, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
    txt(s, c[2], x + 0.2, y + 0.95, W3 - 0.4, 0.6, { fontSize: 12 }); });
}

}
// =================================================================== 23 extension formulations
function S_23_extension_formulations() {
{
  const s = slide("A9  Explored modules: formulations", "For reference, the formulation of each extension module: the residual action with a gripper mask and the PPO objective, the frontier curriculum over buckets of remaining steps, low-rank adaptation and arm assignment for the planner, ray-plane localization from the top image, the autoregressive localization noise model, the backward query used for de-occlusion and the gripper trigger rule.");
  const W2 = (CW - 0.3) / 2, HH = 1.0;
  const it = [["Residual action (gripper masked)", "res"], ["PPO clipped objective", "ppo"], ["Reset curriculum over buckets", "cur"], ["Memory imitation + DAgger mixture", "bc"], ["Planner: arm assignment", "assign"],
              ["Top-view localization: ray-plane", "ray"], ["Synthetic localization noise, AR(1)", "ar1"], ["De-occlusion: backward query", "deocc"], ["Gripper trigger shield", "grip2"], ["Planner fine-tuning: LoRA", "lora"]];
  it.forEach((c, i) => { const x = MX + (i % 2) * (W2 + 0.3), y = 1.6 + Math.floor(i / 2) * (HH + 0.07); card(s, x, y, W2, HH);
    txt(s, c[0], x + 0.2, y + 0.06, W2 - 0.4, 0.28, { fontSize: 12, bold: true, color: C.text2 });
    eq(s, c[1], x + 0.2, y + 0.38, W2 - 0.4, { scale: 1.25, maxH: 0.56 }); });
}

}
// =================================================================== 24 limitations
function S_24_limitations() {
{
  const s = slide("Limitations & concrete engineering roadmap", "We want to be explicit about what is not yet shown. Real-robot results are offline replay only; closed-loop success on the robot still has to be measured. The wrist camera has a residual offset. Cup nesting is the weakest category. Object sizes are image estimates. And the model trained in the calibrated simulation is still being evaluated.");
  const W2 = (CW - 0.3) / 2;
  card(s, MX, 1.65, W2, 4.6); card(s, MX + W2 + 0.3, 1.65, W2, 4.6, "DDF2EA");
  head(s, "Limitations", MX + 0.25, 1.8, W2 - 0.5);
  steps(s, [{ t: "Real-robot evidence is offline replay; closed-loop success on the robot is not yet measured", h: 0.55 }, { t: "Real joint tracking error is 3.5\u20134\u00D7 the simulated one; its effect is not evaluated", h: 0.55 },
    { t: "Wrist-camera view still offset by 7\u201312 px at working poses", h: 0.55 }, { t: "Cup nesting is the weakest category (4 / 22)", h: 0.3 }, { t: "Object sizes are image estimates; basket width and wall height unresolved", h: 0.55 }],
    MX + 0.25, 2.3, W2 - 0.5, { gap: 0.2 });
  const x2 = MX + W2 + 0.3;
  head(s, "Next steps", x2 + 0.25, 1.8, W2 - 0.5);
  steps(s, [{ t: "Measure closed-loop success on the robot with a fixed number of trials per task type", h: 0.55 }, { t: "Finish evaluating the model trained in the calibrated simulation (1,600 teacher and takeover demos)", h: 0.55 },
    { t: "Hardware system identification: measure servo backlash and PD lag to close the 3.5–4× tracking gap; calibrate the wrist-camera mount and joint zeros" }, { t: "Close the nesting loop: wrist-view crop-zoom or a short visual servo at the final release" }],
    x2 + 0.25, 2.3, W2 - 0.5, { gap: 0.2 });
}

}
// =================================================================== 25 conclusion
function S_25_conclusion() {
{
  const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: SEC });
  s.addText("Conclusion", { placeholder: "title" });
  const W3 = 3.84, G = 0.3;
  const it = [["A teacher built for the hardware", "Rim-pinch grasp search for 5-DoF arms, null-space uprighting, closed-loop nesting (0.58 \u2192 0.94) and a space-time coordinator (35% faster, zero contacts)."],
              ["A student trained on its own states", "\u03C00.5 with takeover demos reaches 0.847 on 320 episodes (baseline 0.722), 9 s faster, with contact in 2.5% of two-arm episodes."],
              ["A simulation measured from reality", "A few planner-driven real demos identify camera, layout, sizes and colours; the simulation overlays the real frames at 2.7 px."]];
  it.forEach((c, i) => { const x = MX + i * (W3 + G);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w: W3, h: 3.5, rectRadius: 0.08, fill: { color: "1B2B4D" }, line: { color: "1B2B4D", width: 0.5 }, objectName: nm("Card") });
    txt(s, c[0], x + 0.3, 2.1, W3 - 0.6, 0.8, { fontSize: 20, bold: true, color: C.accent4 });
    txt(s, c[1], x + 0.3, 3.05, W3 - 0.6, 2.2, { fontSize: 16, color: C.background1 }); });
  txt(s, "One model, two arms, one sentence: cups and bowls in the right baskets.", MX, 5.85, CW, 0.5, { fontSize: 20, bold: true, color: C.background1 });
  txt(s, "Team BiNest", MX, 6.45, CW, 0.35, { fontSize: 14, color: C.accent4 });
  s.addNotes("Three things carry the result: a teacher designed around the hardware's limits, a student trained on the states it actually reaches, and a simulation whose parameters were measured from the real cell. Thank you.");
}

}
// =================================================================== appendix
function S_appendix() {
{
  const s = slide("A10  Problem formulation and evaluation protocol", "Reference slide: observation and action spaces, the placement predicate used for success, and the paired sign test used to compare two models on the same fixed episodes.");
  card(s, MX, 1.65, CW, 1.25); head(s, "Observation and action (30 Hz)", MX + 0.25, 1.75, 5);
  eq(s, "obs", MX + 0.25, 2.25, CW - 0.5);
  txt(s, "State: left joints and gripper, right joints and gripper, two slides. Actions are position targets in the same layout.", MX + 6.3, 2.2, CW - 6.55, 0.6, { fontSize: 12, color: C.accent6 });
  card(s, MX, 3.1, CW, 1.75); head(s, "Placement predicate; an episode succeeds if it holds for every commanded pair within 60 s", MX + 0.25, 3.2, CW - 0.5);
  eq(s, "placed", MX + 0.25, 3.75, CW - 0.5);
  card(s, MX, 5.05, CW, 1.8); head(s, "Paired sign test on the fixed episodes", MX + 0.25, 5.15, 6);
  eq(s, "sign", MX + 0.25, 5.7, 6);
  txt(s, "W, L: episodes where only one of the two models succeeds. A contact episode is one in which the two arms' collision meshes touch at any control step.", MX + 6.6, 5.6, CW - 6.85, 1.1, { fontSize: 13 });
}
{
  const s = slide("A11  Hyperparameters", "Reference slide with the main settings of each module.");
  table(s, [["Module", "Settings"],
    ["Student", "\u03C00.5; chunk of 30 steps \u00D7 14 dims; execute 10; joints as deltas, grippers absolute; 10 Euler steps"],
    ["Training", "6,000 steps per round; lr 2e-5; batch 128; 4 \u00D7 H100 with sharded parameters"],
    ["Grasp planning", "18 azimuths; leans 20, 30, 40, 50\u00B0; camera side up \u2265 20\u00B0; rotation error \u2264 10\u00B0; wall-tilt factor 0.5"],
    ["Closed-loop nesting", "hover 8 mm; trigger 2 mm; release \u03B5 \u2212 0.5 mm; gain 1 /s; 8 mm/s; at most 3 retries"],
    ["Coordination", "D = 2 cm; time padding 0.25 s; step 0.1 s; fly-over 27 and 30 cm; 8 delays in 0\u20136 s; look-ahead 0.2 / 0.4 / 0.6 s; deadlock 1.5 s"],
    ["Takeover", "takeover time ~ U(2, 30) s; failure state: tilt > 0.35 rad, perched > 2 cm or moved > 3 cm at rest; about 1,000 demos per round"],
    ["Safety layer", "\u03B1 = 10; active below 10 cm; at most 6 pairs; margin 0\u20132 cm"],
    ["Simulation", "30 Hz control; 8 physics substeps; 16 recorders \u00D7 32 environments"]],
    MX, 1.65, CW, [2.2, CW - 2.2], { rowH: 0.56, fs: 13, align: "left" });
}
const REFS = [
 "[1] K. Black et al., \u03C00: A vision-language-action flow model for general robot control, arXiv:2410.24164, 2024",
 "[2] Physical Intelligence, \u03C00.5: a VLA model with open-world generalization, arXiv:2504.16054, 2025",
 "[3] L. Beyer et al., PaliGemma: A versatile 3B VLM for transfer, arXiv:2407.07726, 2024",
 "[4] Y. Lipman et al., Flow matching for generative modeling, arXiv:2210.02747, 2022",
 "[5] T. Zhao et al., Learning fine-grained bimanual manipulation with low-cost hardware, RSS 2023",
 "[6] NVIDIA, GR00T N1: An open foundation model for generalist humanoid robots, arXiv:2503.14734, 2025",
 "[7] L. X. Shi et al., Hi Robot: Open-ended instruction following with hierarchical VLA models, arXiv:2502.19417, 2025",
 "[8] S. Ross, G. Gordon, J. A. Bagnell, A reduction of imitation learning to no-regret online learning, AISTATS 2011",
 "[9] M. Laskey et al., DART: Noise injection for robust imitation learning, CoRL 2017",
 "[10] A. Mandlekar et al., What matters in learning from offline human demonstrations, arXiv:2108.03298, 2021",
 "[11] L. Ankile et al., From imitation to refinement: residual RL for precise assembly, arXiv:2407.16677, 2024",
 "[12] X. Yuan et al., Policy Decorator: Model-agnostic online refinement, arXiv:2412.13630, 2024",
 "[13] M. Bauza et al., DemoStart: Demonstration-led auto-curriculum, arXiv:2409.06613, 2024",
 "[14] M. Erdmann, T. Lozano-P\u00E9rez, On multiple moving objects, Algorithmica, 1987",
 "[15] A. Kimmel, K. Bekris, Scheduling pick-and-place tasks for dual-arm manipulators, ICAPS PlanRob 2016",
 "[16] J. Mainprice, D. Berenson, Human-robot collaborative manipulation planning, IROS 2013",
 "[17] S. Li, J. Shah, Safe and efficient high-dimensional motion planning in space-time, ICRA 2019",
 "[18] J. Flowers et al., Spatio-temporal avoidance of predicted occupancy, arXiv:2307.03909, 2023",
 "[19] W. Guo et al., Efficient multi-robot motion planning by randomized scheduling, arXiv:2412.00366, 2024",
 "[20] K. Gao et al., Toward holistic planning and control for dual-arm rearrangement, arXiv:2404.06758, 2024",
 "[21] H. Pham, Q.-C. Pham, Time-optimal path parameterization by reachability analysis, IEEE T-RO, 2018",
 "[22] P. Huang et al., APEX-MR: Multi-robot asynchronous planning and execution, arXiv:2503.15836, 2025",
 "[23] M. \u010C\u00E1p et al., Prioritized planning for trajectory coordination of multiple robots, IEEE T-ASE, 2015",
 "[24] M. Phillips, M. Likhachev, SIPP: Safe interval path planning for dynamic environments, ICRA 2011",
 "[25] H. Ma et al., Searching with consistent prioritization for multi-agent path finding, AAAI 2019",
 "[26] K. Kant, S. Zucker, Toward efficient trajectory planning: the path-velocity decomposition, IJRR, 1986",
 "[27] A. Ames et al., Control barrier function based quadratic programs, IEEE TAC, 2017",
 "[28] S. Hu et al., VLSA: VLA models with plug-and-play safety constraint layer, arXiv:2512.11891, 2025",
 "[29] R. R\u00F6mer et al., Path-consistent safety filtering for diffusion policies, arXiv:2511.06385, 2025",
 "[30] H. Deng et al., SafeBimanual: Diffusion-based trajectory optimization, arXiv:2508.18268, 2025",
 "[31] J. Tobin et al., Domain randomization for sim-to-real transfer, IROS 2017",
 "[32] A. Maddukuri et al., Sim-and-real co-training, arXiv:2503.24361, 2025",
 "[33] T. Lin et al., Sim-to-real RL for vision-based dexterous manipulation, arXiv:2502.20396, 2025",
 "[34] R. Singh et al., DextrAH-RGB: Visuomotor policies to grasp anything, arXiv:2412.01791, 2024",
 "[35] A. Wagenmaker et al., Steering your diffusion policy with latent space RL, arXiv:2506.15799, 2025",
 "[36] K. Chen et al., \u03C0RL: Online RL fine-tuning for flow-based VLA models, arXiv:2510.25889, 2025",
 "[37] Physical Intelligence, \u03C0*0.6: a VLA that learns from experience, arXiv:2511.14759, 2025",
 "[38] F. Li et al., Spatial Forcing: Implicit spatial representation alignment, arXiv:2510.12276, 2025",
 "[39] Y. Dai et al., AimBot: A simple auxiliary visual cue, arXiv:2508.08113, 2025",
 "[40] L. L. Howell, Compliant Mechanisms, Wiley, 2001",
 "[41] T. Flash, N. Hogan, The coordination of arm movements, J. Neurosci., 1985",
 "[42] M. Mittal et al., Orbit: A unified simulation framework for robot learning, IEEE RA-L, 2023",
 "[43] E. Todorov, T. Erez, Y. Tassa, MuJoCo: A physics engine for model-based control, IROS 2012",
 "[44] B. Stellato et al., OSQP: An operator splitting solver for quadratic programs, Math. Prog. Comp., 2020",
 "[45] J. Schulman et al., Proximal policy optimization algorithms, arXiv:1707.06347, 2017",
 "[46] Qwen Team, Qwen3-VL, Hugging Face model card, 2025",
 "[47] E. J. Hu et al., LoRA: Low-rank adaptation of large language models, arXiv:2106.09685, 2021",
 "[48] C. Zhang et al., Efficiently reconstructing dynamic scenes one D4RT at a time, arXiv:2512.08924, 2025",
];
for (let p = 0; p < 2; p++) {
  const s = slide(`A${12 + p}  References (${p + 1}/2)`, "Reference list.");
  const part = REFS.slice(p * 24, p * 24 + 24), W2 = (CW - 0.4) / 2;
  for (let c = 0; c < 2; c++) {
    const col = part.slice(c * 12, c * 12 + 12);
    txt(s, col.map((r, i) => ({ text: r, options: { breakLine: i < col.length - 1 } })), MX + c * (W2 + 0.4), 1.65, W2, 5.2, { fontSize: 11, paraSpaceAfter: 7 });
  }
}

}

const XX = { pres, C, H, THEME, MX, CW, SW, slide, card, txt, head, eq, img, line, path2, box, stat, steps, table, nm, CHART, sec: () => SEC };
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

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (!NOTHEME) await applyTheme(OUT, THEME);
  console.log("DECK_OK", OUT);
})();
