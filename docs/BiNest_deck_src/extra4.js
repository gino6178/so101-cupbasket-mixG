// extra4.js: v4 rework of Section 2 (slides 5, 6, 7, 8, 11): the team's own algorithms carry their core equations,
// the standard flow-matching head is shown as background. Values in [brackets] are to be filled in by the team.
module.exports = (X) => {
  const { pres, C, H, THEME, MX, CW, SW, slide, card, txt, head, eq, img, line, path2, box, stat, steps, table, nm } = X;
  const GREEN = "DDF2EA", BLUE = "DCE8F5", ORANGE = "FBEFD5";

  // ------------------------------------------------------------------ S5
  function teacher() {
    const s = slide("Privileged teacher for 5-DoF hardware & nesting", "Algorithm one: the teacher is not a replay script; it is designed around the five-joint arm and around what the student will see. The grasp search solves 72 rim-pinch candidates under hard constraints that keep the wrist camera up and forward. During the carry a null-space law turns the hanging vessel upright. For nesting, an integral servo on the measured vessel poses takes cup-in-cup success from 0.58 to 0.94, and a release-swing lead takes bowls from 0.75 to 0.93. Derivations are in A1 to A4.");
    const W4 = (CW - 3 * 0.3) / 4, y0 = 1.58, bh = 0.5;
    ["Approach and grasp", "Carry", "Nest and release", "Check"].forEach((t, i) => { const x = MX + i * (W4 + 0.3);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: y0, w: W4, h: bh, rectRadius: 0.06, fill: { color: C.text1 }, line: { color: C.text1, width: 0.5 }, objectName: nm("Stage") });
      s.addText(t, { x, y: y0, w: W4, h: bh, isTextBox: true, margin: 0, align: "center", valign: "middle", fontSize: 14, bold: true, color: C.background1, objectName: nm("Stage text") });
      if (i < 3) line(s, x + W4, y0 + bh / 2, x + W4 + 0.3, y0 + bh / 2); });
    const W3 = (CW - 0.6) / 3, y = 2.28, h = 3.72;
    const it = [["Camera-aware 5-DoF grasp search", "gmin2", "72 candidates", "18 rim azimuths × 4 leans, each solved by bounded IK. The hard constraints keep the wrist camera up and facing forward, as in the real working posture."],
                ["Null-space uprighting (hinge control)", "null3", "30.3% → 54.3%", "A rim pinch is a hinge: the vessel hangs 50–70°. The carry locks the pad position (3 DoF) and spends the null space on countering the measured tilt."],
                ["Integral closed-loop nesting + swing lead", "nestint1", "0.58 → 0.94", "Cup-in-cup, release error 6.7 → 1.9 mm. Bowls: the aim leads the release swing by κ = (11.5, 4.0) mm: 0.75 → 0.93."]];
    it.forEach((c, i) => { const x = MX + i * (W3 + 0.3); card(s, x, y, W3, h);
      txt(s, c[0], x + 0.2, y + 0.13, W3 - 0.4, 0.32, { fontSize: 14, bold: true, color: C.text2 });
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.15, y: y + 0.55, w: W3 - 0.3, h: 0.95, rectRadius: 0.05, fill: { color: C.background1 }, line: { color: "D5DCE4", width: 0.5 }, objectName: nm("Equation panel") });
      eq(s, c[1], x + 0.25, y + 0.62, W3 - 0.5, { scale: 1.35, maxH: 0.8, center: true });
      txt(s, c[2], x + 0.2, y + 1.62, W3 - 0.4, 0.5, { fontSize: 22, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
      txt(s, c[3], x + 0.2, y + 2.2, W3 - 0.4, 1.45, { fontSize: 13 }); });
    card(s, MX, 6.17, CW, 0.68);
    txt(s, "Fin-Ray blades modelled as spring-linked segments; one automatic re-pick when a release fails. Full derivations: A1–A4.", MX + 0.25, 6.17, CW - 0.5, 0.68, { valign: "middle", fontSize: 13 });
    return s;
  }

  // ------------------------------------------------------------------ S6
  function coordination() {
    const s = slide("Dual-arm space-time coordination & impact", "Algorithm two: a coordinator designed for zero contact and for imitability. A candidate plan, a path variant times a start delay, is accepted only if it clears the partner's committed plan in space and time with a quarter-second padding; a delay is absorbed by warping the plan clock along the unchanged path, so the arm yields without stopping. The margin is two centimetres on purpose: with five or eight, who yields depends on commit order, which the cameras cannot see, and the student's two-arm success fell from 0.74 to 0.47. Result: 35 percent faster than turn-taking with zero contacts.");
    const bw = (CW - 0.6) / 3, bh = 0.62, y1 = 1.55, y2 = 2.45;
    const Xp = (i) => MX + i * (bw + 0.3);
    box(s, Xp(0), y1, bw, bh, "Partner chain", ["committed plan plus predicted follow-up"], BLUE);
    box(s, Xp(1), y1, bw, bh, "Candidates", ["nominal, fly-over 27/30 cm × delays 0–6 s"], H.lt1);
    box(s, Xp(2), y1, bw, bh, "Space-time check", ["clearance ≥ 2 cm, time padding ±0.25 s"], H.lt1);
    box(s, Xp(0), y2, bw, bh, "Commit earliest", ["warp or wait, then retime"], GREEN);
    box(s, Xp(1), y2, bw, bh, "No candidate", ["hold 0.4 s, retry; deadlock: slave retreats"], ORANGE);
    box(s, Xp(2), y2, bw, bh, "Execution shield", ["look ahead 0.2–0.6 s, slow along the path"], ORANGE);
    line(s, Xp(0) + bw, y1 + bh / 2, Xp(1), y1 + bh / 2); line(s, Xp(1) + bw, y1 + bh / 2, Xp(2), y1 + bh / 2);
    const ym = (y1 + bh + y2) / 2;
    path2(s, [[Xp(2) + bw / 2, y1 + bh], [Xp(2) + bw / 2, ym], [Xp(0) + bw / 2, ym], [Xp(0) + bw / 2, y2]]);
    line(s, Xp(1) + bw / 2, ym, Xp(1) + bw / 2, y2);
    path2(s, [[Xp(0) + bw / 2, y2 + bh], [Xp(0) + bw / 2, y2 + bh + 0.14], [Xp(2) + bw / 2, y2 + bh + 0.14], [Xp(2) + bw / 2, y2 + bh]]);
    const TW = 6.6, ty = 3.45, rh = 0.36;
    table(s, [["Setting (same scenes)", "Success", "Time (s)", "Contacts"], ["Turn-taking (Isaac Lab, 459)", ".952", "35.1", "0"], ["Coordinator + retiming (459)", ".946", "22.9 (−35%)", "0"],
              ["Turn-taking (MuJoCo, 256)", ".914", "32.1", "0"], ["Coordinator (MuJoCo, 256)", ".910", "28.3", "0"], ["No coordination (Isaac Lab, 64)", ".859", "—", "28% of ep."]],
      MX, ty, TW, [3.0, 1.0, 1.4, 1.2], { rowH: rh, fs: 12, boldRow: 2 });
    const RX = MX + TW + 0.3, RW = SW - MX - RX;
    card(s, RX, ty, RW, 1.42);
    txt(s, "Space-time feasibility of candidate (k, δ), time padding ±T_p".replace("T_p", "0.25 s"), RX + 0.2, ty + 0.05, RW - 0.4, 0.24, { fontSize: 11, bold: true, color: C.text2 });
    let b = eq(s, "feas", RX + 0.2, ty + 0.31, RW - 0.4, { scale: 1.3 });
    txt(s, "Yield without stopping: path time warp", RX + 0.2, b.bottom + 0.04, RW - 0.4, 0.24, { fontSize: 11, bold: true, color: C.text2 });
    eq(s, "warp2", RX + 0.2, b.bottom + 0.3, RW - 0.4, { scale: 1.15, maxH: 0.42 });
    const iy = ty + 1.5, ih = 6 * rh - 1.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: RX, y: iy, w: RW, h: ih, rectRadius: 0.06, fill: { color: C.text1 }, line: { color: C.text1, width: 0.5 }, objectName: nm("Insight") });
    txt(s, [{ text: "Co-design for imitability. ", options: { bold: true, color: C.accent4 } }, { text: "Why D = 2 cm, not 5 or 8? Larger margins create yields decided by commit order, which RGB cannot see: student two-arm success fell .74 → .47." }],
      RX + 0.2, iy, RW - 0.4, ih, { fontSize: 12, color: C.background1, valign: "middle" });
    const sy = ty + 6 * rh + 0.2, sh = 0.78, kw = CW / 3;
    card(s, MX, sy, CW, sh);
    [["1.6 → 6.6 s", "both arms moving per episode"], ["8.2 → 3.7", "stops per task with retiming"], ["0.703 → 0.835", "student success on two-arm episodes"]].forEach((c, i) => { const x = MX + i * kw;
      txt(s, c[0], x + 0.25, sy, 2.0, sh, { fontSize: 18, bold: true, color: i === 2 ? C.accent3 : C.accent1, valign: "middle", fontFace: THEME.headFontFace });
      txt(s, c[1], x + 2.3, sy, kw - 2.45, sh, { fontSize: 12, valign: "middle" }); });
    txt(s, "Priority: placing > carrying > rest; the earlier commitment wins a tie. Formulas for shield and retiming: A5.", MX, sy + sh + 0.06, CW, 0.26, { fontSize: 11, color: C.accent6 });
    return s;
  }

  // ------------------------------------------------------------------ S7
  function student() {
    const s = slide("Student: π0.5 flow-matching VLA", "Algorithm three starts here. The backbone and the flow-matching head are standard pi0.5; that is the grey card on the left and we only use it. Our decisions are on the right. Actions are a hybrid: joint and slide targets as deltas to the measured state, grippers as absolute targets, in chunks of thirty steps of which ten are executed. And this single end-to-end model replaced our hierarchical line, whose 87 percent skill policy needed true object poses and plateaued near 60 percent from cameras.");
    const ih = 0.56, iw = 2.3, ix = MX, iy = [1.6, 2.24, 2.88, 3.52];
    [["Top image", "320 × 180"], ["Left wrist image", "224 × 168"], ["Right wrist image", "224 × 168"], ["Instruction + state", "14-d, discretized tokens"]].forEach((b, i) => box(s, ix, iy[i], iw, ih, b[0], [b[1]], H.lt1, { ts: 12, ls: 10 }));
    const ex = 3.3, ew = 1.95; box(s, ex, 1.6, ew, 1.84, "Vision encoder", ["SigLIP", "one pass per image"], BLUE);
    const vx = 5.65, vw = 2.2; box(s, vx, 1.6, vw, 2.48, "VLM backbone", ["PaliGemma", "image + text tokens", "prefix representation"], BLUE);
    const ax = 8.25, aw = 2.2; box(s, ax, 1.6, aw, 1.4, "Action expert", ["flow-matching velocity", "10 Euler steps"], GREEN);
    box(s, ax, 3.3, aw, 0.78, "Noise ε ~ N(0, I)", ["flow time 1 → 0"], H.lt1, { ts: 12, ls: 10 });
    const ox = 10.85, ow = SW - MX - 10.85; box(s, ox, 1.6, ow, 1.05, "Action chunk", ["30 × 14: joint deltas,", "grippers, slides"], H.lt1, { ts: 12, ls: 10 });
    box(s, ox, 2.95, ow, 1.13, "Execute 10 steps", ["restore absolute targets,", "then re-infer"], ORANGE, { ts: 12, ls: 10 });
    for (let i = 0; i < 3; i++) line(s, ix + iw, iy[i] + ih / 2, ex, iy[i] + ih / 2);
    line(s, ix + iw, iy[3] + ih / 2, vx, iy[3] + ih / 2); line(s, ex + ew, 2.52, vx, 2.52); line(s, vx + vw, 2.3, ax, 2.3);
    line(s, ax + aw / 2, 3.3, ax + aw / 2, 3.0); line(s, ax + aw, 2.1, ox, 2.1); line(s, ox + ow / 2, 2.65, ox + ow / 2, 2.95);
    const Y = 4.35, HH = 6.85 - Y, LW = 4.3, RW2 = (CW - LW - 0.6) / 2;
    card(s, MX, Y, LW, HH, "F3F4F6");
    txt(s, "Background: standard π0.5 flow-matching head", MX + 0.2, Y + 0.1, LW - 0.4, 0.3, { fontSize: 13, bold: true, color: C.accent6 });
    { const b1 = eq(s, "fm2", MX + 0.2, Y + 0.5, LW - 0.4, { scale: 1.3, maxH: 0.62 }); eq(s, "euler2", MX + 0.2, b1.bottom + 0.14, LW - 0.4, { scale: 1.3, maxH: 0.55 }); }
    txt(s, "Used as published (open-source implementation); not our contribution.", MX + 0.2, Y + 1.95, LW - 0.4, 0.5, { fontSize: 12, color: C.accent6 });
    const x2 = MX + LW + 0.3; card(s, x2, Y, RW2, HH);
    txt(s, "Our choice: hybrid action representation", x2 + 0.2, Y + 0.1, RW2 - 0.4, 0.3, { fontSize: 13, bold: true, color: C.text2 });
    eq(s, "delta", x2 + 0.2, Y + 0.55, RW2 - 0.4, { scale: 1.4 });
    txt(s, "Joint and slide targets are deltas to the measured state; grippers stay absolute because open/close is a discrete decision. Chunk H = 30, execute K = 10 (K = 5: −11.8 pts).", x2 + 0.2, Y + 1.0, RW2 - 0.4, 1.4, { fontSize: 12 });
    const x3 = x2 + RW2 + 0.3;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x3, y: Y, w: RW2, h: HH, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1, width: 0.5 }, objectName: nm("Card") });
    txt(s, "Why it replaced our hierarchical RL line", x3 + 0.2, Y + 0.1, RW2 - 0.4, 0.3, { fontSize: 13, bold: true, color: C.accent4 });
    txt(s, "Hierarchical: Qwen3-VL planner (98.8%) + LSTM-DAgger + residual PPO (87.2% with true poses). Its RGB distillation plateaued near 60%, so we pivoted to one end-to-end π0.5: 84.7% from 3 RGB views. Details: A8–A9.", x3 + 0.2, Y + 0.5, RW2 - 0.4, HH - 0.6, { fontSize: 12, color: C.background1 });
    return s;
  }

  // ------------------------------------------------------------------ S8
  function takeover() {
    const s = slide("Takeover imitation learning & simulation engine", "This is the core learning algorithm. Our teacher is a stateful planner with partner commitments, so step-wise DAgger queries would give temporally incoherent chunks. Instead the teacher takes over from the state the student produced and finishes the task. Two layers of coverage: large deviations come from takeovers triggered by a random time or by a detected failure state; small ones from DART-style noise on the executed command with clean labels. Below are the data, the compute and the two-engine simulation; eight physics substeps fix the soft-contact clamp that I come back to in the lessons.");
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.55, w: CW, h: 0.72, rectRadius: 0.06, fill: { color: C.text1 }, line: { color: C.text1, width: 0.5 }, objectName: nm("Motivation") });
    txt(s, [{ text: "Why trajectory takeover instead of step-wise DAgger? ", options: { bold: true, color: C.accent4 } },
            { text: "Our teacher is a stateful planner with partner commitments: step-wise queries give temporally incoherent chunks; a full takeover from the student's state gives a consistent recovery trajectory." }],
      MX + 0.25, 1.55, CW - 0.5, 0.72, { fontSize: 13, color: C.background1, valign: "middle" });
    const LW = 5.75, RX = MX + LW + 0.3, RW = SW - MX - RX, ty = 2.42;
    head(s, "Algorithm: one takeover round", MX, ty, LW, { fontSize: 14 });
    steps(s, [{ t: "Sample scene and instruction; takeover time ~ U(2, 30) s" }, { t: "The student drives both arms (K = 10, safety layer on)" },
      { t: "Stop at the takeover time or at a detected failure state" }, { t: "The teacher replans from that state and finishes the task" },
      { t: "Keep the teacher segment only if the episode succeeds" }, { t: "Fine-tune the next student from the current weights" }], MX, ty + 0.38, LW, { gap: 0.07, fs: 13 });
    card(s, RX, ty, RW, 2.83);
    txt(s, "Macro recovery: takeovers cover the student's state distribution", RX + 0.2, ty + 0.08, RW - 0.4, 0.26, { fontSize: 12, bold: true, color: C.text2 });
    let b = eq(s, "dset", RX + 0.2, ty + 0.4, RW - 0.4, { scale: 1.3 });
    txt(s, "Triggers: random time U(2, 30) s, or a failure state at rest", RX + 0.2, b.bottom + 0.12, RW - 0.4, 0.26, { fontSize: 12, bold: true, color: C.text2 });
    b = eq(s, "fail", RX + 0.2, b.bottom + 0.44, RW - 0.4, { scale: 1.3 });
    txt(s, "Micro robustness: DART-style execution noise, clean labels", RX + 0.2, b.bottom + 0.12, RW - 0.4, 0.26, { fontSize: 12, bold: true, color: C.text2 });
    eq(s, "dart", RX + 0.2, b.bottom + 0.44, RW - 0.4, { scale: 1.3 });
    const W2 = (CW - 0.3) / 2, by = 5.42, bhh = 1.43;
    card(s, MX, by, W2, bhh); card(s, MX + W2 + 0.3, by, W2, bhh);
    txt(s, [{ text: "Data and compute", options: { bold: true, color: C.text2, breakLine: true } },
            { text: "5,896 sim episodes (3.57 M frames, 3 takeover rounds). 6,000 steps per round, lr 2e-5, batch 128, FSDP on 4 × H100, about 2.5 h per round." }],
      MX + 0.25, by + 0.1, W2 - 0.5, bhh - 0.2, { fontSize: 12, paraSpaceAfter: 3 });
    txt(s, [{ text: "Dual-engine simulation", options: { bold: true, color: C.text2, breakLine: true } },
            { text: "MuJoCo plans teacher IK and capsule checks on CPU. Isaac Lab (Newton backend, 16 recorders × 32 environments, 30 Hz) runs soft contacts and renders RGB on GPU; 8 substeps fix the soft-contact clamp (contact time constant ≥ 2 × physics step)." }],
      MX + W2 + 0.55, by + 0.1, W2 - 0.5, bhh - 0.2, { fontSize: 12, paraSpaceAfter: 3 });
    return s;
  }

  // ------------------------------------------------------------------ S11
  function tradeoffs() {
    const s = slide("Engineering trade-offs & deployment stack", "Two remaining decisions and the runtime. All three views are RGB: the wrist cameras are RGB-only and the backbone is RGB-pretrained, and it is the one modality simulation and the real cell share. The safety layer is a stand-alone filter on joint readings; it cut contact episodes from 15 to 4 on the weaker model and makes no significant difference for BiNest, so it is an optional guard. On the right is the deployment loop and its timing budget: one inference per ten steps, 333 milliseconds, and 33 milliseconds per control step. The bracketed values come from the on-device benchmark.");
    const LW = 6.4, RX = MX + LW + 0.35, RW = SW - MX - RX;
    const qa = [["Why RGB only, without D435 depth?", "Wrist cameras are RGB-only and SigLIP / PaliGemma are RGB-pretrained. Stereo depth on thin vessel rims over a black cloth would also be hard to simulate faithfully, so all three views stay RGB: the one modality that simulation and the real cell share."],
                ["What is the safety layer's role next to a learned policy?", "A stand-alone OSQP filter on joint readings only: 17 ms p99, and 6.6e-7 rad parity with the simulated filter over 25,000 steps. It cut contact episodes 15 → 4 on the weaker mixG and makes no significant difference for BiNest (p = 0.53), so it stays an optional guard on hardware. Details: A7."]];
    qa.forEach((c, i) => { const y = 1.6 + i * 2.68; card(s, MX, y, LW, 2.55);
      txt(s, c[0], MX + 0.25, y + 0.15, LW - 0.5, 0.35, { fontSize: 15, bold: true, color: C.text2 });
      txt(s, c[1], MX + 0.25, y + 0.6, LW - 0.5, 1.85, { fontSize: 14 }); });
    const st = [["Sensors", ["Top RGB 320×180, two wrist RGB 224×168, 14-d state at 30 Hz"], H.lt1, 0.55],
                ["Adapter", ["Joint-zero offset, piecewise-linear gripper map"], H.lt1, 0.55],
                ["Inference", ["openpi π0.5 server, 10 Euler steps, on [device]", "Mode: [synchronous / asynchronous] chunks at 30 Hz"], GREEN, 0.78],
                ["Safety (optional)", ["Stand-alone OSQP CBF filter on joint readings"], ORANGE, 0.55],
                ["Hardware", ["Two SO-ARM101 (5 DoF, Fin-Ray) on slides, via [LeRobot / Python SDK]"], H.lt1, 0.55]];
    let y = 1.6; const gap = 0.14;
    st.forEach((b, i) => { box(s, RX, y, RW, b[3], b[0], b[1], b[2], { ts: 12, ls: 11 });
      if (i < st.length - 1) line(s, RX + RW / 2, y + b[3], RX + RW / 2, y + b[3] + gap); y += b[3] + gap; });
    // timing budget bars (to scale where the value is known)
    const ty = y + 0.08; card(s, RX, ty, RW, 6.85 - ty);
    txt(s, "30 Hz timing budget", RX + 0.2, ty + 0.06, RW - 0.4, 0.26, { fontSize: 12, bold: true, color: C.text2 });
    const bx = RX + 0.2, bwd = RW - 0.4, b1 = ty + 0.62, b2 = ty + 1.3, bhh = 0.24;
    txt(s, "Per chunk: 10 steps = 333 ms", bx, b1 - 0.27, bwd, 0.24, { fontSize: 11 });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: b1, w: bwd, h: bhh, fill: { color: C.background1 }, line: { color: C.accent6, width: 0.75 }, objectName: nm("Budget bar") });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: b1, w: bwd * 0.4, h: bhh, fill: { color: GREEN }, line: { color: C.accent1, width: 0.75, dashType: "dash" }, objectName: nm("Inference bar") });
    txt(s, "policy inference [XX] ms", bx + 0.08, b1, bwd * 0.4, bhh, { fontSize: 10, valign: "middle" });
    txt(s, "Per control step: 33 ms", bx, b2 - 0.27, bwd, 0.24, { fontSize: 11 });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: b2, w: bwd, h: bhh, fill: { color: C.background1 }, line: { color: C.accent6, width: 0.75 }, objectName: nm("Budget bar") });
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: b2, w: bwd * 17 / 33.3, h: bhh, fill: { color: ORANGE }, line: { color: C.accent2, width: 0.75 }, objectName: nm("Safety bar") });
    txt(s, "safety QP 17 ms p99 (dev PC)", bx + 0.08, b2, bwd * 17 / 33.3, bhh, { fontSize: 10, valign: "middle" });
    txt(s, "[ ] = from the on-device benchmark; the dashed bar is not to scale.", bx, b2 + bhh + 0.04, bwd, 0.24, { fontSize: 10, color: C.accent6 });
    return s;
  }
  return { teacher, coordination, student, takeover, tradeoffs };
};
