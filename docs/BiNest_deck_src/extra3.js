// extra3.js: slides written for v3 (18 main slides, rubric order). Values in [brackets] are to be filled in by the team.
module.exports = (X) => {
  const { pres, C, H, THEME, MX, CW, SW, slide, card, txt, head, eq, img, line, path2, box, stat, steps, table, nm, CHART } = X;
  const GREEN = "DDF2EA", BLUE = "DCE8F5", ORANGE = "FBEFD5";

  // ------------------------------------------------------------------ S3
  function proposal() {
    const s = slide("From proposal to final system (pivot & status)", "We built what we proposed, measured it, and pivoted on the data. The hierarchical line worked in simulation: 98.8 percent exact plans from the fine-tuned planner and 87.2 percent from residual PPO. But that skill policy needs true object poses, and its camera-based distillation stopped near 60 percent. End-to-end pi0.5 with takeover demonstrations reaches 84.7 percent from RGB and language, so we stopped the hierarchical line. The two orange rows are still open: results on the robot and on-device timing.");
    const rows = [["Proposed", "Status", "What we deliver, and why"],
      ["Language-driven two-arm tidying with nesting, arbitrary placement", "Delivered (simulation)", "One π0.5 policy: 84.7% success on 320 episodes, 9 s faster than the baseline."],
      ["VLM task planner and verifier (Qwen3-VL)", "Built → Pivoted", "98.8% exact plans, 99.0% failure detection (Qwen3-VL + LoRA). No planner hand-off is needed once end-to-end π0.5 follows the instruction directly."],
      ["Skills by BC-RNN, DAgger and bounded residual PPO", "Built → Replaced", "87.2% with privileged poses, but RGB distillation plateaued at about 60%. Pivoted to end-to-end π0.5 + takeover demos (84.7%)."],
      ["Dynamic two-arm allocation and collision awareness", "Delivered (redesigned)", "Space-time coordinator in the teacher: 35% faster, zero contacts. The student has contact in 2.5% of two-arm episodes."],
      ["RGB-only sim-to-real, no depth camera", "In progress", "Simulation calibrated from real demos (2.7 px); grasp timing 19/19 on real frames, offline. Calibrated-sim model in evaluation."],
      ["Robot targets, 20 trials each: single ≥ 90%, two-arm ≥ 85%, overall ≥ 80%", "Live evaluation", "Sim: single 88.1%, two-arm 83.5%, overall 84.7%. Real closed-loop: [n / N]; shown in the live demo."],
      ["Speech input; 30 Hz on Jetson AGX Thor; under 2 s to first motion", "In progress", "Thor inference: [XX] ms mean / [YY] ms p95. Instruction input: [text / speech]."]];
    const fill = { "Delivered (simulation)": GREEN, "Delivered (redesigned)": GREEN, "Built → Pivoted": BLUE, "Built → Replaced": BLUE, "In progress": ORANGE, "Live evaluation": ORANGE };
    const data = rows.map((r, i) => r.map((c, j) => ({ text: c, options: {
      bold: i === 0 || j === 1, color: i === 0 ? H.lt1 : H.dk1, fill: { color: i === 0 ? H.dk1 : (j === 1 ? fill[c] : (i % 2 === 0 ? H.lt2 : H.lt1)) }, fontSize: i === 0 ? 13 : 12, align: "left", valign: "middle" } })));
    s.addTable(data, { x: MX, y: 1.6, w: CW, colW: [3.5, 2.2, CW - 5.7], rowH: [0.4, 0.52, 0.66, 0.66, 0.66, 0.66, 0.66, 0.52], border: { type: "solid", pt: 0.5, color: "D5DCE4" }, margin: [0.04, 0.1, 0.04, 0.1], autoPage: false, objectName: nm("Table") });
    const lg = [["Delivered", GREEN], ["Pivoted on data", BLUE], ["In progress / live", ORANGE]];
    lg.forEach((l, i) => { const x = MX + i * 2.3; s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 6.57, w: 0.3, h: 0.2, rectRadius: 0.03, fill: { color: l[1] }, line: { color: "D5DCE4", width: 0.5 }, objectName: nm("Legend") });
      txt(s, l[0], x + 0.4, 6.52, 1.8, 0.3, { fontSize: 11, color: C.accent6, valign: "middle" }); });
    return s;
  }

  // ------------------------------------------------------------------ S4
  function overview() {
    const s = slide("System overview & headline results", "Three layers. Data: a privileged teacher planner produces demonstrations in simulation, then the student runs and the teacher takes over. Learning: real demonstrations calibrate the simulation and everything is mixed to fine-tune pi0.5. Deploy: observation, numeric adapter, policy, optional safety layer. At the bottom are the five numbers this talk will justify.");
    const bw = 2.5, bh = 0.92, x0 = 1.95, px = 2.76, ys = [1.6, 2.98, 4.36];
    const Xp = (i) => x0 + i * px;
    ["DATA", "LEARNING", "DEPLOY"].forEach((t, i) => txt(s, t, MX, ys[i], 1.2, bh, { fontSize: 12, bold: true, color: C.accent1, valign: "middle" }));
    const A = [["Random scenes", ["Arbitrary baskets, cups, bowls", "Image, timing, physics randomization"]], ["Teacher planner", ["Grasp search, null-space uprighting", "Closed-loop nesting, coordination"]],
               ["Teacher demos", ["Images, state, instruction, action", "Noise injected on execution"]], ["Takeover demos", ["Student runs until a trigger", "Teacher finishes from that state"]]];
    const B = [["Real demos", ["IK-planner driven", "Images and joint angles"]], ["Sim calibration", ["Camera, layout, geometry", "Colour, posture, wording"]],
               ["Mixed dataset", ["Sim demos, takeover demos", "Real demos"]], ["π0.5 student", ["3 images, state, language", "30-step action chunks"]]];
    const D = [["Observation", ["Top and wrist images", "Joint and slide readings"]], ["Numeric adapter", ["Joint zeros", "Gripper range"]],
               ["π0.5 inference", ["Re-infer every 10 steps", "30 Hz control"]], ["Safety layer (optional)", ["Control-barrier-function QP", "on joint readings"]]];
    A.forEach((b, i) => box(s, Xp(i), ys[0], bw, bh, b[0], b[1], H.lt2));
    B.forEach((b, i) => box(s, Xp(i), ys[1], bw, bh, b[0], b[1], i < 2 ? ORANGE : GREEN));
    D.forEach((b, i) => box(s, Xp(i), ys[2], bw, bh, b[0], b[1], i === 2 ? GREEN : H.lt1));
    for (let i = 0; i < 3; i++) { line(s, Xp(i) + bw, ys[0] + bh / 2, Xp(i + 1), ys[0] + bh / 2); line(s, Xp(i) + bw, ys[2] + bh / 2, Xp(i + 1), ys[2] + bh / 2); }
    line(s, Xp(0) + bw, ys[1] + bh / 2, Xp(1), ys[1] + bh / 2); line(s, Xp(2) + bw, ys[1] + bh / 2, Xp(3), ys[1] + bh / 2);
    const m01 = (ys[0] + bh + ys[1]) / 2, m12 = (ys[1] + bh + ys[2]) / 2;
    line(s, Xp(2) + bw / 2, ys[0] + bh, Xp(2) + bw / 2, ys[1]);
    path2(s, [[Xp(3) + 0.6, ys[0] + bh], [Xp(3) + 0.6, m01], [Xp(2) + bw - 0.5, m01], [Xp(2) + bw - 0.5, ys[1]]]);
    line(s, Xp(3) + bw - 0.6, ys[1], Xp(3) + bw - 0.6, ys[0] + bh);
    txt(s, "student runs in sim", Xp(3) + bw - 0.5, m01 - 0.13, 1.4, 0.26, { fontSize: 10, color: C.accent6 });
    path2(s, [[Xp(1) + bw / 2, ys[1]], [Xp(1) + bw / 2, m01], [Xp(0) + bw / 2, m01], [Xp(0) + bw / 2, ys[0] + bh]], { dash: true });
    path2(s, [[Xp(0) + bw / 2, ys[1] + bh], [Xp(0) + bw / 2, m12 - 0.1], [Xp(2) + 0.5, m12 - 0.1], [Xp(2) + 0.5, ys[1] + bh]]);
    path2(s, [[Xp(3) + bw / 2, ys[1] + bh], [Xp(3) + bw / 2, m12 + 0.1], [Xp(2) + bw / 2, m12 + 0.1], [Xp(2) + bw / 2, ys[2]]]);
    txt(s, "Dashed: calibration updates the simulation", Xp(0), ys[2] + bh + 0.06, 5, 0.24, { fontSize: 10, color: C.accent6 });
    const sy = 5.72, sh = 1.13;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: sy, w: CW, h: sh, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1, width: 0.5 }, objectName: nm("KPI strip") });
    const k = [["0.847", "success on 320 episodes (baseline 0.722)"], ["37.1 s", "mean completion time (−9.1 s)"], ["2.5%", "contact episodes, no safety layer"], ["−35%", "teacher time, zero contacts"], ["19/19", "real grasp timing (+6 real demos)"]];
    const kw = CW / 5;
    k.forEach((c, i) => { const x = MX + i * kw;
      txt(s, c[0], x + 0.2, sy + 0.1, kw - 0.3, 0.48, { fontSize: 24, bold: true, color: C.background1, valign: "middle", fontFace: THEME.headFontFace });
      txt(s, c[1], x + 0.2, sy + 0.6, kw - 0.3, 0.46, { fontSize: 11, color: C.accent4 }); });
    return s;
  }

  // ------------------------------------------------------------------ S5
  function teacher() {
    const s = slide("Privileged teacher for 5-DoF hardware & nesting", "The teacher exists to produce demonstrations that a five-joint arm can execute and that a student can imitate. It searches 72 rim-pinch grasps instead of prescribing one, turns the hanging vessel upright with spare joint freedom, and closes the loop on nesting: cup-in-cup success goes from 0.58 to 0.94, and the release error from 6.7 to 1.9 millimetres. Equations are in appendix A1 to A4.");
    const W4 = (CW - 3 * 0.3) / 4, y0 = 1.65, bh = 0.62;
    ["Approach and grasp", "Carry", "Nest and release", "Check"].forEach((t, i) => { const x = MX + i * (W4 + 0.3);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: y0, w: W4, h: bh, rectRadius: 0.06, fill: { color: C.text1 }, line: { color: C.text1, width: 0.5 }, objectName: nm("Stage") });
      s.addText(t, { x, y: y0, w: W4, h: bh, isTextBox: true, margin: 0, align: "center", valign: "middle", fontSize: 15, bold: true, color: C.background1, objectName: nm("Stage text") });
      if (i < 3) line(s, x + W4, y0 + bh / 2, x + W4 + 0.3, y0 + bh / 2); });
    const it = [["Grasp search for 5 DoF", "72 candidates", "18 rim azimuths × 4 gripper leans, each solved by bounded inverse kinematics; the cheapest feasible pose wins."],
                ["Null-space uprighting", "30.3% → 54.3%", "A rim pinch is a hinge and the vessel hangs 50–70°. Spare joint freedom turns the gripper against the measured tilt."],
                ["Closed-loop nesting (4.5 mm)", "0.58 → 0.94", "Cup-in-cup (0.90 held-out); median release error 6.7 → 1.9 mm. Integral tip servo at 8 mm hover, plunge in 0.3 s, up to 3 retries. Bowls: aim leads the release swing by (11.5, 4.0) mm: 0.75 → 0.93, 3 mm median offset."],
                ["Soft blades and re-pick", "1 retry", "Fin-Ray blades are simulated as spring-linked segments. A vessel that is not placed after release is picked again."]];
    it.forEach((c, i) => { const x = MX + i * (W4 + 0.3), y = 2.5, h = 3.5; card(s, x, y, W4, h);
      txt(s, c[0], x + 0.2, y + 0.15, W4 - 0.4, 0.35, { fontSize: 14, bold: true, color: C.text2 });
      txt(s, c[1], x + 0.2, y + 0.52, W4 - 0.4, 0.55, { fontSize: 21, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
      txt(s, c[2], x + 0.2, y + 1.15, W4 - 0.4, 2.25, { fontSize: 13 }); });
    card(s, MX, 6.15, CW, 0.7);
    txt(s, "The teacher reads the full simulator state; the student never does. Equations: appendix A1–A4.", MX + 0.25, 6.15, CW - 0.5, 0.7, { valign: "middle" });
    return s;
  }

  // ------------------------------------------------------------------ S6
  function coordination() {
    const s = slide("Dual-arm space-time coordination & impact", "Both arms share the space above the baskets. Each arm picks, among its nominal path, fly-over paths and start delays, the earliest plan that clears the partner's committed plan in space and time; if none exists it holds, and during execution a shield slows it along its own path. Against strict turn-taking this cuts completion time from 35.1 to 22.9 seconds with zero contacts. The student that imitates it goes from 0.703 to 0.835 on two-arm episodes. Formulas are in appendix A5.");
    const bw = (CW - 0.6) / 3, bh = 0.74, y1 = 1.6, y2 = 2.72;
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
    path2(s, [[Xp(0) + bw / 2, y2 + bh], [Xp(0) + bw / 2, y2 + bh + 0.17], [Xp(2) + bw / 2, y2 + bh + 0.17], [Xp(2) + bw / 2, y2 + bh]]);
    const TW = 7.5, ty = 3.9;
    table(s, [["Setting (same scenes)", "Success", "Time (s)", "Contacts"], ["Turn-taking (Isaac Lab, 459)", ".952", "35.1", "0"], ["Coordinator + retiming (459)", ".946", "22.9 (−35%)", "0"],
              ["Turn-taking (MuJoCo, 256)", ".914", "32.1", "0"], ["Coordinator (MuJoCo, 256)", ".910", "28.3", "0"], ["No coordination (Isaac Lab, 64)", ".859", "—", "28% of ep."]],
      MX, ty, TW, [3.45, 1.15, 1.6, 1.3], { rowH: 0.42, fs: 13, boldRow: 2 });
    txt(s, "Priority: placing > carrying > rest; the earlier commitment wins a tie.", MX, ty + 6 * 0.42 + 0.12, TW, 0.3, { fontSize: 12, color: C.accent6 });
    const RX = MX + TW + 0.35, RW = SW - MX - RX;
    const st = [["1.6 → 6.6 s", "both arms moving per episode"], ["8.2 → 3.7", "stops per task with retiming"], ["0.703 → 0.835", "student success on two-arm episodes"]];
    st.forEach((c, i) => { const y = ty + i * 0.99; card(s, RX, y, RW, 0.87);
      txt(s, c[0], RX + 0.2, y, 2.15, 0.87, { fontSize: 19, bold: true, color: i === 2 ? C.accent3 : C.accent1, valign: "middle", fontFace: THEME.headFontFace });
      txt(s, c[1], RX + 2.4, y, RW - 2.55, 0.87, { fontSize: 12, valign: "middle" }); });
    return s;
  }

  // ------------------------------------------------------------------ S8
  function takeover() {
    const s = slide("Takeover imitation learning & simulation engine", "A student trained only on teacher demonstrations has no data for the states it drifts into. Our teacher is a planner with internal plans, so instead of relabelling single steps it takes over from the state the student produced and finishes the task; the trigger is a random time or a detected failure state. Below: the data and compute behind the model, and the two-engine simulation. MuJoCo plans the teacher kinematics on CPU; Isaac Lab with the Newton backend runs contacts and renders the three cameras on GPU.");
    const LW = 5.9, RX = 6.85, RW = 5.88;
    head(s, "Algorithm: one takeover round", MX, 1.62, LW);
    steps(s, [{ t: "Sample a scene and an instruction; draw the takeover time from U(2, 30) s" }, { t: "The student drives both arms (K = 10, safety layer on)" },
      { t: "Stop at the takeover time or when a failure state is detected" }, { t: "The teacher replans from the current state and finishes; a held vessel goes straight to placing" },
      { t: "Keep the teacher segment only if the episode succeeds" }, { t: "Fine-tune the next student from the current weights" }], MX, 2.02, LW, { gap: 0.1 });
    card(s, RX, 1.6, RW, 3.6);
    head(s, "Aggregated dataset", RX + 0.25, 1.7, RW - 0.5);
    let b = eq(s, "dset", RX + 0.25, 2.1, RW - 0.5);
    head(s, "Failure-state trigger (vessel at rest)", RX + 0.25, b.bottom + 0.2, RW - 0.5);
    b = eq(s, "fail", RX + 0.25, b.bottom + 0.62, RW - 0.5);
    head(s, "Teacher demos: noise on execution, clean labels", RX + 0.25, b.bottom + 0.2, RW - 0.5);
    eq(s, "dart", RX + 0.25, b.bottom + 0.62, RW - 0.5);
    const W2 = (CW - 0.3) / 2, by = 5.4, bhh = 1.45;
    card(s, MX, by, W2, bhh); card(s, MX + W2 + 0.3, by, W2, bhh);
    txt(s, [{ text: "Data and compute", options: { bold: true, color: C.text2, breakLine: true } },
            { text: "5,896 sim episodes (3.57 M frames, 3 takeover rounds). 6,000 steps per round, lr 2e-5, batch 128, FSDP on 4 × H100, about 2.5 h per round." }],
      MX + 0.25, by + 0.12, W2 - 0.5, bhh - 0.24, { fontSize: 13, paraSpaceAfter: 4 });
    txt(s, [{ text: "Dual-engine simulation", options: { bold: true, color: C.text2, breakLine: true } },
            { text: "MuJoCo plans teacher IK and capsule checks on CPU. Isaac Lab (Newton backend, 16 recorders × 32 environments, 8 substeps at 30 Hz) runs soft contacts and renders RGB on GPU." }],
      MX + W2 + 0.55, by + 0.12, W2 - 0.5, bhh - 0.24, { fontSize: 13, paraSpaceAfter: 4 });
    return s;
  }

  // ------------------------------------------------------------------ S11
  function tradeoffs() {
    const s = slide("Engineering trade-offs & deployment stack", "Three decisions. One: residual PPO reached 87 percent only with true object poses; from cameras its distillation plateaued near 60 percent, while end-to-end pi0.5 reaches 84.7 percent from three RGB views and language. Two: the wrist cameras are RGB-only and the backbone is RGB-pretrained, so all views stay RGB, which simulation and the real cell share. Three: the teacher holds internal plans, so a full takeover gives consistent recovery trajectories where step-wise relabelling would not. On the right is the deployment loop; the bracketed values are filled in from the on-device benchmark.");
    const LW = 7.0, RX = MX + LW + 0.35, RW = SW - MX - RX;
    const qa = [["Why end-to-end π0.5 over hierarchical VLM + residual PPO?", "Residual PPO hit 87.2% only with privileged poses; camera distillation plateaued near 60%. End-to-end π0.5 reaches 84.7% directly from 3 RGB views and language."],
                ["Why RGB only, without D435 depth?", "Wrist cameras are RGB-only and SigLIP / PaliGemma are RGB-pretrained. Stereo depth on thin vessel rims over a black cloth would also be hard to simulate faithfully, so all three views stay RGB."],
                ["Why trajectory takeover instead of step-wise DAgger?", "The teacher holds internal plan states and partner commitments. Single-step relabelling is temporally incoherent; a full takeover from the student's state yields consistent recovery chunks."]];
    qa.forEach((c, i) => { const y = 1.6 + i * 1.78; card(s, MX, y, LW, 1.63);
      txt(s, c[0], MX + 0.25, y + 0.12, LW - 0.5, 0.35, { fontSize: 14, bold: true, color: C.text2 });
      txt(s, c[1], MX + 0.25, y + 0.5, LW - 0.5, 1.08, { fontSize: 13 }); });
    const st = [["Sensors", ["Top RGB 320×180, two wrist RGB 224×168", "14-d state at 30 Hz"], H.lt1, 0.82],
                ["Adapter", ["Joint-zero offset, piecewise-linear gripper map"], H.lt1, 0.62],
                ["Inference", ["openpi π0.5 server, 10 Euler steps, on [device]", "Latency [XX] ms mean / [YY] ms p95 (budget 333 ms)", "Mode: [synchronous / asynchronous] chunks at 30 Hz"], GREEN, 1.12],
                ["Safety (optional)", ["Stand-alone OSQP CBF filter, 17 ms p99 (dev PC)"], ORANGE, 0.62],
                ["Hardware", ["Two SO-ARM101 (5 DoF, Fin-Ray) on linear slides", "via [LeRobot / Python SDK]"], H.lt1, 0.82]];
    let y = 1.6; const gap = 0.17;
    st.forEach((b, i) => { box(s, RX, y, RW, b[3], b[0], b[1], b[2], { ts: 12, ls: 11 });
      if (i < st.length - 1) line(s, RX + RW / 2, y + b[3], RX + RW / 2, y + b[3] + gap); y += b[3] + gap; });
    txt(s, "[ ] = to be filled in from the on-device benchmark", RX, y + 0.02, RW, 0.28, { fontSize: 11, color: C.accent6 });
    return s;
  }

  // ------------------------------------------------------------------ S12
  function mainresults() {
    const s = slide("Main results & training progression", "320 fixed simulated episodes, no safety layer, sixty-second limit. Each takeover round adds about a thousand demonstrations: the first on the corrected physics, the second with the closed-loop nesting teacher. Overall success goes from 0.722 to 0.759 to 0.847, completion time from 46 to 37 seconds, and contact episodes from 6.4 to 2.5 percent. Against the intermediate model the paired sign test gives 50 wins and 28 losses, p equals 0.017.");
    const LW = 7.5, L = ["Baseline v6", "mixG: +1,056 demos", "BiNest: +1,056 demos"];
    s.addChart(pres.charts.LINE, [{ name: "Overall success (320 episodes)", labels: L, values: [0.722, 0.759, 0.847] }],
      Object.assign({}, CHART, { x: MX, y: 1.55, w: LW, h: 2.55, chartColors: [H.accent1], lineSize: 3, lineDataSymbolSize: 9, title: "Overall success by takeover round (320 episodes)", titleFontSize: 13,
        dataLabelPosition: "t", dataLabelFontSize: 12, valAxisMinVal: 0.6, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.00", dataLabelFormatCode: "0.000", showLegend: false, objectName: "Round progression chart" }));
    table(s, [["Model", "Single (84)", "Two-arm (236)", "Overall (320)", "Time (s)", "Contact"], ["Baseline v6", ".774", ".703", ".722", "46.2", "—"], ["mixG (+1,056, fixed physics)", ".821", ".737", ".759", "38.5", "6.4%"],
              ["BiNest (+1,056, nesting teacher)", ".881", ".835", ".847", "37.1", "2.5%"], ["Teacher (upper bound)", "—", "—", ".963", "26.1", "0%"]],
      MX, 4.25, LW, [2.75, 0.9, 1.05, 1.05, 0.85, 0.9], { rowH: 0.4, fs: 12, boldRow: 3 });
    txt(s, "Paired sign test, BiNest vs mixG: 50 W / 28 L (p = 0.017). The same weights re-evaluated: 0.828 and 0.847.", MX, 6.38, LW, 0.45, { fontSize: 12, color: C.accent6 });
    const RX = MX + LW + 0.35, RW = SW - MX - RX;
    const st = [["+12.5 pts", "overall success vs baseline", C.accent1], ["−9.1 s", "completion time (46.2 → 37.1 s)", C.accent1], ["6.4% → 2.5%", "two-arm episodes with contact, no safety layer", C.accent1], ["p = 0.017", "paired sign test vs mixG", C.accent3]];
    st.forEach((c, i) => { const y = 1.6 + i * 1.33; card(s, RX, y, RW, 1.2);
      txt(s, c[0], RX + 0.2, y + 0.12, RW - 0.4, 0.5, { fontSize: 22, bold: true, color: c[2], valign: "middle", fontFace: THEME.headFontFace });
      txt(s, c[1], RX + 0.2, y + 0.66, RW - 0.4, 0.45, { fontSize: 12 }); });
    return s;
  }

  // ------------------------------------------------------------------ S13
  function breakdown() {
    const s = slide("Per-task breakdown & failure analysis", "By task category the student is close to the teacher except when two cups must nest: 4 of 22 against 20 of 22. Those 18 episodes are 37 percent of all 49 failures. The student's aim error before release is about 14 millimetres against a 4.5 millimetre tolerance. One top-image pixel spans six to nine millimetres, the wrist view is blocked by the held cup, and the chunk runs ten steps open loop.");
    const L = ["Two cups, nested: 4 vs 20 of 22", "Two bowls, nested: 17 vs 19 of 24", "Two tasks, one arm: 16 vs 20 of 21", "Cup + bowl, one basket: 42 vs 47 of 49", "Two arms, different baskets: 139 vs 148 of 150", "Single task: 53 vs 54 of 54"];
    s.addChart(pres.charts.BAR, [{ name: "BiNest", labels: L, values: [4 / 22, 17 / 24, 16 / 21, 42 / 49, 139 / 150, 53 / 54] }, { name: "Teacher", labels: L, values: [20 / 22, 19 / 24, 20 / 21, 47 / 49, 148 / 150, 54 / 54] }],
      Object.assign({}, CHART, { x: MX, y: 1.55, w: 7.7, h: 5.3, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 45, chartColors: [H.accent1, H.accent6], title: "Success rate by task category (BiNest vs teacher)", titleFontSize: 13,
        catAxisLabelFontSize: 11, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0%", dataLabelFormatCode: "0.0%", dataLabelPosition: "inEnd", dataLabelColor: H.lt1, objectName: "Category chart" }));
    const RX = 8.6, RW = SW - MX - RX;
    stat(s, RX, 1.6, RW, 1.3, "4 / 22 vs 20 / 22", "cup-in-cup: student vs teacher", { bs: 24, bh: 0.5, ls: 13, color: C.accent5 });
    stat(s, RX, 3.05, RW, 1.3, "14 mm vs 4.5 mm", "student aim error before release vs tolerance", { bs: 24, bh: 0.5, ls: 13, color: C.accent5 });
    card(s, RX, 4.5, RW, 2.35);
    txt(s, [{ text: "49 failures in 320 episodes", options: { bold: true, color: C.text2, breakLine: true } },
            { text: "Two cups 18, two arms 11, cup + bowl 7, two bowls 7, two tasks on one arm 5, single 1.", options: { breakLine: true } },
            { text: "Cup-in-cup alone is 37% of all failures. Contributing factors: 6–9 mm per top-image pixel, wrist view blocked by the held cup, 10-step open-loop chunks." }],
      RX + 0.2, 4.6, RW - 0.4, 2.15, { fontSize: 12, paraSpaceAfter: 5 });
    return s;
  }

  // ------------------------------------------------------------------ S14
  function ablations() {
    const s = slide("Ablations & comparison with VLA refinement", "Left: design choices. Right: four published refinement methods and two targeted data rounds applied on top of BiNest with public code; none exceeded it. The notes below say what we observed for each negative result and which causes are measured versus only likely. The clearest one: exploration noise alone cut training-rollout success to between 6 and 16 percent, so reinforcement learning on top of the policy breaks millimetre-level manipulation.");
    const LW = 5.75, RX = MX + LW + 0.3, RW = SW - MX - RX;
    head(s, "Design choices (overall success unless noted)", MX, 1.55, LW);
    table(s, [["Comparison", "Result"], ["Re-inference interval K = 10 vs 5", ".766 vs .648"], ["Teacher margin 2 / 5 / 8 cm (two-arm ep.)", ".74 / .47 / .49"], ["Takeover round after the physics fix", "+3.7 points"],
              ["Safety layer off / on, mixG", "contacts 15 / 4; .759 / .803"], ["Safety layer off / on, BiNest", "contacts 6 / 6; .828 / .809"], ["Input resolution 224 vs 448", ".828 vs .738"]],
      MX, 1.93, LW, [3.3, 2.45], { rowH: 0.39, fs: 12 });
    head(s, "Refinement methods applied on top of BiNest", RX, 1.55, RW);
    table(s, [["Method", "Result", "BiNest ref.", "Difference"], ["DSRL: noise-space RL", ".57–.69", ".85", "−.16 to −.28"], ["πRL: online fine-tuning", ".779", ".873", "−.094"],
              ["RECAP: advantage conditioning", ".781", ".816", "−.035"], ["Spatial Forcing: alignment loss", ".766", ".847", "−.081"],
              ["Extra takeovers, stacking events", ".756", ".828", "−.072"], ["Extra takeovers, failure states", ".763", ".828", "−.065"]],
      RX, 1.93, RW, [2.68, 0.85, 1.25, 1.3], { rowH: 0.39, fs: 12 });
    card(s, MX, 4.85, CW, 2.0);
    txt(s, [{ text: "What we observed behind each negative result", options: { bold: true, color: C.text2, breakLine: true } },
            { text: "K = 5 vs 10 (−11.8 pts): episodes also ran about 10 s slower; frequent re-inference breaks motion continuity (cause not isolated).", options: { bullet: true, breakLine: true } },
            { text: "448 vs 224 px (−9.0 pts): aim error unchanged (14.2 vs 14.5 mm) and the loss was general; only 26% of training frames were sharp at 448 px.", options: { bullet: true, breakLine: true } },
            { text: "Extra targeted takeovers (−6.5 to −7.2 pts): losses fell outside the targeted cases; three different fine-tunes all lost 6–10 pts, pointing to a saturated fine-tune chain (not proven).", options: { bullet: true, breakLine: true } },
            { text: "DSRL / πRL (−9.4 to −28 pts): exploration noise alone cut training-rollout success to 6–16%.", options: { bullet: true, breakLine: true } },
            { text: "Safety layer on BiNest (.828 vs .809): not significant (29 W / 35 L, p = 0.53); BiNest already yields, so the layer stays an optional guard.", options: { bullet: true } }],
      MX + 0.25, 4.93, CW - 0.5, 1.86, { fontSize: 12, paraSpaceAfter: 2 });
    return s;
  }

  // ------------------------------------------------------------------ S15
  function realobs() {
    const s = slide("Real observations & checkpoint lineage", "Offline test on real camera frames: does the model start closing the gripper when the planner did, and keep it closed while carrying. The simulation-only model did so once in nineteen cases. With six real demonstrations co-trained it is nineteen of nineteen, five of five on held-out episodes, but simulated success drops to 0.772. So the third checkpoint is trained on demonstrations regenerated in the calibrated simulation. The right-hand column of the table is for closed-loop trials on the robot.");
    const LW = 6.75, RX = MX + LW + 0.35, RW = SW - MX - RX;
    txt(s, "Offline replay: real frames and states go through the adapter into the model; we check whether it starts closing the gripper when the planner did and keeps it closed while carrying.", MX, 1.6, LW, 0.85, { fontSize: 13 });
    table(s, [["Model", "Starts closing", "Stays closed", "Sim success", "Robot closed loop"], ["[1] BiNest, sim data only", "1 / 19", ".89", ".847", "[n / N]"], ["[2] + 6 real demos co-trained", "19 / 19", "1.00", ".772", "[n / N]"], ["[3] Calibrated-sim model", "in evaluation", "—", "in evaluation", "[n / N]"]],
      MX, 2.55, LW, [2.4, 1.15, 1.0, 1.05, 1.15], { rowH: 0.44, fs: 12 });
    card(s, MX, 4.5, LW, 2.35);
    txt(s, [{ text: "Checkpoint lineage for sim-to-real", options: { bold: true, color: C.text2, breakLine: true } },
            { text: "[1] Sim-only BiNest: 0.847 in simulation, 1/19 grasp timing on real frames.", options: { breakLine: true } },
            { text: "[2] + 6 real demos co-trained: 19/19 on real frames (5/5 on held-out episodes); simulation drops to 0.772.", options: { breakLine: true } },
            { text: "[3] Calibrated-sim model: 1,600 teacher and takeover demos regenerated in the calibrated simulation, plus the real demos. Keeps layout diversity while matching the real cell." }],
      MX + 0.25, 4.6, LW - 0.5, 2.15, { fontSize: 13, paraSpaceAfter: 5 });
    const iw = (RW - 0.15) / 2, ih = iw / (640 / 360);
    txt(s, "Real cell and the calibrated arbitrary-layout simulation", RX, 1.57, RW, 0.28, { fontSize: 12, bold: true, color: C.accent6 });
    ["scat0.jpg", "scat1.jpg", "scat2.jpg", "scat3.jpg"].forEach((f, i) => img(s, f, RX + (i % 2) * (iw + 0.15), 1.9 + Math.floor(i / 2) * (ih + 0.15), iw, ih, i === 0 ? "Real top view" : "Simulated top view with randomized layout and lighting"));
    txt(s, "Top-left: real. Others: simulated scenes with random layout, lighting and backgrounds.", RX, 1.9 + 2 * ih + 0.25, RW, 0.5, { fontSize: 11, color: C.accent6 });
    return s;
  }

  // ------------------------------------------------------------------ S16
  function challenges() {
    const s = slide("Key technical challenges & empirical takeaways", "Four lessons. One: audit the simulator before adding data. A clamped contact time constant made cups interpenetrate; earlier rounds had plateaued, and the same round on fixed physics gained 3.7 points. Two: a teacher must be imitable from the student's view. With a five-centimetre margin, who yields depended on a state the cameras cannot see, and two-arm success fell from 0.74 to 0.47. Three: calibrate the centre of the simulation, then randomize. Real demonstrations fixed the decisions on real frames but cost simulated success. Four: at millimetre scale, corrections beat exploration.");
    const W2 = (CW - 0.3) / 2, HH = 2.5;
    const it = [["+3.7 pts", "Audit the simulator before adding data", "The solver clamped the contact time constant, so cups interpenetrated and were ejected. Earlier takeover rounds had plateaued; with 8 physics substeps the same round gained 3.7 points.", C.accent1],
                [".74 → .47", "A teacher must be imitable from the student's view", "With a 5 cm margin the teacher's yield decisions depended on which arm committed first. The cameras cannot see that, and the student learned to wait with both arms.", C.accent5],
                ["1/19 → 19/19 (sim −7.5 pts)", "Calibrate the centre, then randomize", "Six real demos fixed grasp timing on real frames, but mixing them in lowered simulated success from 0.847 to 0.772. We measured camera, layout, sizes and colours and regenerated the demos instead.", C.accent3],
                [".85 → .57–.69", "Corrections beat exploration at millimetre scale", "Noise-space RL and online RL fine-tuning both degraded the policy: success fell as soon as exploration noise was added. Teacher takeovers were the reliable lever.", C.accent5]];
    it.forEach((c, i) => { const x = MX + (i % 2) * (W2 + 0.3), y = 1.65 + Math.floor(i / 2) * (HH + 0.2); card(s, x, y, W2, HH);
      txt(s, c[0], x + 0.25, y + 0.15, W2 - 0.5, 0.6, { fontSize: 22, bold: true, color: c[3], fontFace: THEME.headFontFace, valign: "middle" });
      txt(s, c[1], x + 0.25, y + 0.8, W2 - 0.5, 0.35, { fontSize: 15, bold: true, color: C.text2 });
      txt(s, c[2], x + 0.25, y + 1.2, W2 - 0.5, 1.25, { fontSize: 13 }); });
    return s;
  }

  // ------------------------------------------------------------------ S18
  function conclusion() {
    const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: X.sec() });
    s.addText("Conclusion & live demo protocol", { placeholder: "title" });
    const W3 = 3.84, G = 0.3;
    const it = [["A teacher built for the hardware", "Rim-pinch grasp search for 5-DoF arms, null-space uprighting, closed-loop nesting (0.58 → 0.94) and a space-time coordinator (35% faster, zero contacts)."],
                ["A student trained on its own states", "π0.5 with takeover demos reaches 0.847 on 320 episodes (baseline 0.722), 9 s faster, with contact in 2.5% of two-arm episodes."],
                ["A simulation measured from reality", "A few planner-driven real demos identify camera, layout, sizes and colours; the simulation overlays the real frames at 2.7 px."]];
    it.forEach((c, i) => { const x = MX + i * (W3 + G);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: W3, h: 2.75, rectRadius: 0.08, fill: { color: "1B2B4D" }, line: { color: "1B2B4D", width: 0.5 }, objectName: nm("Card") });
      txt(s, c[0], x + 0.3, 1.75, W3 - 0.6, 0.7, { fontSize: 18, bold: true, color: C.accent4 });
      txt(s, c[1], x + 0.3, 2.5, W3 - 0.6, 1.75, { fontSize: 14, color: C.background1 }); });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 4.6, w: CW, h: 2.25, rectRadius: 0.08, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: nm("Card") });
    txt(s, "Next: live robot demo", MX + 0.3, 4.7, CW - 0.6, 0.5, { fontSize: 22, bold: true, color: C.background1, valign: "middle", fontFace: THEME.headFontFace });
    txt(s, [{ text: "Deployed checkpoint: [checkpoint name]", options: { bullet: true, breakLine: true } },
            { text: "Runtime: end-to-end from 3 RGB views and a natural-language instruction, 30 Hz closed loop on [device], safety layer [on / off]", options: { bullet: true, breakLine: true } },
            { text: "Test suite, arbitrary layout: (1) single-arm pick and place, (2) both arms sorting at once, (3) same-basket nesting", options: { bullet: true } }],
      MX + 0.3, 5.25, CW - 0.6, 1.5, { fontSize: 15, color: C.background1, paraSpaceAfter: 5 });
    s.addNotes("[Target 0:25] Three things carry the result: a teacher designed around the hardware's limits, a student trained on the states it actually reaches, and a simulation whose parameters were measured from the real cell. Next is the live demo with the checkpoint and runtime shown here, on three kinds of instruction with arbitrary placement.");
    return s;
  }

  // ------------------------------------------------------------------ A5
  function coordmath() {
    const s = slide("A5  Coordination: feasibility, warp, shield, retiming", "Appendix: formulas of the space-time coordinator. Capsule clearance, the space-time feasibility test of a candidate and the earliest-finish choice; then the plan-clock warp, the execution shield and the forward-backward retiming pass.");
    const G = 0.3, Y = 1.6, HH = 3.45, WS = [3.13, 4.07, 4.33];
    const cols = [["Path time warp", ["warp2"], "A delay δ is absorbed by slowing along the unchanged path (window W = 3δ)."],
                  ["Execution shield", ["shield2", "rate2"], "Every 3 control steps the lower-priority arm slows its plan clock when the look-ahead clearance falls below D (γ = 5 /s)."],
                  ["Path retiming", ["vmax", "fwdbwd2"], "Chained free-motion segments become one path; a forward-backward pass keeps each segment's own limits."]];
    let cx = MX;
    cols.forEach((c, i) => { const x = cx, W3 = WS[i]; cx += W3 + G; card(s, x, Y, W3, HH);
      head(s, c[0], x + 0.2, Y + 0.12, W3 - 0.4);
      txt(s, c[2], x + 0.2, Y + 0.5, W3 - 0.4, 0.9, { fontSize: 12 });
      let yy = Y + 1.45; c[1].forEach((k) => { const b = eq(s, k, x + 0.2, yy, W3 - 0.4, { scale: 1.3 }); yy = b.bottom + 0.25; }); });
    const by = Y + HH + 0.2, bh = 6.85 - by; card(s, MX, by, CW, bh);
    const e3 = [["Clearance between capsule sets", "clear", 4.0], ["Feasibility of candidate (k, δ)", "feas", 4.3], ["Earliest finish wins", "choose", 2.9]];
    let ex = MX + 0.25;
    e3.forEach((c) => { txt(s, c[0], ex, by + 0.1, c[2], 0.28, { fontSize: 12, bold: true, color: C.text2 }); eq(s, c[1], ex, by + 0.5, c[2] - 0.2, { scale: 1.25, maxH: 0.75 }); ex += c[2]; });
    txt(s, "D = 2 cm, time padding 0.25 s, sampled every 0.1 s. Waiting pose: shoulder tucked 0.6 rad. Deadlock: master blocked 1.5 s, the slave retreats.", MX + 0.25, by + bh - 0.38, CW - 0.5, 0.3, { fontSize: 11, color: C.accent6 });
    return s;
  }
  return { proposal, overview, teacher, coordination, takeover, tradeoffs, mainresults, breakdown, ablations, realobs, challenges, conclusion, coordmath };
};
