// extra.js: slides added for the rubric-aligned version (proposal vs outcome, teacher concept, choices + stack, challenges).
module.exports = (X) => {
  const { pres, C, H, THEME, MX, CW, SW, slide, card, txt, head, box, line, stat, table, nm } = X;

  function proposal() {
    const s = slide("From the proposal to the final system", "This table maps what we proposed in the preliminary round to what we deliver today. The task itself is delivered in simulation with one end-to-end policy. The hierarchical line from the proposal, a fine-tuned vision-language planner on top of residual-RL skills, was built and validated, but it is not in the final pipeline: the 87 percent skill policy reads true object poses, and its camera-based version plateaued near 60 percent. The robot-side targets of twenty trials each have not been measured yet.");
    const rows = [["Proposed", "Status", "What we deliver, and why"],
      ["Language-driven two-arm tidying with nesting, arbitrary placement", "Delivered in simulation", "One π0.5 policy: 0.847 success on 320 episodes. Closed-loop trials on the robot are still to be run."],
      ["VLM task planner and verifier (Qwen3-VL)", "Built, not in the final pipeline", "98.8% exact plans, 99.0% failure detection. π0.5 reads the instruction directly, so the planner hand-off was removed."],
      ["Skills by BC-RNN, DAgger and bounded residual PPO", "Built, then replaced", "87.2% with true object poses as input; its camera-based distillation plateaued near 60%. Replaced by π0.5 with a planner teacher."],
      ["Dynamic two-arm allocation and collision awareness", "Delivered, redesigned", "Space-time coordinator in the teacher (35% faster, zero contacts); the student has contact in 2.5% of two-arm episodes."],
      ["RGB-only sim-to-real, no depth camera", "Partly delivered", "Simulation calibrated from real demos (2.7 px); grasp timing 19/19 on real frames, offline."],
      ["Robot targets, 20 trials each: single ≥ 90%, two-arm ≥ 85%, overall ≥ 80%", "Not yet measured", "Simulation today: single-arm 0.881, two-arm 0.835, overall 0.847."],
      ["Speech input; 30 Hz on Jetson AGX Thor; under 2 s to first motion", "Not yet measured", "30 Hz control loop in simulation. On-device latency and the speech front end have no recorded measurements."]];
    const colW = [3.5, 2.2, CW - 5.7];
    const fill = { "Delivered in simulation": "DDF2EA", "Delivered, redesigned": "DDF2EA", "Partly delivered": "FBEFD5", "Built, not in the final pipeline": "DCE8F5", "Built, then replaced": "DCE8F5", "Not yet measured": "F6DEDB" };
    const data = rows.map((r, i) => r.map((c, j) => ({ text: c, options: {
      bold: i === 0 || j === 1, color: i === 0 ? H.lt1 : H.dk1, fill: { color: i === 0 ? H.dk1 : (j === 1 ? fill[c] : (i % 2 === 0 ? H.lt2 : H.lt1)) }, fontSize: i === 0 ? 13 : 12, align: "left", valign: "middle" } })));
    s.addTable(data, { x: MX, y: 1.6, w: CW, colW, rowH: [0.4, 0.66, 0.66, 0.66, 0.66, 0.52, 0.52, 0.66], border: { type: "solid", pt: 0.5, color: "D5DCE4" }, margin: [0.04, 0.1, 0.04, 0.1], autoPage: false, objectName: nm("Table") });
    return s;
  }

  function teacher() {
    const s = slide("A privileged teacher built for the hardware", "The training data come from a teacher that sees the full simulator state. It is shaped by three hardware facts. The arm has five joints, so we search over seventy-two rim-pinch grasps instead of prescribing one. A rim pinch is a hinge, so spare joint freedom is used to turn the vessel upright while carrying. And nesting needs 4.5 millimetres, so the placement is closed-loop and aims ahead of the swing that happens when the jaws open. The equations are in the appendix.");
    const W4 = (CW - 3 * 0.3) / 4, y0 = 1.65, bh = 0.7;
    const st = ["Approach and grasp", "Carry", "Nest and release", "Check"];
    st.forEach((t, i) => { const x = MX + i * (W4 + 0.3);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: y0, w: W4, h: bh, rectRadius: 0.06, fill: { color: C.text1 }, line: { color: C.text1, width: 0.5 }, objectName: nm("Stage") });
      s.addText(t, { x, y: y0, w: W4, h: bh, isTextBox: true, margin: 0, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, objectName: nm("Stage text") });
      if (i < 3) line(s, x + W4, y0 + bh / 2, x + W4 + 0.3, y0 + bh / 2); });
    const it = [["Grasp search for 5 DoF", "72 candidates", "18 rim azimuths × 4 gripper leans, each solved by bounded inverse kinematics; the cheapest feasible pose wins."],
                ["Null-space uprighting", "30.3% → 54.3%", "A rim pinch is a hinge and the vessel hangs 50–70°. Spare joint freedom turns the gripper against the measured tilt."],
                ["Closed-loop nesting", "0.58 → 0.94", "Hover, servo on measured vessel poses, plunge within tolerance. For bowls the aim leads the release swing: 0.75 → 0.93."],
                ["Soft blades and re-pick", "1 retry", "Fin-Ray blades are simulated as spring-linked segments. A vessel that is not placed after release is picked again."]];
    it.forEach((c, i) => { const x = MX + i * (W4 + 0.3), y = 2.65, h = 3.3; card(s, x, y, W4, h);
      txt(s, c[0], x + 0.2, y + 0.15, W4 - 0.4, 0.35, { fontSize: 15, bold: true, color: C.text2 });
      txt(s, c[1], x + 0.2, y + 0.55, W4 - 0.4, 0.6, { fontSize: 21, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
      txt(s, c[2], x + 0.2, y + 1.25, W4 - 0.4, 1.95, { fontSize: 14 }); });
    card(s, MX, 6.15, CW, 0.7);
    txt(s, "The teacher reads the full simulator state; the student never does. Equations for every component are in the appendix.", MX + 0.25, 6.15, CW - 0.5, 0.7, { valign: "middle" });
    return s;
  }

  function choices() {
    const s = slide("Design choices and deployment stack", "Three choices explain the final architecture. First, the 87 percent residual-RL policy reads true object poses; from cameras its distilled version plateaued near 60 percent, while pi0.5 reaches 0.847 from RGB and language alone. Second, cups and bowls are rotationally symmetric on a known table plane, so colour images are sufficient and no depth camera is needed. Third, the teacher is a planner with internal plans, so we let it take over rather than relabel single steps. On the right is the deployment loop. On-device inference timing has not been measured yet; the budget is one inference per ten control steps.");
    const LW = 7.2, RX = MX + LW + 0.35, RW = SW - MX - RX;
    const qa = [["Why end-to-end π0.5, not residual PPO plus the VLM planner?", "The 87.2% policy reads true object poses; its camera-based distillation plateaued near 60%. π0.5 reaches 0.847 from RGB and language alone, on the final hardware."],
                ["Why RGB only, without depth?", "Cups and bowls are rotationally symmetric and sit on a known table plane, so planar position and tilt are enough; simulated and real colour images can be matched directly."],
                ["Why takeover instead of step-wise DAgger?", "The teacher is a planner with internal plans and a partner-aware coordinator. Relabelling single steps gives incoherent labels; a takeover gives a coherent correction from the student's own state."]];
    qa.forEach((c, i) => { const y = 1.65 + i * 1.75; card(s, MX, y, LW, 1.6);
      txt(s, c[0], MX + 0.25, y + 0.12, LW - 0.5, 0.35, { fontSize: 14, bold: true, color: C.text2 });
      txt(s, c[1], MX + 0.25, y + 0.5, LW - 0.5, 1.05, { fontSize: 13 }); });
    const bh = 0.58, gap = 0.2, st = [["Top and wrist RGB, joint and slide readings", H.lt1], ["Adapter: joint zeros, gripper range", H.lt1], ["π0.5 policy server (openpi), 10 Euler steps", "DDF2EA"],
      ["30-step chunk: execute 10 steps at 30 Hz", "DDF2EA"], ["Optional safety filter: 17 ms p99 (dev PC)", "FBEFD5"], ["Two SO-ARM101 arms on slides", H.lt1]];
    st.forEach((b, i) => { const y = 1.65 + i * (bh + gap); box(s, RX, y, RW, bh, b[0], [], b[1], { ts: 12 });
      if (i < st.length - 1) line(s, RX + RW / 2, y + bh, RX + RW / 2, y + bh + gap); });
    card(s, RX, 1.65 + 6 * (bh + gap), RW, 6.85 - (1.65 + 6 * (bh + gap)));
    txt(s, "Budget: one inference per 10 steps (333 ms). Inference time on the Jetson AGX Thor: not yet measured.", RX + 0.15, 1.65 + 6 * (bh + gap) + 0.03, RW - 0.3, 6.85 - (1.65 + 6 * (bh + gap)) - 0.06, { fontSize: 12, valign: "middle" });
    return s;
  }

  function challenges() {
    const s = slide("Key challenges and what we learned", "Four lessons cost us the most time. One: the simulator's contact time constant was silently clamped, cups interpenetrated, and three takeover rounds had plateaued before we found it. Two: a larger safety margin in the teacher made the student's arms wait for each other, because who yields depended on a state the cameras cannot see. Three: randomization does not fix a simulation whose centre is wrong, and mixing real data in directly lowered simulated success. Four: reinforcement learning on top of the policy failed because exploration noise breaks millimetre-level manipulation.");
    const W2 = (CW - 0.3) / 2, HH = 2.5;
    const it = [["+3.7 pts", "Audit the simulator before adding data", "The solver clamped the contact time constant, so cups interpenetrated and were ejected. Earlier takeover rounds had plateaued; with 8 physics substeps the same round gained 3.7 points."],
                [".74 → .47", "A teacher must be imitable from the student's view", "With a 5 cm margin the teacher's yield decisions depended on which arm committed first. The cameras cannot see that, and the student learned to wait with both arms."],
                ["0.847 → 0.772", "Calibrate the centre, then randomize", "Six real demos fixed grasp timing on real frames (1/19 → 19/19) but mixing them in lowered simulated success. We measured camera, layout, sizes and colours and regenerated the demos instead."],
                [".85 → .57–.69", "Corrections beat exploration at millimetre scale", "Noise-space RL and online RL fine-tuning both degraded the policy: success fell as soon as exploration noise was added. Teacher takeovers were the reliable lever."]];
    it.forEach((c, i) => { const x = MX + (i % 2) * (W2 + 0.3), y = 1.65 + Math.floor(i / 2) * (HH + 0.2); card(s, x, y, W2, HH);
      txt(s, c[0], x + 0.25, y + 0.15, 2.6, 0.6, { fontSize: 24, bold: true, color: i === 0 ? C.accent1 : C.accent5, fontFace: THEME.headFontFace, valign: "middle" });
      txt(s, c[1], x + 0.25, y + 0.8, W2 - 0.5, 0.35, { fontSize: 15, bold: true, color: C.text2 });
      txt(s, c[2], x + 0.25, y + 1.2, W2 - 0.5, 1.25, { fontSize: 13 }); });
    return s;
  }
  return { proposal, teacher, choices, challenges };
};
