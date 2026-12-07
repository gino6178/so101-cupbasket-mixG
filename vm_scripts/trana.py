import numpy as np, sys
# cols: t | raw[14] | filt[14] | xL[6] gL | xR[6] gR ; action: L q0-4 grip(5), R q 6-10 grip 11, slideL 12, slideR 13
for ep in sys.argv[1:]:
    T = np.load(f"/home/USER/v4w/wx/v4rec_trt/trace/ep{ep}.npy"); t = T[:, 0]; raw = T[:, 1:15]; fil = T[:, 15:29]
    xL, gL, xR, gR = T[:, 29:35], T[:, 35], T[:, 36:42], T[:, 42]
    print(f"== ep{ep} steps {len(T)} t {t[0]:.1f}-{t[-1]:.1f}")
    for t0 in range(0, int(t[-1]) + 1, 4):
        m = (t >= t0) & (t < t0 + 4)
        if not m.any(): continue
        row = []
        for s, o, x, g, si in (("L", 0, xL, gL, 12), ("R", 6, xR, gR, 13)):
            cmd = fil[m, o:o + 5]; meas = x[m, :5]
            err = np.abs(cmd - meas).max(1).mean()            # commanded vs measured joint gap [rad]
            aeg = np.abs(raw[m, o:o + 5] - fil[m, o:o + 5]).max(1).mean()  # AEGIS modification
            mv = np.abs(np.diff(meas, axis=0)).sum(0).sum() if m.sum() > 1 else 0  # path length of measured joints
            dc = np.abs(np.diff(cmd, axis=0)).sum(0).sum() if m.sum() > 1 else 0  # path length of commands
            row.append(f"{s}: gap {err:.3f} aeg {aeg:.3f} mv {mv:.2f} cmdmv {dc:.2f} gcmd {fil[m, o+5].mean():+.2f} g {g[m].mean():+.2f}")
        print(f"{t0:3d}s " + " | ".join(row))
