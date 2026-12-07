"""fixlay_patch.py <repo/sim/mj/run.py> <bimanual/oracle_cup_basket_v4.py> <bimanual/wx_env.py>: glue for an exact copy of
a real scene (12/6, the 1:1 sim-vs-real check). Idempotent, inert unless the env vars are set; originals -> .bak_fixlay.

run.py     MJ_LAYOUT_JSON=<file>  baskets [[x, y, yaw] x 3], objects {i: [x, y, z]}, pairs [[obj, basket]], presorted
                                  (desk frame) replace the sampled layout of every episode
oracle     V4_HOME_PAN=l,r        shoulder pan of the reset pose per arm (Isaac / real convention, rad)
           V4_SLIDE0_FIX=l,r      slide positions at the reset (m)
wx_env.py  WX_PAINT_GAMMA=lo,hi (default 1.0,2.2), WX_PAINT_GJ (per-object gamma jitter, default 0.15),
           WX_PAINT_HUE (deg, default 8), WX_PAINT_VAL=lo,hi (brightness, default 0.85,1.12)   paint9_reset
           WX_DESK_COLORS=r/g/b,r/g/b                                                           table cloth choices
"""
import shutil
import sys

MARK = "nvcomp-fixlay"


def patch(p, edits):
    s = open(p, encoding="utf-8", newline="").read()
    if MARK in s:
        print(p, "already patched")
        return
    shutil.copyfile(p, p + ".bak_fixlay")
    nl = "\r\n" if "\r\n" in s else "\n"
    for old, new in edits:
        old, new = old.replace("\n", nl), new.replace("\n", nl)
        assert s.count(old) == 1, (p, old[:70], s.count(old))
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8", newline="").write(s)
    print(p, "patched")


A = "            d.qpos[ids.grip_q[s]] = P.GRIP_OPEN\n        mujoco.mj_forward(m, d)\n"
patch(sys.argv[1], [(A, '''            d.qpos[ids.grip_q[s]] = P.GRIP_OPEN
        if os.environ.get("MJ_LAYOUT_JSON"):  # nvcomp-fixlay: a given scene instead of the sampled one
            L_ = json.load(open(os.environ["MJ_LAYOUT_JSON"]))
            self.baskets = [tuple(float(v) for v in b) for b in L_["baskets"]]
            for j, (x, y, yaw) in enumerate(self.baskets):
                m.body_pos[ids.basket[j]] = [x, y, 0]
                m.body_quat[ids.basket[j]] = yaw_quat(yaw)
            self.pairs = [(int(o), int(b)) for o, b in L_["pairs"]]
            self.presorted = [(int(o), int(b)) for o, b in L_.get("presorted", [])]
            for i_, p_ in L_["objects"].items():
                a = ids.obj_q[int(i_)]
                d.qpos[a:a + 3] = [float(v) for v in p_[:3]]
                d.qpos[a + 3:a + 7] = yaw_quat(0.0)
                self.start[int(i_)] = (float(p_[0]), float(p_[1]))
        mujoco.mj_forward(m, d)
''')])
B = "        if not hasattr(self, \"slide0\"):\n            self.slide0 = np.zeros((self.n, 2), np.float32)\n"
C = "            pos = torch.cat((home_i, torch.full((m, 1), open_q, device=dev), s0_t[:, a:a + 1]), -1)\n"
patch(sys.argv[2], [
    (B, '''        if os.environ.get("V4_SLIDE0_FIX"):  # nvcomp-fixlay
            s0[:] = [float(v) for v in os.environ["V4_SLIDE0_FIX"].split(",")]
''' + B),
    (C, C + '''            if os.environ.get("V4_HOME_PAN"):  # nvcomp-fixlay
                pos[:, 0] = float(os.environ["V4_HOME_PAN"].split(",")[a])
'''),
])
D = "    src = jitter_palette(pal.clone(), sat=_sat, hue_deg=8.0) * torch.empty(k, 9, 1, device=dev).uniform_(0.85, 1.12)\n" \
    "    gam = torch.empty(k, 1, 1, device=dev).uniform_(1.0, 2.2) + torch.empty(k, 9, 1, device=dev).uniform_(-0.15, 0.15)\n"
E = 'GRIP_BLACK = os.environ.get("WX_GRIP_BLACK", "1" if PAINT else "0") == "1"\n'
patch(sys.argv[3], [
    (D, '''    _pe = lambda n_, d_: [float(_v) for _v in os.environ.get(n_, d_).split(",")]  # nvcomp-fixlay
    _gm, _gj, _hu, _va = _pe("WX_PAINT_GAMMA", "1.0,2.2"), _pe("WX_PAINT_GJ", "0.15")[0], _pe("WX_PAINT_HUE", "8.0")[0], _pe("WX_PAINT_VAL", "0.85,1.12")
    src = jitter_palette(pal.clone(), sat=_sat, hue_deg=_hu) * torch.empty(k, 9, 1, device=dev).uniform_(_va[0], _va[1])
    gam = torch.empty(k, 1, 1, device=dev).uniform_(_gm[0], _gm[1]) + torch.empty(k, 9, 1, device=dev).uniform_(-_gj, _gj)
'''),
    (E, '''if os.environ.get("WX_DESK_COLORS"):  # nvcomp-fixlay
    DESK_COLORS = tuple(tuple(float(_v) for _v in _c.split("/")) for _c in os.environ["WX_DESK_COLORS"].split(","))
''' + E),
])
print("FIXLAY_PATCH_OK")
