"""aimcal_patch.py <oracle_cup_basket_v4.py>: appends the AimBot calibration dump (12/5 glue, idempotent, inert unless
V4_AIMCAL=<dir> is set; original kept as .bak_aim).

With V4_AIMCAL the policy driver writes into <dir>:
  chain.json   per arm the kinematic chain of the planner's KinModel (desk frame: desk top z = 0, pan lines on y = 0)
               from the world to the gripper link, FIX_TIP, DY, TABLE_TOP
  ac_NNN.npz   every 7th policy query (first 60): the request exactly as sent (state 14, top / wrist JPEG round trip),
               Isaac gripper link pose, MuJoCo FK of the same joints, true wrist / top camera poses + intrinsics (desk
               frame), the wrist lens grids of those envs
"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
MARK = "# --- nvcomp aimcal"
if MARK in s:
    print("already patched")
    raise SystemExit
open(p + ".bak_aim", "w", encoding="utf-8", newline="\n").write(s)
s += r'''

# --- nvcomp aimcal (12/5): V4_AIMCAL=<dir> -> geometry + policy inputs for the AimBot overlay calibration (aim_overlay.py)
if os.environ.get("V4_AIMCAL"):
    _AC_DIR = os.environ["V4_AIMCAL"]
    os.makedirs(_AC_DIR, exist_ok=True)
    _ac_upd = PolicyDriver.update

    def _ac_t(x):
        return x.torch if hasattr(x, "torch") else x

    def _ac_chain(km):
        m, out, b = km.m, [], km.gripper
        while b != 0:
            js = []
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                js.append({"name": m.joint(j).name, "type": int(m.jnt_type[j]), "axis": m.jnt_axis[j].tolist(),
                           "pos": m.jnt_pos[j].tolist()})
            out.append({"name": m.body(b).name, "pos": m.body_pos[b].tolist(), "quat": m.body_quat[b].tolist(), "joints": js})
            b = int(m.body_parentid[b])
        return out[::-1]

    def _ac_dump(drv, req, need):
        sc = drv.sc
        env = sc.env
        o = _ac_t(env.scene.env_origins).cpu().numpy().astype(np.float64)
        off = np.array([0.0, sc.DY, T.TABLE_TOP])
        out = {"state": np.asarray(req["state"]), "top": req["top"], "wl": req["wrist_left"], "wr": req["wrist_right"],
               "rows": np.array(need)}
        for a, s_ in enumerate(SIDES):
            km = sc.km[a]
            if not hasattr(km, "_ac_d"):
                km._ac_d = mujoco.MjData(km.m)
            bp = _ac_t(sc.robots[a].data.body_pos_w)[:, sc.bid_grip[a]].cpu().numpy().astype(np.float64) - o - off
            bq = _ac_t(sc.robots[a].data.body_quat_w)[:, sc.bid_grip[a]].cpu().numpy().astype(np.float64)
            out[f"grip_p_{s_}"], out[f"grip_q_{s_}"] = bp[need], bq[need]
            mp, mR = [], []
            for r in need:
                x = sc.snap["x"][s_][r]
                km._ac_d.qpos[km.qa] = x[:5]
                km._ac_d.qpos[km.qs] = x[5]
                mujoco.mj_kinematics(km.m, km._ac_d)
                mp.append(km._ac_d.xpos[km.gripper].copy())
                mR.append(km._ac_d.xmat[km.gripper].reshape(3, 3).copy())
            out[f"mj_p_{s_}"], out[f"mj_R_{s_}"] = np.array(mp), np.array(mR)
            cam = env.scene.sensors["wrist_left" if a == 0 else "wrist_right"].data
            out[f"wcam_p_{s_}"] = _ac_t(cam.pos_w).cpu().numpy().astype(np.float64)[need] - o[need] - off
            for nm in ("quat_w_ros", "quat_w_world", "quat_w_opengl"):
                if hasattr(cam, nm):
                    out[f"wcam_{nm}_{s_}"] = _ac_t(getattr(cam, nm)).cpu().numpy()[need]
            out[f"wcam_K_{s_}"] = _ac_t(cam.intrinsic_matrices).cpu().numpy()[need]
        cam = env.scene.sensors["top_cam"].data
        out["top_p"] = _ac_t(cam.pos_w).cpu().numpy().astype(np.float64)[need] - o[need] - off
        for nm in ("quat_w_ros", "quat_w_world", "quat_w_opengl"):
            if hasattr(cam, nm):
                out[f"top_{nm}"] = _ac_t(getattr(cam, nm)).cpu().numpy()[need]
        out["top_K"] = _ac_t(cam.intrinsic_matrices).cpu().numpy()[need]
        raw = _ac_t(env.scene.sensors["top_cam"].data.output["rgb"])
        out["top_raw_shape"] = np.array(raw.shape)
        raw = _ac_t(env.scene.sensors["wrist_left"].data.output["rgb"])
        out["wrist_raw_shape"] = np.array(raw.shape)
        if "lens" in drv.st:
            g = drv.st["lens"]
            out["lens"] = g.reshape(sc.n, 2, *g.shape[1:])[need].cpu().numpy().astype(np.float16)
        np.savez_compressed(os.path.join(_AC_DIR, f"ac_{drv._ac_n:03d}.npz"), **out)
        drv._ac_n += 1
        print(f"V4_AIMCAL dump {drv._ac_n} rows={len(need)}", flush=True)

    def _ac_update(self, rows):
        if not hasattr(self, "_ac_n"):
            self._ac_n, self._ac_calls = 0, 0
            orig, drv = self.cli.call, self

            def call(req):
                rep = orig(req)
                if "state" in req and getattr(drv, "_ac_need", None):
                    drv._ac_calls += 1
                    if drv._ac_calls % 7 == 1 and drv._ac_n < 60:
                        try:
                            _ac_dump(drv, req, drv._ac_need)
                        except Exception as e:  # noqa: BLE001
                            import traceback
                            print("V4_AIMCAL dump failed", repr(e), traceback.format_exc(), flush=True)
                return rep

            self.cli.call = call
            sc = self.sc
            json.dump({"chain": {s_: _ac_chain(sc.km[a]) for a, s_ in enumerate(SIDES)}, "FIX_TIP": FIX_TIP.tolist(),
                       "DY": float(sc.DY), "TABLE_TOP": float(T.TABLE_TOP), "DQ": DQ.tolist(),
                       "state_layout": "L5,gripL,R5,gripR,slideL,slideR (MuJoCo convention)"},
                      open(os.path.join(_AC_DIR, "chain.json"), "w"), indent=1)
            print(f"V4_AIMCAL chain.json written to {_AC_DIR}", flush=True)
        self._ac_need = [r for r in rows if self.chunk[r] is None or self.k[r] >= POL_K]
        return _ac_upd(self, rows)

    PolicyDriver.update = _ac_update
'''
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("AIMCAL_PATCH_OK")
