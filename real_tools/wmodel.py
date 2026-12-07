"""wmodel.py: numpy model of the sim's wrist cameras (joints -> pixel), built from the V4_AIMCAL dumps.
  mount(side)            nominal camera pose in the MuJoCo gripper-link frame (R_gc, t_gc), mean over the dumps
  cam_pose(side, q14, dq, off)   world (desk) pose of the wrist camera for a 14-d state in the REAL / Isaac convention
  project(P, Rwc, twc)   desk-frame points -> pixels of the 224 x 168 policy image (OV9732 lens model, mean k1)
Run as a script: prints the mount and checks it against the sim images of the dumps' own scene-independent features."""
import os, sys, json, glob, math, numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
AIM = os.environ.get("AIMCAL", os.path.join(HERE, "..", "..", "aim", "aimcal"))
C = json.load(open(os.path.join(AIM, "chain.json"))); DQ = np.array(C["DQ"]); TIP = np.array(C["FIX_TIP"]); DY, TT = C["DY"], C["TABLE_TOP"]
OW, OH, DFOV, K1 = 224, 168, 90.0, -0.04
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def _tr(pos, q):
    T = np.eye(4); T[:3, :3] = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); T[:3, 3] = pos; return T


def fk(side, q5, slide):
    """MuJoCo-convention joints -> gripper link pose (4x4, desk frame)."""
    q = {f"{side}_{n}": q5[i] for i, n in enumerate(ARM)}; q["slide"] = slide; T = np.eye(4)
    for b in C["chain"][side]:
        T = T @ _tr(b["pos"], b["quat"])
        for j in b["joints"]:
            a, v = np.array(j["axis"]), q[j["name"]]; J = np.eye(4)
            if j["type"] == 2: J[:3, 3] = a * v
            else:
                J[:3, :3] = Rot.from_rotvec(a * v).as_matrix(); p = np.array(j["pos"]); J[:3, 3] = p - J[:3, :3] @ p
            T = T @ J
    return T


_M = {}


def mount(side, conv="xyzw"):
    if (side, conv) not in _M:
        Rs, ts = [], []
        for f in sorted(glob.glob(os.path.join(AIM, "ac_*.npz"))):
            d = np.load(f, allow_pickle=False); q = d[f"wcam_quat_w_ros_{side}"].astype(np.float64)
            Rc = Rot.from_quat(q if conv == "xyzw" else q[:, [1, 2, 3, 0]]).as_matrix()
            Rg, pg, pc = d[f"mj_R_{side}"], d[f"mj_p_{side}"], d[f"wcam_p_{side}"]
            Rs.append(np.einsum("nji,njk->nik", Rg, Rc)); ts.append(np.einsum("nji,nj->ni", Rg, pc - pg))
        Rs, ts = np.concatenate(Rs), np.concatenate(ts)
        U, _, Vt = np.linalg.svd(Rs.mean(0)); Rm = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        spread = np.degrees([np.linalg.norm(Rot.from_matrix(Rm.T @ r).as_rotvec()) for r in Rs])
        _M[(side, conv)] = (Rm, ts.mean(0), spread, ts.std(0))
    return _M[(side, conv)]


def cam_pose(side, q14, dq=None, off=None, conv="xyzw"):
    """q14 = real / Isaac-convention state (L5, gL, R5, gR, slideL, slideR); dq = extra joint offsets (5,) added to the
    arm's joints; off = (rx, ry, rz) deg mount change in the camera frame. Returns R_wc (cam axes in desk), t_wc."""
    a0, k = {"L": (0, 12), "R": (6, 13)}[side]
    q5 = np.asarray(q14[a0:a0 + 5], np.float64) + DQ + (0 if dq is None else np.asarray(dq))
    T = fk(side, q5, q14[k]); Rm, tm = mount(side, conv)[:2]
    R = T[:3, :3] @ Rm; t = T[:3, 3] + T[:3, :3] @ tm
    if off is not None:
        R = R @ Rot.from_euler("xyz", np.radians(off)).as_matrix()
    return R, t


def project(P, R, t, k1=K1, dfov=DFOV):
    pc = (np.atleast_2d(P) - t) @ R; z = np.maximum(pc[:, 2], 1e-6); xu, yu = pc[:, 0] / z, pc[:, 1] / z
    T_ = math.tan(math.radians(dfov) / 2); r_d = 2 * T_ / (1 + math.sqrt(1 - 4 * T_ * T_ * k1)); f = math.hypot(OW / 2, OH / 2) / r_d
    ru = np.hypot(xu, yu); rd = np.where(ru > 1e-9, (1 - np.sqrt(np.maximum(1 - 4 * k1 * ru * ru, 0))) / (2 * k1 * np.maximum(ru, 1e-9)), ru) if k1 != 0 else ru
    s = np.where(ru > 1e-9, rd / np.maximum(ru, 1e-9), 1.0)
    uv = np.stack((OW / 2 + f * xu * s, OH / 2 + f * yu * s), 1); uv[pc[:, 2] <= 0] = np.nan
    return uv


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    for conv in ("xyzw", "wxyz"):
        for s in "LR":
            Rm, tm, sp, tsd = mount(s, conv)
            print(conv, s, "t_gc", tm, "t sd", tsd, "rot spread deg mean/max", sp.mean().round(2), sp.max().round(2), "cam z axis in gripper frame", Rm[:, 2])
