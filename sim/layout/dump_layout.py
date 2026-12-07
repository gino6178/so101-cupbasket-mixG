"""Dump the V4 collection scene layout (MuJoCo replica = the planner's world; Isaac uses the same numbers) to JSON.

    cd <repo root> && MJ_FINRAY=prb python layout/dump_layout.py [--seeds 3] [--out layout/scene_layout.json]

Needs mujoco + numpy + scipy and the SO101 / Fin-Ray assets (MJ_SO101, MJ_FINRAY_DIR, see README). Writes:
  fixed:    desk frame convention, table top, slide stages (pan axes, travel), D435 top camera pose (wx_stand "front"),
            the rack position, vessel geometry (cup / bowl), basket inner size
  episodes: per seed, basket mode and rack mode: basket poses (x, y, yaw), vessel start poses, the commanded pairs
Frames: "desk frame" = sim/mj (MuJoCo) frame; Isaac env frame = desk + (0, DY, TABLE_TOP) (oracle_cup_basket_v4.DY).
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim.mj import run as R  # noqa: E402
from sim.mj import scene as S  # noqa: E402

spec = importlib.util.spec_from_file_location("wx_stand", os.path.join(ROOT, "sim", "bimanual", "wx_stand.py"))


def stand_poses():
    try:
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return {k: {"eye": list(v[0]), "look": list(v[1])} for k, v in m.POSES.items()}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def lay(rack, seed, e):
    _, m = S.build(rack=rack)
    ids = S.Ids(m)
    rng = np.random.default_rng([seed, e])
    for _ in range(20):
        try:
            ep = R.Episode(m, ids, rng, rack=rack, video_all=False)
            break
        except RuntimeError:
            continue
    pose = [ep.d.qpos[a:a + 7].round(4).tolist() for a in ep.ids.obj_q]
    return {"seed": seed, "episode": e, "rack": rack,
            "baskets_xy_yaw": [list(np.round(b, 4)) for b in ep.baskets],
            "vessels": [{"type": "cup" if S.OBJ_TYPE[i] == 0 else "bowl", "pos_wxyz": pose[i]} for i in range(len(pose))],
            "pairs_vessel_basket": [list(map(int, p)) for p in ep.pairs],
            "pan_axes": [list(np.round(p, 4)) for p in ep.pan]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "layout", "scene_layout.json"))
    a = ap.parse_args()
    fixed = {
        "units": "m, rad; desk frame (sim/mj)",
        "table_top_z_isaac": 0.032,
        "slide": {"pan_x": list(S.PAN_X), "pan_y": list(S.PAN_Y), "yaw": list(S.YAW), "travel_half": S.SLIDE_MAX,
                  "note": "each arm on a T8 slide carriage moving along y (|q| <= travel_half)"},
        "rack_xy": list(S.RACK_XY),
        "basket_inner": {"L": S.IN_L, "W": S.IN_W},
        "vessel_geometry": {"cup": {k: S.GEO[0][k] for k in ("r_top", "r_bot", "h")},
                            "bowl": {k: S.GEO[1][k] for k in ("r_top", "r_bot", "h")}},
        "d435_stand_poses_isaac_env_frame": stand_poses(),
        "d435_used": "front (WX_TOP_POSE=D435): eye / look in the Isaac env frame, HFOV 69 deg, 640x360 processed, "
                     "policy input 320x180",
    }
    eps = [lay(rk, 1000 + k, 0) for k in range(a.seeds) for rk in (False, True)]
    json.dump({"fixed": fixed, "episodes": eps}, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
