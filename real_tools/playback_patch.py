"""playback_patch.py <bimanual/oracle_cup_basket_v4.py>: V4_PLAYBACK=<npy (T, 14) real state: L5, gL, R5, gR, slideL,
slideR, Isaac / real convention> -> every env's arms are placed kinematically on that trajectory, step by step (the
teacher's own commands are ignored); V4_REC_ALL=1 -> the recorder keeps episodes that are not judged ok.
For the frame-by-frame sim-vs-real overlay (12/6). Idempotent, inert when unset; original -> .bak_playback."""
import shutil, sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
if "nvcomp-playback" in s:
    print("already patched"); raise SystemExit
nl = "\r\n" if "\r\n" in s else "\n"
E = [('SLIDE0 = _f("V4_SLIDE0", 0.0)\n', 'SLIDE0 = _f("V4_SLIDE0", 0.0)\nPLAYBACK = np.load(os.environ["V4_PLAYBACK"]) if os.environ.get("V4_PLAYBACK") else None  # nvcomp-playback\n'),
     ('        if not ok or len(b["state"]) < 10:\n', '        if (not ok and os.environ.get("V4_REC_ALL") != "1") or len(b["state"]) < 10:\n'),
     ("        # finished episodes are judged on THIS step's state (before the new action)\n",
      '''        if PLAYBACK is not None:  # nvcomp-playback: joints of every running env follow the recorded real episode
            rows_pb = [r for r in range(n) if self.eps[r] is not None]
            if rows_pb:
                Q = np.zeros((len(rows_pb), 14), np.float32)
                for k_, r in enumerate(rows_pb):
                    ep = self.eps[r]
                    kk = getattr(ep, "_pb_k", 0)
                    ep._pb_k = kk + 1
                    Q[k_] = PLAYBACK[min(kk, len(PLAYBACK) - 1)]
                    act[r, :] = 0.0
                    slide_t[r] = Q[k_, 12:14]
                    grip_t[r] = (Q[k_, 5], Q[k_, 11])
                ids_pb = torch.tensor(rows_pb, device=self.dev)
                for a, robot in enumerate(self.robots):
                    jids = list(self.jid[a]) + [self.gid[a], self.sid[a]]
                    pos = torch.tensor(np.concatenate([Q[:, 6 * a:6 * a + 6], Q[:, 12 + a:13 + a]], 1), device=self.dev)
                    robot.write_joint_position_to_sim_index(position=pos, joint_ids=jids, env_ids=ids_pb)
                    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(pos), joint_ids=jids, env_ids=ids_pb)
                    robot.set_joint_position_target_index(target=pos, joint_ids=jids, env_ids=ids_pb)
        # finished episodes are judged on THIS step's state (before the new action)
''')]
for old, new in E:
    old, new = old.replace("\n", nl), new.replace("\n", nl)
    assert s.count(old) == 1, (old[:60], s.count(old)); s = s.replace(old, new)
shutil.copyfile(p, p + ".bak_playback"); open(p, "w", encoding="utf-8", newline="").write(s); print("PLAYBACK_PATCH_OK")
