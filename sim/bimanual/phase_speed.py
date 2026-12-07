r"""Phase-dependent playback speed for pi0.5 action chunks - the same code for the sim eval and the real robot.

Only what the real robot has: the 12 joint positions (per arm 5 arm joints + gripper, rad) and the policy's own
30-step chunk of absolute joint targets. Per arm and per query:

  phase      when                                                              default speed
  free       gripper open, no close planned in this chunk, the chunk moves far      1.8
  approach   gripper open and a close is planned in this chunk, or it moves little  1.0
  grasp      the gripper state changed (closed) less than `settle` steps ago        1.0
  carry      gripper closed on an object, no open planned, the chunk moves far      1.4
  place      gripper closed and an open is planned in this chunk, or it moves little 1.0
  release    the gripper opened less than `settle` steps ago                         1.0

"holding" = the gripper is commanded closed (for more than `settle` steps). The jaw position cannot tell a held
cup (gripped at its 2.5 mm rim) from an empty grip, so it is not used.
"Moves far" = the largest arm-joint change over the chunk >= move_far rad (default 0.2 = 11 deg in 1 s; the
demonstrations were recorded at <= 1 rad/s). Open / closed = the policy's current gripper command (chunk step 0).
Both arms share the chunk's clock, so the chunk is played at the SLOWER arm's speed (a precise arm is never rushed
by the other one).

    from phase_speed import PhaseSpeed
    ps = PhaseSpeed(g_mid, g_closed)                  # gripper midpoint / fully closed position (rad)
    speed, phases = ps(state, chunk, steps)          # state (B, 12), chunk (B, 30, 12), steps since last call (B,)
    fast = resample(chunk, speed)                     # (B, 30, 12): the chunk played faster, last target held

Real robot: call it once per policy query with the measured joint positions, play `resample(chunk, speed)` at 30 Hz
for round(K / speed) steps, then query again. Speeds are capped by the servos anyway (STS3215 12 V: 4.7 rad/s).
"""

from __future__ import annotations

import numpy as np

PHASES = ("free", "approach", "grasp", "carry", "place", "release")
DEFAULT_SPEEDS = {"free": 1.8, "approach": 1.0, "grasp": 1.0, "carry": 1.4, "place": 1.0, "release": 1.0}
ARM = (slice(0, 5), slice(6, 11))
GRIP = (5, 11)


def parse_speeds(text: str | None) -> dict:
    """"free=1.8,carry=1.4" -> DEFAULT_SPEEDS updated."""
    sp = dict(DEFAULT_SPEEDS)
    for kv in (text or "").replace(";", ",").split(","):  # ";" too: the eval chain splits its KEY=VAL list on ","
        if "=" in kv:
            k, v = kv.split("=")
            if k.strip() not in sp:
                raise ValueError(f"unknown phase {k!r}; phases: {PHASES}")
            sp[k.strip()] = float(v)
    return sp


class PhaseSpeed:
    def __init__(self, g_mid: float, g_closed: float, speeds: dict | None = None, move_far: float = 0.2,
                 hold_margin: float = 0.08, settle: int = 10, n: int = 1):
        self.g_mid, self.g_closed = g_mid, g_closed
        self.speeds = dict(DEFAULT_SPEEDS if speeds is None else speeds)
        self.move_far, self.hold_margin, self.settle = move_far, hold_margin, settle
        self.closed = np.zeros((n, 2), bool)       # gripper state at the last call
        self.since = np.full((n, 2), 10 ** 6)      # steps since the gripper state last changed

    def reset(self, ids):
        self.closed[ids] = False
        self.since[ids] = 10 ** 6

    def phases(self, state, chunk, steps=None, ids=None):
        """-> (B, 2) array of phase names. ids: which of the n tracked robots / envs the B rows are (default 0..B-1)."""
        state, chunk = np.asarray(state, float), np.asarray(chunk, float)
        B = len(state)
        ids = np.arange(B) if ids is None else np.asarray(ids)
        if self.closed.shape[0] <= ids.max():  # grow lazily
            m = ids.max() + 1
            self.closed = np.concatenate((self.closed, np.zeros((m - len(self.closed), 2), bool)))
            self.since = np.concatenate((self.since, np.full((m - len(self.since), 2), 10 ** 6)))
        if steps is not None:
            self.since[ids] += np.asarray(steps).reshape(-1, 1)
        out = np.empty((B, 2), object)
        self.last_travel = np.zeros((B, 2))
        for a in range(2):
            g = state[:, GRIP[a]]
            cg = chunk[:, :, GRIP[a]]
            # open / closed = what the policy commands now (the jaws of a gripper holding a cup stop ABOVE the
            # open-closed midpoint, so the measured position cannot tell); holding = commanded closed but the jaws
            # stopped short of fully closed
            closed = cg[:, 0] < self.g_mid
            changed = closed != self.closed[ids, a]
            self.since[ids, a] = np.where(changed, 0, self.since[ids, a])
            self.closed[ids, a] = closed
            # holding: commanded closed (and settled, below). The jaws' position cannot tell a held cup from an empty
            # grip - a cup is gripped at its 2.5 mm rim, so the jaws close almost fully either way; an empty grip
            # is reopened by the policy within a chunk or two.
            holding = closed
            will_close = (cg < self.g_mid).any(1) & ~closed
            will_open = (cg >= self.g_mid).any(1) & closed
            arm = chunk[:, :, ARM[a]]
            travel = np.abs(arm - state[:, None, ARM[a]]).max((1, 2))
            self.last_travel[:, a] = travel
            far = travel >= self.move_far
            ph = np.where(far & ~will_close, "free", "approach")              # open (or closed on nothing)
            ph = np.where(holding, np.where(will_open | ~far, "place", "carry"), ph)
            recent = self.since[ids, a] < self.settle
            ph = np.where(recent & closed, "grasp", np.where(recent & ~closed, "release", ph))
            out[:, a] = ph
        return out

    def __call__(self, state, chunk, steps=None, ids=None):
        """-> (speed (B,), phases (B, 2)): the chunk speed = the slower arm's phase speed."""
        ph = self.phases(state, chunk, steps, ids)
        sp = np.vectorize(self.speeds.get)(ph).astype(float)
        return sp.min(1), ph


def resample(chunk, speed):
    """Play each chunk `speed` times faster: (B, H, D) -> (B, H, D), linear in time; the first round(H / speed)
    targets are the fast ones, the rest repeat the last. Also returns the per-row number of fast steps."""
    chunk = np.asarray(chunk, float)
    B, H, _ = chunk.shape
    speed = np.broadcast_to(np.asarray(speed, float), (B,))
    out = np.empty_like(chunk)
    n_play = np.maximum(2, np.round(H / speed)).astype(int)
    for b in range(B):
        n = min(H, n_play[b])
        pos = np.arange(n) * speed[b]
        i0 = np.minimum(np.floor(pos).astype(int), H - 1)
        i1 = np.minimum(i0 + 1, H - 1)
        w = np.clip(pos - i0, 0, 1)[:, None]
        fast = chunk[b, i0] * (1 - w) + chunk[b, i1] * w
        out[b, :n] = fast
        out[b, n:] = fast[-1]
        n_play[b] = n
    return out, n_play
