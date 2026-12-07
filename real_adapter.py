"""real_adapter.py: conversion between the REAL cell's values and the convention the pi0.5 models (v6 / mixG / mixH / mixS) use.

The models were trained on sim data in the MuJoCo joint convention with the sim gripper range. The real cell (and the
real recordings, ep_real_*.npz) use the "Isaac" joint convention (q_real = q_model - DQ) and a narrower gripper range.

    state14_model = real_to_model_state(state14_real)       # before every inference
    action14_real = model_to_real_action(action14_model)    # on every row of the returned chunk

14-d layout: [L pan, lift, elbow, wrist_flex, wrist_roll, gripper, R (same 6), L slide, R slide]. Slides are unchanged.
"""
import numpy as np

DQ = np.array([0.0, 0.0, -0.111697, 0.0, 0.012822])  # q_model = q_real + DQ  (pan, lift, elbow, wrist_flex, wrist_roll)
ARM = (slice(0, 5), slice(6, 11))
GRIP = (5, 11)
G_OPEN_REAL, G_OPEN_SIM = 0.28, 0.40      # gripper fully open: real reading / command vs sim
G_HOLD_REAL, G_HOLD_SIM = -0.165, -0.34   # measured reading while closed on a bowl rim: real vs sim


def real_to_model_state(s):
    s = np.array(s, np.float32, copy=True)
    for a in ARM:
        s[..., a] += DQ
    for g in GRIP:
        v = s[..., g]
        s[..., g] = np.where(v > 0, v * (G_OPEN_SIM / G_OPEN_REAL), v * (G_HOLD_SIM / G_HOLD_REAL))
    return s


def real_to_model_action(a):
    """Recorded real commands -> model convention (used to build training data)."""
    a = np.array(a, np.float32, copy=True)
    for sl in ARM:
        a[..., sl] += DQ
    for g in GRIP:
        v = a[..., g]
        a[..., g] = np.where(v > 0, v * (G_OPEN_SIM / G_OPEN_REAL), v)   # close command (-0.35) is the same on both
    return a


def model_to_real_action(a):
    a = np.array(a, np.float32, copy=True)
    for sl in ARM:
        a[..., sl] -= DQ
    for g in GRIP:
        v = a[..., g]
        a[..., g] = np.where(v > 0, v * (G_OPEN_REAL / G_OPEN_SIM), v)
    return a
