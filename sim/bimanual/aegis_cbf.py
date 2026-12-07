# VERBATIM copy of the CBF part of THU-RCSCT/vlsa-aegis main/utils.py (commit ce5683c069983baef4e66025aef9da30d9d67ca2,
# MIT License, lines 1-2 and 4-153; line 3 "from robosuite.utils.camera_utils import get_real_depth_map" dropped because
# it is only used by the perception functions below line 154, which are not copied). Do not edit: glue is in aegis_arm.py.
import numpy as np
from scipy.spatial.transform import Rotation as R
import cvxpy as cp
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"



############ CBF Related Functions ##################
def rot3(euler):
    """3D rotation matrix from ZYX Euler angles (yaw, pitch, roll)."""
    roll, pitch, yaw = euler
    cz, sz = np.cos(yaw), np.sin(yaw)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cx, sx = np.cos(roll), np.sin(roll)
    Rz = np.array([[cz, -sz, 0],
                   [sz,  cz, 0],
                   [0,   0,  1]])
    Ry = np.array([[cy, 0, sy],
                   [0,  1, 0],
                   [-sy,0, cy]])
    Rx = np.array([[1, 0, 0],
                   [0, cx,-sx],
                   [0, sx, cx]])
    return Rx @ Ry @ Rz

def quat_R(quat_mj):
    quat_scipy = [quat_mj[1], quat_mj[2], quat_mj[3], quat_mj[0]]  # [x,y,z,w]
    r = R.from_quat(quat_scipy)
    rotation_matrix = r.as_matrix()
    return rotation_matrix

def quat_euler(quat_mj):
    quat_scipy = [quat_mj[1], quat_mj[2], quat_mj[3], quat_mj[0]]  # [x,y,z,w]
    r = R.from_quat(quat_scipy)
    euler = r.as_euler('XYZ', degrees=False)
    return euler

def vector_hat(v):
    """hat operator: R^3 -> so(3)"""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])

def project_matrix(z):
    """Compute (I - z z^T)."""
    z = z / (np.linalg.norm(z) + 1e-12)
    return np.eye(3) - np.outer(z, z)

    Q = np.diag(Q_diag)
    Qbar = R @ Q @ R.T
    Qbar_inv = np.linalg.inv(Qbar)
    z = z_dir / (np.linalg.norm(z_dir) + 1e-12)

    nvec = (Qbar_inv @ z).ravel()
    d = -(1 + z.T @ Qbar_inv @ p)
    a, b, c = nvec

    lim = plane_size
    grid = np.linspace(-lim, lim, npts)

    # choose best projection axis
    if abs(c) >= abs(a) and abs(c) >= abs(b):
        xx, yy = np.meshgrid(grid, grid)
        zz = (-a*xx - b*yy - d) / (c + 1e-12)
        return xx, yy, zz
    elif abs(b) >= abs(a):
        xx, zz = np.meshgrid(grid, grid)
        yy = (-a*xx - c*zz - d) / (b + 1e-12)
        return xx, yy, zz
    else:
        yy, zz = np.meshgrid(grid, grid)
        xx = (-b*yy - c*zz - d) / (a + 1e-12)
        return xx, yy, zz


def compute_h_ij(p_i, Q_i_diag, R_i,
                 p_j, Q_j_diag, R_j,
                 z_ij):
    # Calculate the value of CBF h
    # Shape matrices
    Q_i = np.diag(Q_i_diag)
    Q_j = np.diag(Q_j_diag)

    # World-shape matrices
    Qbar_i = R_i @ Q_i @ R_i.T
    Qbar_j = R_j @ Q_j @ R_j.T

    # Inverses
    Qbar_i_inv = np.linalg.inv(Qbar_i)

    # Direction
    z = z_ij / np.linalg.norm(z_ij)

    # Compute numerator and denominator
    term1 = np.linalg.norm(Qbar_j @ Qbar_i_inv @ z)
    term2 = (p_j - p_i).T @ Qbar_i_inv @ z
    denom = np.linalg.norm(Qbar_i_inv @ z)

    h_ij = (-term1 + term2 - 1.0) / denom
    return h_ij

def compute_h_coeffs_3d(p_i, Q_i_diag, R_i,
                        p_j, Q_j_diag, R_j,
                        z,
                        eps=1e-10):
    # Calculate relevant coefficients in CBF derivatives
    # build matrices
    Q_i = np.diag(Q_i_diag); Q_j = np.diag(Q_j_diag)
    Qbar_i = R_i @ Q_i @ R_i.T
    Qbar_j = R_j @ Q_j @ R_j.T
    Qbar_i_inv = np.linalg.inv(Qbar_i)
    Qbar_i_inv2 = Qbar_i_inv @ Qbar_i_inv
    Qbar_j2 = Qbar_j @ Qbar_j

    z = z / (np.linalg.norm(z)+eps)
    a_vec = Qbar_i_inv @ z
    denom = np.linalg.norm(a_vec) + eps
    b_vec = Qbar_j @ a_vec
    term1 = np.linalg.norm(b_vec) + eps
    sigma = term1 * denom + eps
    rho = (1.0 - (p_j - p_i).T @ a_vec + term1)

    # eta_row and xi_row (paper)
    eta_row = - (1.0 / denom) * (z.T @ Qbar_i_inv)
    term_mu_1 = (rho / (denom**3 + eps)) * (z.T @ Qbar_i_inv2)
    term_mu_2 = (1.0 / denom) * ((p_j - p_i).T @ Qbar_i_inv)
    term_mu_3 = (1.0 / sigma) * (z.T @ Qbar_i_inv @ Qbar_j2 @ Qbar_i_inv)
    mu_row = term_mu_1 + term_mu_2 - term_mu_3

    # zeta_tilde and nu_tilde (only need zeta_tilde)
    tmp1 = z.T @ Qbar_i_inv2 @ vector_hat(z)
    left_vec = (z.T @ Qbar_i_inv @ Qbar_j2)
    Ja_vec = vector_hat(a_vec)
    tmp2 = left_vec @ (Ja_vec - Qbar_i_inv @ vector_hat(z))
    part_a = (p_j - p_i).T @ Qbar_i_inv @ vector_hat(z)
    part_b = z.T @ Qbar_i_inv @ vector_hat(p_j - p_i)
    tmp3 = part_a + part_b
    zeta_tilde = rho * (1.0 / (denom**3 + eps)) * tmp1 + (1.0 / sigma) * tmp2 + (1.0 / denom) * tmp3

    # a_v corresponds to coefficients on world-frame velocity R_i v_i: eta_row @ (R_i)
    a_v = (eta_row @ R_i).ravel()
    a_omega = zeta_tilde @ R_i

    # a_uz: mu_row @ (I - z z^T)
    a_uz = (mu_row @ project_matrix(z)).ravel()

    # compute h for alpha(h)
    h = compute_h_ij(p_i, Q_i_diag, R_i, p_j, Q_j_diag, R_j, z)

    return a_v, a_omega, a_uz, h, mu_row   # mu_row is dh/d z_ij

