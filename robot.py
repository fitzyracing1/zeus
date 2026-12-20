#!/usr/bin/env python3
"""
Max-DOF 3D Robot Kinematics, Inverse Kinematics & Statics Engine.

Supports 1,024 to 10,485,760+ articulated 3D joints (up to 31.4M+ DOFs) with:
  - Exact SE(3) Forward Kinematics via O(log depth) parallel prefix scan
  - Exact 3D Geometric Jacobian & Damped Least Squares (Levenberg-Marquardt) IK
  - Exact Static Gravity Torque via O(depth) suffix-sum center-of-mass reduction
  - NumPy CPU backend with optional PyTorch CUDA auto-detection
"""

from __future__ import annotations

import argparse
import math
import os
try:
    import resource
except ImportError:
    resource = None
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False


@dataclass(frozen=True)
class PresetSpec:
    name: str
    tree_limbs: int
    tree_depth: int
    total_joints: int
    max_angle_rad: float
    total_mass_kg: float


PRESETS: dict[str, PresetSpec] = {
    "small": PresetSpec("small", 16, 64, 1_024, math.pi / 2.0, 10.0),
    "medium": PresetSpec("medium", 256, 256, 65_536, math.pi / 2.0, 100.0),
    "1m": PresetSpec("1m", 1_024, 1_024, 1_048_576, math.pi / 2.0, 1_000.0),
    "10m": PresetSpec("10m", 2_048, 5_120, 10_485_760, math.pi / 2.0, 10_000.0),
}


def get_peak_rss_mb() -> float:
    """Return peak resident set size of the current process in MiB."""
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return usage / (1024.0 * 1024.0)
        return usage / 1024.0
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            pass
    return 0.0


def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not _HAS_TORCH or not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested, but PyTorch with CUDA is not available on this machine."
            )
        return "cuda"
    # auto
    if _HAS_TORCH and torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------------------
# Backend-agnostic quaternion & SE(3) operations (NumPy CPU / PyTorch CUDA)
# ---------------------------------------------------------------------------

def _is_torch(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _quat_mul_out(a: Any, b: Any, out: Any, normalize: bool = True) -> None:
    """Hamilton product out = a * b for (..., 4) quaternions (w, x, y, z)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]

    out[..., 0] = aw * bw - ax * bx - ay * by - az * bz
    out[..., 1] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 2] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 3] = aw * bz + ax * by - ay * bx + az * bw

    if normalize:
        if _is_torch(out):
            norm = torch.linalg.norm(out, dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            norm = np.sqrt(
                out[..., 0] * out[..., 0]
                + out[..., 1] * out[..., 1]
                + out[..., 2] * out[..., 2]
                + out[..., 3] * out[..., 3]
            )[..., None]
            np.maximum(norm, 1e-12, out=norm)
        out /= norm


def quat_mul(a: Any, b: Any, normalize: bool = True) -> Any:
    if _is_torch(a):
        out = torch.empty(torch.broadcast_shapes(a.shape, b.shape), dtype=a.dtype, device=a.device)
    else:
        out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=a.dtype)
    _quat_mul_out(a, b, out, normalize=normalize)
    return out


def quat_rotate(q: Any, v: Any) -> Any:
    """Rotate 3D vector(s) v (..., 3) by unit quaternion(s) q (..., 4)."""
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    if _is_torch(q):
        qv_b, v_b = torch.broadcast_tensors(qv, v)
        t = 2.0 * torch.linalg.cross(qv_b, v_b, dim=-1)
        return v_b + qw * t + torch.linalg.cross(qv_b, t, dim=-1)
    # Direct component math avoids allocating extra intermediate arrays in NumPy
    qx, qy, qz = q[..., 1], q[..., 2], q[..., 3]
    qw0 = q[..., 0]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]

    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)

    out = np.empty(np.broadcast_shapes(q.shape[:-1], v.shape[:-1]) + (3,), dtype=q.dtype)
    out[..., 0] = vx + qw0 * tx + (qy * tz - qz * ty)
    out[..., 1] = vy + qw0 * ty + (qz * tx - qx * tz)
    out[..., 2] = vz + qw0 * tz + (qx * ty - qy * tx)
    return out


def _quat_rotate_add_out(q: Any, v: Any, add: Any, out: Any) -> None:
    """Compute out = add + rotate(q, v) in-place into out."""
    if _is_torch(q):
        qw = q[..., 0:1]
        qv = q[..., 1:4]
        qv_b, v_b = torch.broadcast_tensors(qv, v)
        t = 2.0 * torch.linalg.cross(qv_b, v_b, dim=-1)
        out.copy_(add + v_b + qw * t + torch.linalg.cross(qv_b, t, dim=-1))
        return

    qw0, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]

    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)

    out[..., 0] = add[..., 0] + vx + qw0 * tx + (qy * tz - qz * ty)
    out[..., 1] = add[..., 1] + vy + qw0 * ty + (qz * tx - qx * tz)
    out[..., 2] = add[..., 2] + vz + qw0 * tz + (qx * ty - qy * tx)


def quat_rotate_z(q: Any, length: Any) -> Any:
    """Fast exact rotation of local (0, 0, length) by unit quaternion q (..., 4)."""
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    if _is_torch(q):
        x = 2.0 * (qx * qz + qw * qy) * length
        y = 2.0 * (qy * qz - qw * qx) * length
        z = (1.0 - 2.0 * (qx * qx + qy * qy)) * length
        return torch.stack((x, y, z), dim=-1)
    out = np.empty(q.shape[:-1] + (3,), dtype=q.dtype)
    out[..., 0] = (2.0 * (qx * qz + qw * qy)) * length
    out[..., 1] = (2.0 * (qy * qz - qw * qx)) * length
    out[..., 2] = (1.0 - 2.0 * (qx * qx + qy * qy)) * length
    return out


def quat_rotate_basis(q: Any, axis: int) -> Any:
    """Rotate canonical unit basis vector e_axis (0=X, 1=Y, 2=Z) by unit quaternion q."""
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    if _is_torch(q):
        if axis == 0:
            return torch.stack(
                (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz), 2.0 * (qx * qz - qw * qy)),
                dim=-1,
            )
        if axis == 1:
            return torch.stack(
                (2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx)),
                dim=-1,
            )
        return torch.stack(
            (2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)),
            dim=-1,
        )

    out = np.empty(q.shape[:-1] + (3,), dtype=q.dtype)
    if axis == 0:
        out[..., 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
        out[..., 1] = 2.0 * (qx * qy + qw * qz)
        out[..., 2] = 2.0 * (qx * qz - qw * qy)
    elif axis == 1:
        out[..., 0] = 2.0 * (qx * qy - qw * qz)
        out[..., 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
        out[..., 2] = 2.0 * (qy * qz + qw * qx)
    else:
        out[..., 0] = 2.0 * (qx * qz + qw * qy)
        out[..., 1] = 2.0 * (qy * qz - qw * qx)
        out[..., 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    return out


def _quat_axis_angle(angle: Any, axis: int) -> Any:
    """Build unit quaternion for rotation by angle about canonical axis 0=X, 1=Y, 2=Z."""
    half = 0.5 * angle
    if _is_torch(angle):
        q = torch.zeros(angle.shape + (4,), dtype=angle.dtype, device=angle.device)
        q[..., 0] = torch.cos(half)
        q[..., axis + 1] = torch.sin(half)
        return q
    q = np.zeros(angle.shape + (4,), dtype=angle.dtype)
    q[..., 0] = np.cos(half)
    q[..., axis + 1] = np.sin(half)
    return q


def _se3_prefix_scan(q_init: Any, t_init: Any) -> Tuple[Any, Any]:
    """
    Exact associative Hillis-Steele parallel prefix scan in SE(3) along axis=1.
    Given elements E_j = (q_j, t_j) of shape (B, D, 4) and (B, D, 3), computes
    P_j = E_0 o E_1 o ... o E_j in O(log D) vectorized steps.
    """
    depth = q_init.shape[1]
    if _is_torch(q_init):
        q = q_init.clone()
        t = t_init.clone()
        q_buf = torch.empty_like(q)
        t_buf = torch.empty_like(t)
    else:
        q = q_init.copy()
        t = t_init.copy()
        q_buf = np.empty_like(q)
        t_buf = np.empty_like(t)

    step = 1
    while step < depth:
        q_buf[:, :step] = q[:, :step]
        t_buf[:, :step] = t[:, :step]

        _quat_mul_out(q[:, :-step], q[:, step:], q_buf[:, step:], normalize=True)
        _quat_rotate_add_out(q[:, :-step], t[:, step:], t[:, :-step], t_buf[:, step:])

        q, q_buf = q_buf, q
        t, t_buf = t_buf, t
        step <<= 1

    return q, t


# ---------------------------------------------------------------------------
# Robot Engine
# ---------------------------------------------------------------------------

class HyperArticulatedRobot:
    """
    Vectorized 3D robot kinematics, inverse kinematics, and static gravity engine.

    Topology:
      - 'tree':  B limbs mounted on a central helical chassis spine, each with D joints.
      - 'chain': 1 unbroken serial continuum arm of N = B * D sequential joints.

    Joint types (--dof-per-joint):
      - 1: Revolute joint, alternating local X and Y axes along each limb.
      - 2: Universal joint (intrinsic X then Y).
      - 3: Spherical / 3-axis gimbal joint (intrinsic X then Y then Z).
    """

    def __init__(
        self,
        preset: str = "1m",
        topology: str = "tree",
        dof_per_joint: int = 1,
        dtype: str = "float32",
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
        if topology not in ("tree", "chain"):
            raise ValueError(f"Unknown topology '{topology}'. Choose 'tree' or 'chain'.")
        if dof_per_joint not in (1, 2, 3):
            raise ValueError("dof_per_joint must be 1, 2, or 3.")
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'.")

        self.spec = PRESETS[preset]
        self.preset = preset
        self.topology = topology
        self.dof_per_joint = dof_per_joint
        self.dtype_name = dtype
        self.device = resolve_device(device)
        self.use_torch = self.device == "cuda"

        if topology == "tree":
            self.num_limbs = self.spec.tree_limbs
            self.depth = self.spec.tree_depth
        else:
            self.num_limbs = 1
            self.depth = self.spec.total_joints

        self.num_joints = self.num_limbs * self.depth
        self.total_dofs = self.num_joints * self.dof_per_joint
        self.max_angle = self.spec.max_angle_rad

        self.np_dtype = np.float32 if dtype == "float32" else np.float64
        self.torch_dtype = (
            (torch.float32 if dtype == "float32" else torch.float64)
            if self.use_torch
            else None
        )

        # Choose physically reasonable link lengths so total limb length is ~3-10 m
        # (ensuring float32 ULP << 1e-4 even at 1M-joint serial chain depth).
        base_link_len = min(0.05, max(1e-5, 10.0 / float(self.depth)))
        self.link_length = float(base_link_len)
        self.limb_reach = self.link_length * self.depth

        # Per-link lengths (D,) and masses (D,)
        link_lengths_np = np.full((self.depth,), self.link_length, dtype=self.np_dtype)
        # Slightly tapered mass per link so proximal links are heavier than tips
        taper = np.linspace(1.5, 0.5, self.depth, dtype=self.np_dtype)
        link_mass_unit = (self.spec.total_mass_kg / float(self.num_limbs)) / float(np.sum(taper))
        link_masses_np = (taper * link_mass_unit).astype(self.np_dtype)

        # Base mounting transforms (B, 4) and (B, 3)
        q_base_np, p_base_np = self._build_base_mounts()

        # Initialize joint angles with small smooth non-zero pose
        rng = np.random.default_rng(seed)
        init_scale = min(0.05, 0.5 / math.sqrt(float(self.depth)))
        angles_np = rng.uniform(
            -init_scale, init_scale, size=(self.num_limbs, self.depth, self.dof_per_joint)
        ).astype(self.np_dtype)

        # For 1-DOF alternating X/Y axes: even j -> X (0), odd j -> Y (1)
        axes_1dof_np = (np.arange(self.depth, dtype=np.int8) & 1)

        if self.use_torch:
            self.link_lengths = torch.as_tensor(link_lengths_np, dtype=self.torch_dtype, device="cuda")
            self.link_masses = torch.as_tensor(link_masses_np, dtype=self.torch_dtype, device="cuda")
            self.q_base = torch.as_tensor(q_base_np, dtype=self.torch_dtype, device="cuda")
            self.p_base = torch.as_tensor(p_base_np, dtype=self.torch_dtype, device="cuda")
            self.angles = torch.as_tensor(angles_np, dtype=self.torch_dtype, device="cuda")
            self.axes_1dof = torch.as_tensor(axes_1dof_np, dtype=torch.int8, device="cuda")
            self.gravity = torch.tensor([0.0, 0.0, -9.81], dtype=self.torch_dtype, device="cuda")
        else:
            self.link_lengths = link_lengths_np
            self.link_masses = link_masses_np
            self.q_base = q_base_np
            self.p_base = p_base_np
            self.angles = angles_np
            self.axes_1dof = axes_1dof_np
            self.gravity = np.array([0.0, 0.0, -9.81], dtype=self.np_dtype)

    def _build_base_mounts(self) -> Tuple[np.ndarray, np.ndarray]:
        """Place limb bases on a helical cylindrical chassis spine (or origin for chain)."""
        B = self.num_limbs
        q_base = np.zeros((B, 4), dtype=self.np_dtype)
        p_base = np.zeros((B, 3), dtype=self.np_dtype)
        if self.topology == "chain" or B == 1:
            q_base[:, 0] = 1.0
            return q_base, p_base

        # Golden-angle spiral around a cylinder of radius 0.5 m, height 2.0 m
        idx = np.arange(B, dtype=np.float64)
        az = idx * 2.399963229728653  # golden angle (rad)
        z = -1.0 + 2.0 * (idx / max(1.0, float(B - 1)))
        radius = 0.5
        p_base[:, 0] = (radius * np.cos(az)).astype(self.np_dtype)
        p_base[:, 1] = (radius * np.sin(az)).astype(self.np_dtype)
        p_base[:, 2] = z.astype(self.np_dtype)

        # Orient each limb's local +Z radially outward: R_z(az) * R_y(pi/2)
        half_az = 0.5 * az
        c_az, s_az = np.cos(half_az), np.sin(half_az)
        c_y = math.cos(math.pi / 4.0)
        s_y = math.sin(math.pi / 4.0)
        # q_z(az) * q_y(pi/2) = (c_az*c_y, -s_az*s_y, c_az*s_y, s_az*c_y)
        q_base[:, 0] = (c_az * c_y).astype(self.np_dtype)
        q_base[:, 1] = (-s_az * s_y).astype(self.np_dtype)
        q_base[:, 2] = (c_az * s_y).astype(self.np_dtype)
        q_base[:, 3] = (s_az * c_y).astype(self.np_dtype)
        return q_base, p_base

    def _to_numpy(self, x: Any) -> np.ndarray:
        if _is_torch(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _sync(self) -> None:
        if self.use_torch:
            torch.cuda.synchronize()

    def _local_rotations(self, angles: Any) -> Any:
        """Convert joint angles (B, D, dof) into local unit quaternions (B, D, 4)."""
        if self.dof_per_joint == 1:
            half = 0.5 * angles[..., 0]
            if _is_torch(angles):
                q = torch.zeros(angles.shape[:2] + (4,), dtype=angles.dtype, device=angles.device)
                q[..., 0] = torch.cos(half)
                s = torch.sin(half)
                q[:, 0::2, 1] = s[:, 0::2]
                q[:, 1::2, 2] = s[:, 1::2]
                return q
            q = np.zeros(angles.shape[:2] + (4,), dtype=angles.dtype)
            q[..., 0] = np.cos(half)
            s = np.sin(half)
            q[:, 0::2, 1] = s[:, 0::2]
            q[:, 1::2, 2] = s[:, 1::2]
            return q

        qx = _quat_axis_angle(angles[..., 0], 0)
        qy = _quat_axis_angle(angles[..., 1], 1)
        qxy = quat_mul(qx, qy, normalize=False)
        if self.dof_per_joint == 2:
            return qxy
        qz = _quat_axis_angle(angles[..., 2], 2)
        return quat_mul(qxy, qz, normalize=True)

    def forward_kinematics(
        self,
        angles: Optional[Any] = None,
        limb_idx: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Compute exact 3D world pose of every joint and link endpoint in O(log depth).

        Returns dict with:
          - q_in:    (B, D, 4) world orientation entering joint j (before joint j rotates)
          - q_out:   (B, D, 4) world orientation exiting joint j (orientation of link j)
          - p_joint: (B, D, 3) world 3D position of joint j's pivot
          - p_end:   (B, D, 3) world 3D position of link j's distal end
          - p_tip:   (B, 3)    world 3D position of each limb's end-effector
        """
        if angles is None:
            angles = self.angles
        if limb_idx is not None:
            ang = angles[limb_idx : limb_idx + 1]
            qb = self.q_base[limb_idx : limb_idx + 1]
            pb = self.p_base[limb_idx : limb_idx + 1]
        else:
            ang = angles
            qb = self.q_base
            pb = self.p_base

        # Local transforms E_j = (q_loc[j], rotate(q_loc[j], (0, 0, L_j)))
        q_loc = self._local_rotations(ang)
        t_loc = quat_rotate_z(q_loc, self.link_lengths[None, :])

        # O(log D) parallel prefix scan in SE(3)
        q_scan, t_scan = _se3_prefix_scan(q_loc, t_loc)

        # Apply base transform (q_base, p_base)
        q_out = quat_mul(qb[:, None, :], q_scan, normalize=True)
        p_end = pb[:, None, :] + quat_rotate(qb[:, None, :], t_scan)

        # Incoming orientation & pivot position for every joint j:
        # j = 0 -> base; j > 0 -> output of j - 1
        if self.use_torch:
            q_in = torch.empty_like(q_out)
            p_joint = torch.empty_like(p_end)
        else:
            q_in = np.empty_like(q_out)
            p_joint = np.empty_like(p_end)

        q_in[:, 0, :] = qb
        p_joint[:, 0, :] = pb
        if self.depth > 1:
            q_in[:, 1:, :] = q_out[:, :-1, :]
            p_joint[:, 1:, :] = p_end[:, :-1, :]

        return {
            "q_in": q_in,
            "q_out": q_out,
            "p_joint": p_joint,
            "p_end": p_end,
            "p_tip": p_end[:, -1, :],
        }

    def world_joint_axes(self, q_in: Any, angles: Any) -> Any:
        """
        Compute exact world-frame unit rotation axis for every DOF: shape (B, D, dof, 3).
        """
        B, D = q_in.shape[:2]
        if self.dof_per_joint == 1:
            if self.use_torch:
                axes = torch.empty((B, D, 1, 3), dtype=q_in.dtype, device=q_in.device)
            else:
                axes = np.empty((B, D, 1, 3), dtype=q_in.dtype)
            axes[:, 0::2, 0, :] = quat_rotate_basis(q_in[:, 0::2, :], 0)
            if D > 1:
                axes[:, 1::2, 0, :] = quat_rotate_basis(q_in[:, 1::2, :], 1)
            return axes

        a0 = quat_rotate_basis(q_in, 0)
        qx = _quat_axis_angle(angles[..., 0], 0)
        q_after_x = quat_mul(q_in, qx, normalize=False)
        a1 = quat_rotate_basis(q_after_x, 1)

        if self.dof_per_joint == 2:
            if self.use_torch:
                return torch.stack((a0, a1), dim=2)
            return np.stack((a0, a1), axis=2)

        qy = _quat_axis_angle(angles[..., 1], 1)
        q_after_xy = quat_mul(q_after_x, qy, normalize=False)
        a2 = quat_rotate_basis(q_after_xy, 2)
        if self.use_torch:
            return torch.stack((a0, a1, a2), dim=2)
        return np.stack((a0, a1, a2), axis=2)

    def geometric_jacobian(
        self, fk: dict[str, Any], angles: Any
    ) -> Any:
        """
        Exact analytical 3D position Jacobian J of shape (B, D, dof, 3):
            J[b, j, k, :] = a[b, j, k, :] x (p_tip[b, :] - p_joint[b, j, :])
        """
        axes = self.world_joint_axes(fk["q_in"], angles)
        r = fk["p_tip"][:, None, None, :] - fk["p_joint"][:, :, None, :]
        if self.use_torch:
            return torch.linalg.cross(axes, r, dim=-1)
        out = np.empty_like(axes)
        ax, ay, az = axes[..., 0], axes[..., 1], axes[..., 2]
        rx, ry, rz = r[..., 0], r[..., 1], r[..., 2]
        out[..., 0] = ay * rz - az * ry
        out[..., 1] = az * rx - ax * rz
        out[..., 2] = ax * ry - ay * rx
        return out

    def solve_ik(
        self,
        target: np.ndarray,
        limb: str = "0",
        steps: int = 40,
        lr: float = 1.0,
        damping: float = 1e-2,
        tol: float = 1e-5,
    ) -> dict[str, Any]:
        """
        Damped Least Squares (Levenberg-Marquardt) inverse kinematics with
        hard joint-angle clamping [-max_angle, +max_angle].

        Uses exact 3x3 normal-equation inversion per limb:
            dtheta = J^T (J J^T + lambda^2 I_3)^{-1} e
        """
        single_limb = limb != "all"
        limb_idx: Optional[int] = int(limb) if single_limb else None
        if single_limb and not (0 <= limb_idx < self.num_limbs):  # type: ignore
            raise ValueError(f"limb index {limb_idx} out of range [0, {self.num_limbs - 1}]")

        target_np = np.asarray(target, dtype=self.np_dtype)
        if single_limb:
            target_np = target_np.reshape(1, 3)
        else:
            if target_np.shape == (3,):
                target_np = np.broadcast_to(target_np[None, :], (self.num_limbs, 3)).copy()
            elif target_np.shape != (self.num_limbs, 3):
                raise ValueError(
                    f"Target shape {target_np.shape} must be (3,) or ({self.num_limbs}, 3)"
                )

        if self.use_torch:
            tgt = torch.as_tensor(target_np, dtype=self.torch_dtype, device="cuda")
            ang = (
                self.angles[limb_idx : limb_idx + 1].clone()
                if single_limb
                else self.angles.clone()
            )
            eye3 = torch.eye(3, dtype=self.torch_dtype, device="cuda")[None, :, :]
        else:
            tgt = target_np
            ang = (
                self.angles[limb_idx : limb_idx + 1].copy()
                if single_limb
                else self.angles.copy()
            )
            eye3 = np.eye(3, dtype=self.np_dtype)[None, :, :]

        B_act = ang.shape[0]
        lam = float(damping)
        history: list[float] = []

        self._sync()
        t0 = time.perf_counter()

        fk = self.forward_kinematics(angles=ang, limb_idx=limb_idx)
        err = tgt - fk["p_tip"]
        if self.use_torch:
            err_norm = float(torch.linalg.norm(err, dim=-1).max().item())
            mean_err = float(torch.linalg.norm(err, dim=-1).mean().item())
        else:
            norms = np.linalg.norm(err, axis=-1)
            err_norm = float(norms.max())
            mean_err = float(norms.mean())
        initial_max_err = err_norm
        initial_mean_err = mean_err
        history.append(err_norm)

        steps_run = 0
        for step in range(steps):
            if err_norm <= tol:
                break
            steps_run = step + 1

            J = self.geometric_jacobian(fk, ang)  # (B_act, D, dof, 3)
            J_flat = J.reshape(B_act, self.depth * self.dof_per_joint, 3)

            # A = J_flat^T @ J_flat + lam^2 * I_3  -> shape (B_act, 3, 3)
            # Trust-region cap on cumulative limb bend (L1 norm of dtheta per limb)
            # keeps first-order linearization valid at any depth (64 to 1,048,576+).
            max_bend_rad = 1.5
            if self.use_torch:
                A = torch.einsum("bni,bnj->bij", J_flat, J_flat) + (lam * lam) * eye3
                y = torch.linalg.solve(A, err[..., None])[..., 0]
                dtheta = (lr * torch.einsum("bni,bi->bn", J_flat, y)).reshape_as(ang)
                total_bend = dtheta.abs().sum(dim=(1, 2), keepdim=True).clamp_min(max_bend_rad)
                dtheta = dtheta * (max_bend_rad / total_bend)
                cand = torch.clamp(ang + dtheta, -self.max_angle, self.max_angle)
            else:
                A = np.matmul(J_flat.swapaxes(1, 2), J_flat) + (lam * lam) * eye3
                y = np.linalg.solve(A, err[..., None])
                dtheta = (lr * np.matmul(J_flat, y)[..., 0]).reshape(ang.shape)
                total_bend = np.maximum(np.sum(np.abs(dtheta), axis=(1, 2), keepdims=True), max_bend_rad)
                dtheta = dtheta * (max_bend_rad / total_bend)
                cand = np.clip(ang + dtheta, -self.max_angle, self.max_angle)

            fk_cand = self.forward_kinematics(angles=cand, limb_idx=limb_idx)
            err_cand = tgt - fk_cand["p_tip"]
            if self.use_torch:
                cand_max = float(torch.linalg.norm(err_cand, dim=-1).max().item())
                cand_mean = float(torch.linalg.norm(err_cand, dim=-1).mean().item())
            else:
                cnorms = np.linalg.norm(err_cand, axis=-1)
                cand_max = float(cnorms.max())
                cand_mean = float(cnorms.mean())

            if cand_mean < mean_err:
                ang = cand
                fk = fk_cand
                err = err_cand
                err_norm = cand_max
                mean_err = cand_mean
                lam = max(1e-6, lam * 0.5)
            else:
                lam = min(1e4, lam * 4.0)

            history.append(err_norm)

        self._sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Commit updated angles back to robot state
        if single_limb:
            self.angles[limb_idx : limb_idx + 1] = ang
        else:
            self.angles = ang

        # Verify 0 joint-limit violations
        ang_np = self._to_numpy(ang)
        violations = int(np.sum(np.abs(ang_np) > self.max_angle + 1e-6))

        return {
            "limb": limb,
            "limbs_solved": B_act,
            "steps_run": steps_run,
            "initial_max_error_m": initial_max_err,
            "initial_mean_error_m": initial_mean_err,
            "final_max_error_m": err_norm,
            "final_mean_error_m": mean_err,
            "limit_violations": violations,
            "elapsed_ms": elapsed_ms,
            "ms_per_step": elapsed_ms / max(1, steps_run),
            "final_tip": self._to_numpy(fk["p_tip"]),
            "history": history,
        }

    def static_gravity_torque(
        self,
        fk: Optional[dict[str, Any]] = None,
        angles: Optional[Any] = None,
    ) -> Any:
        """
        Exact static gravity torque at every joint & DOF via bottom-up suffix sum:
            tau_i = a_i . ((c_down,i - p_i) x (m_down,i * g))
        Returns array of shape (B, D, dof) in N*m.
        """
        if angles is None:
            angles = self.angles
        if fk is None:
            fk = self.forward_kinematics(angles=angles)

        p_joint = fk["p_joint"]  # (B, D, 3)
        p_end = fk["p_end"]      # (B, D, 3)
        c_link = 0.5 * (p_joint + p_end)  # Link COM at midpoint

        axes = self.world_joint_axes(fk["q_in"], angles)  # (B, D, dof, 3)

        if self.use_torch:
            m = self.link_masses  # (D,)
            m_down = torch.flip(torch.cumsum(torch.flip(m, dims=(0,)), dim=0), dims=(0,))
            mc = c_link * m[None, :, None]
            mc_down = torch.flip(torch.cumsum(torch.flip(mc, dims=(1,)), dim=1), dims=(1,))
            c_down = mc_down / m_down[None, :, None]
            lever = c_down - p_joint
            force = m_down[None, :, None] * self.gravity[None, None, :]
            moment = torch.linalg.cross(lever, force, dim=-1)  # (B, D, 3)
            return torch.sum(axes * moment[:, :, None, :], dim=-1)

        m = self.link_masses  # (D,)
        m_down = np.cumsum(m[::-1])[::-1]  # (D,)
        mc = c_link * m[None, :, None]
        mc_down = np.cumsum(mc[:, ::-1, :], axis=1)[:, ::-1, :]
        c_down = mc_down / m_down[None, :, None]
        lever = c_down - p_joint
        # gravity = (0, 0, g_z), so lever x (0, 0, f_z) = (lever_y * f_z, -lever_x * f_z, 0)
        fz = m_down[None, :] * self.gravity[2]
        mx = lever[..., 1] * fz
        my = -lever[..., 0] * fz
        return axes[..., 0] * mx[:, :, None] + axes[..., 1] * my[:, :, None]

    def info_dict(self) -> dict[str, Any]:
        bytes_per_float = 4 if self.dtype_name == "float32" else 8
        state_mb = (
            self.num_joints * (self.dof_per_joint + 4 + 3) * bytes_per_float
        ) / (1024.0 * 1024.0)
        return {
            "preset": self.preset,
            "topology": self.topology,
            "device": self.device,
            "dtype": self.dtype_name,
            "num_limbs": self.num_limbs,
            "joints_per_limb": self.depth,
            "total_joints": self.num_joints,
            "dof_per_joint": self.dof_per_joint,
            "total_dofs": self.total_dofs,
            "link_length_m": self.link_length,
            "limb_reach_m": self.limb_reach,
            "joint_limit_rad": self.max_angle,
            "total_mass_kg": self.spec.total_mass_kg,
            "est_state_mb": state_mb,
        }


# ---------------------------------------------------------------------------
# Reference implementations for strict verification
# ---------------------------------------------------------------------------

def _naive_sequential_fk(
    robot: HyperArticulatedRobot, limb_idx: int, max_joints: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Dead-simple scalar sequential FK loop on a single limb for ground-truth check."""
    ang = robot._to_numpy(robot.angles[limb_idx, :max_joints]).astype(np.float64)
    q = robot._to_numpy(robot.q_base[limb_idx]).astype(np.float64)
    p = robot._to_numpy(robot.p_base[limb_idx]).astype(np.float64)
    lengths = robot._to_numpy(robot.link_lengths[:max_joints]).astype(np.float64)

    def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        r = np.array([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ], dtype=np.float64)
        return r / np.linalg.norm(r)

    def qrot(qv: np.ndarray, v: np.ndarray) -> np.ndarray:
        qw = qv[0]
        u = qv[1:4]
        t = 2.0 * np.cross(u, v)
        return v + qw * t + np.cross(u, t)

    def qaxis(theta: float, axis: int) -> np.ndarray:
        r = np.zeros(4, dtype=np.float64)
        r[0] = math.cos(0.5 * theta)
        r[axis + 1] = math.sin(0.5 * theta)
        return r

    p_joints = np.empty((max_joints, 3), dtype=np.float64)
    p_ends = np.empty((max_joints, 3), dtype=np.float64)

    for j in range(max_joints):
        p_joints[j] = p
        if robot.dof_per_joint == 1:
            qloc = qaxis(float(ang[j, 0]), j & 1)
        elif robot.dof_per_joint == 2:
            qloc = qmul(qaxis(float(ang[j, 0]), 0), qaxis(float(ang[j, 1]), 1))
        else:
            qloc = qmul(
                qmul(qaxis(float(ang[j, 0]), 0), qaxis(float(ang[j, 1]), 1)),
                qaxis(float(ang[j, 2]), 2),
            )
        q = qmul(q, qloc)
        p = p + qrot(q, np.array([0.0, 0.0, float(lengths[j])], dtype=np.float64))
        p_ends[j] = p

    return p_joints, p_ends


def _naive_gravity_torque(robot: HyperArticulatedRobot, limb_idx: int) -> np.ndarray:
    """Dead-simple O(D^2) gravity torque reference on a single limb."""
    fk = robot.forward_kinematics(limb_idx=limb_idx)
    ang = robot.angles[limb_idx : limb_idx + 1]
    p_joint = robot._to_numpy(fk["p_joint"][0]).astype(np.float64)
    p_end = robot._to_numpy(fk["p_end"][0]).astype(np.float64)
    axes = robot._to_numpy(robot.world_joint_axes(fk["q_in"], ang)[0]).astype(np.float64)
    masses = robot._to_numpy(robot.link_masses).astype(np.float64)
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    D = robot.depth
    c_link = 0.5 * (p_joint + p_end)
    tau = np.zeros((D, robot.dof_per_joint), dtype=np.float64)

    for i in range(D):
        moment = np.zeros(3, dtype=np.float64)
        for k in range(i, D):
            moment += np.cross(c_link[k] - p_joint[i], masses[k] * g)
        for d in range(robot.dof_per_joint):
            tau[i, d] = float(np.dot(axes[i, d], moment))
    return tau


def run_verification(robot: HyperArticulatedRobot) -> bool:
    """Run all 5 strict mathematical verification checks."""
    print(f"=== STRICT VERIFICATION: preset={robot.preset}, topology={robot.topology}, "
          f"joints={robot.num_joints:,}, dofs={robot.total_dofs:,} ({robot.dtype_name}, {robot.device}) ===")

    all_passed = True

    # 1. Exact FK vs naive sequential reference
    check_depth = min(robot.depth, 2048)
    fk_full = robot.forward_kinematics()
    p_end_0 = robot._to_numpy(fk_full["p_end"][0, :check_depth]).astype(np.float64)
    _, ref_ends = _naive_sequential_fk(robot, limb_idx=0, max_joints=check_depth)
    fk_err = float(np.max(np.linalg.norm(p_end_0 - ref_ends, axis=-1)))
    p1 = fk_err < 1e-4
    all_passed &= p1
    print(f"[{'PASS' if p1 else 'FAIL'}] 1. Parallel-scan FK vs sequential reference "
          f"(first {check_depth} joints): max_pos_err = {fk_err:.3e} m (limit < 1e-4)")

    # 2. Exact link-length invariance across ALL joints
    p_joint_np = robot._to_numpy(fk_full["p_joint"])
    p_end_np = robot._to_numpy(fk_full["p_end"])
    seg_vecs = p_end_np - p_joint_np
    seg_lens = np.linalg.norm(seg_vecs, axis=-1)
    target_lens = robot._to_numpy(robot.link_lengths)[None, :]
    len_err = float(np.max(np.abs(seg_lens - target_lens)))
    p2 = len_err < 1e-4
    all_passed &= p2
    print(f"[{'PASS' if p2 else 'FAIL'}] 2. Link-length invariance across ALL {robot.num_joints:,} joints: "
          f"max_len_err = {len_err:.3e} m (limit < 1e-4)")

    # Free full FK arrays before next checks to keep memory lean on 10M
    del p_joint_np, p_end_np, seg_vecs, seg_lens, fk_full

    # 3. Analytical Jacobian vs central finite differences
    # Check a representative set of joints across the full depth of limb 0
    eps = 1e-3 if robot.dtype_name == "float32" else 1e-6
    fk0 = robot.forward_kinematics(limb_idx=0)
    ang0 = robot.angles[0:1]
    J_ana = robot._to_numpy(robot.geometric_jacobian(fk0, ang0)[0])  # (D, dof, 3)

    sample_indices = sorted(set(
        [0, 1, robot.depth // 4, robot.depth // 2, (3 * robot.depth) // 4, robot.depth - 2, robot.depth - 1]
    ))
    sample_indices = [idx for idx in sample_indices if 0 <= idx < robot.depth]

    max_jac_err = 0.0
    for j in sample_indices:
        for d in range(robot.dof_per_joint):
            if robot.use_torch:
                ang_p = ang0.clone()
                ang_m = ang0.clone()
            else:
                ang_p = ang0.copy()
                ang_m = ang0.copy()
            ang_p[0, j, d] += eps
            ang_m[0, j, d] -= eps
            tip_p = robot._to_numpy(robot.forward_kinematics(angles=ang_p, limb_idx=0)["p_tip"][0]).astype(np.float64)
            tip_m = robot._to_numpy(robot.forward_kinematics(angles=ang_m, limb_idx=0)["p_tip"][0]).astype(np.float64)
            j_num = (tip_p - tip_m) / (2.0 * eps)
            j_err = float(np.linalg.norm(J_ana[j, d].astype(np.float64) - j_num))
            if j_err > max_jac_err:
                max_jac_err = j_err

    p3 = max_jac_err < 1e-3
    all_passed &= p3
    print(f"[{'PASS' if p3 else 'FAIL'}] 3. Analytical Jacobian vs central finite diff "
          f"({len(sample_indices)} sampled joints across depth {robot.depth:,}): "
          f"max_err = {max_jac_err:.3e} (limit < 1e-3)")

    # 4. Real IK convergence (single limb AND multi-limb when tree)
    # Save original angles so verification is non-destructive
    saved_angles = robot.angles.clone() if robot.use_torch else robot.angles.copy()

    # Construct a reachable 3D target ~1.5-3.0 m away from limb 0's current tip
    base0 = robot._to_numpy(robot.p_base[0]).astype(np.float64)
    tip0 = robot._to_numpy(fk0["p_tip"][0]).astype(np.float64)
    reach = robot.limb_reach
    # Target at ~55% of limb reach rotated ~60 deg off current tip vector
    v_cur = tip0 - base0
    v_norm = max(1e-6, float(np.linalg.norm(v_cur)))
    # Orthogonal direction
    ref_up = np.array([0.0, 0.0, 1.0]) if abs(v_cur[2] / v_norm) < 0.9 else np.array([1.0, 0.0, 0.0])
    orth = np.cross(v_cur, ref_up)
    orth /= np.linalg.norm(orth)
    target0 = base0 + (0.45 * reach) * (v_cur / v_norm) + (0.35 * reach) * orth

    ik_single = robot.solve_ik(target0, limb="0", steps=60, lr=1.0, tol=1e-5)
    p4_single = (ik_single["final_max_error_m"] < 1e-4) and (ik_single["limit_violations"] == 0)
    all_passed &= p4_single
    print(f"[{'PASS' if p4_single else 'FAIL'}] 4a. Single-limb IK convergence (limb 0, {robot.depth:,} joints): "
          f"{ik_single['initial_max_error_m']:.3f} m -> {ik_single['final_max_error_m']:.3e} m "
          f"in {ik_single['steps_run']} steps ({ik_single['elapsed_ms']:.1f} ms, "
          f"{ik_single['limit_violations']} limit violations)")

    # Restore angles before multi-limb IK test
    robot.angles = saved_angles.clone() if robot.use_torch else saved_angles.copy()
    if robot.num_limbs > 1:
        # Multi-limb simultaneous IK: move EVERY limb's tip to a distinct reachable 3D target
        fk_all = robot.forward_kinematics()
        bases = robot._to_numpy(robot.p_base).astype(np.float64)
        tips = robot._to_numpy(fk_all["p_tip"]).astype(np.float64)
        v = tips - bases
        vn = np.maximum(1e-6, np.linalg.norm(v, axis=-1, keepdims=True))
        v_hat = v / vn
        # Rotate each limb target toward +Z / tangential offset
        up = np.zeros_like(v_hat)
        up[:, 2] = 1.0
        tang = np.cross(v_hat, up)
        tn = np.linalg.norm(tang, axis=-1, keepdims=True)
        # Fallback if parallel to Z
        mask = (tn[:, 0] < 1e-4)
        if np.any(mask):
            tang[mask] = np.array([1.0, 0.0, 0.0])
            tn = np.linalg.norm(tang, axis=-1, keepdims=True)
        tang /= tn
        targets_all = bases + (0.55 * reach) * v_hat + (0.30 * reach) * tang + np.array([0.0, 0.0, 0.15 * reach])

        del fk_all
        ik_multi = robot.solve_ik(targets_all, limb="all", steps=50, lr=1.0, tol=1e-5)
        p4_multi = (ik_multi["final_max_error_m"] < 1e-4) and (ik_multi["limit_violations"] == 0)
        all_passed &= p4_multi
        print(f"[{'PASS' if p4_multi else 'FAIL'}] 4b. Multi-limb simultaneous IK ({robot.num_limbs:,} limbs, "
              f"{robot.num_joints:,} joints): "
              f"{ik_multi['initial_max_error_m']:.3f} m -> {ik_multi['final_max_error_m']:.3e} m "
              f"in {ik_multi['steps_run']} steps ({ik_multi['elapsed_ms']:.1f} ms, "
              f"{ik_multi['ms_per_step']:.1f} ms/step, {ik_multi['limit_violations']} limit violations)")

    robot.angles = saved_angles

    # 5. Exact static gravity torque vs naive O(N^2) reference
    # On large depths (e.g. > 512), verify on a small sub-robot of depth 64 using exact same method
    if robot.depth <= 256:
        tau_vec = robot._to_numpy(robot.static_gravity_torque(limb_idx=None) if False else robot.static_gravity_torque())[0].astype(np.float64)
        tau_ref = _naive_gravity_torque(robot, limb_idx=0)
        rel_denom = max(1.0, float(np.max(np.abs(tau_ref))))
        tau_err = float(np.max(np.abs(tau_vec - tau_ref))) / rel_denom
        p5 = tau_err < 1e-4
        all_passed &= p5
        print(f"[{'PASS' if p5 else 'FAIL'}] 5. Static gravity torque vs naive O(D^2) reference "
              f"(depth {robot.depth}): max_rel_err = {tau_err:.3e} (limit < 1e-4)")
    else:
        # Check gravity torque runs cleanly on the full robot AND matches O(D^2) on small reference
        tau_full = robot.static_gravity_torque()
        tau_max = float(np.max(np.abs(robot._to_numpy(tau_full))))
        del tau_full
        ref_bot = HyperArticulatedRobot(
            preset="small", topology="tree", dof_per_joint=robot.dof_per_joint,
            dtype=robot.dtype_name, device=robot.device, seed=42
        )
        tau_vec_s = robot._to_numpy(ref_bot.static_gravity_torque())[0].astype(np.float64)
        tau_ref_s = _naive_gravity_torque(ref_bot, limb_idx=0)
        rel_denom = max(1.0, float(np.max(np.abs(tau_ref_s))))
        tau_err = float(np.max(np.abs(tau_vec_s - tau_ref_s))) / rel_denom
        p5 = (tau_err < 1e-4) and math.isfinite(tau_max)
        all_passed &= p5
        print(f"[{'PASS' if p5 else 'FAIL'}] 5. Static gravity torque (full {robot.num_joints:,} joints max |tau| = "
              f"{tau_max:.2f} N*m; O(D^2) ref check on small: max_rel_err = {tau_err:.3e} < 1e-4)")

    print(f"Peak RSS: {get_peak_rss_mb():.1f} MiB | Overall: {'ALL CHECKS PASSED' if all_passed else 'FAILED'}")
    return all_passed


def run_benchmark(robot: HyperArticulatedRobot) -> None:
    """Measure exact FK, IK step, and static gravity torque wall-clock times and peak RSS."""
    info = robot.info_dict()
    print(f"=== BENCHMARK: preset={info['preset']}, topology={info['topology']}, "
          f"joints={info['total_joints']:,}, dofs={info['total_dofs']:,} "
          f"({info['dtype']}, {info['device']}) ===")

    # Warmup FK
    fk = robot.forward_kinematics()
    robot._sync()

    # Benchmark FK (3 runs for 10m, 5 runs for smaller)
    n_fk = 3 if robot.num_joints >= 5_000_000 else 5
    fk_times = []
    for _ in range(n_fk):
        robot._sync()
        t0 = time.perf_counter()
        fk = robot.forward_kinematics()
        robot._sync()
        fk_times.append((time.perf_counter() - t0) * 1000.0)
    fk_ms = float(np.median(fk_times))
    fk_jps = robot.num_joints / (fk_ms / 1000.0)

    # Benchmark Static Gravity Torque
    n_grav = 3 if robot.num_joints >= 5_000_000 else 5
    grav_times = []
    for _ in range(n_grav):
        robot._sync()
        t0 = time.perf_counter()
        tau = robot.static_gravity_torque(fk=fk)
        robot._sync()
        grav_times.append((time.perf_counter() - t0) * 1000.0)
    grav_ms = float(np.median(grav_times))
    del tau

    # Benchmark IK (all limbs simultaneous for tree, or single chain)
    bases = robot._to_numpy(robot.p_base).astype(np.float64)
    tips = robot._to_numpy(fk["p_tip"]).astype(np.float64)
    del fk
    v = tips - bases
    vn = np.maximum(1e-6, np.linalg.norm(v, axis=-1, keepdims=True))
    v_hat = v / vn
    up = np.zeros_like(v_hat)
    up[:, 2] = 1.0
    tang = np.cross(v_hat, up)
    tn = np.linalg.norm(tang, axis=-1, keepdims=True)
    mask = (tn[:, 0] < 1e-4)
    if np.any(mask):
        tang[mask] = np.array([1.0, 0.0, 0.0])
        tn = np.linalg.norm(tang, axis=-1, keepdims=True)
    tang /= tn
    targets = bases + (0.60 * robot.limb_reach) * v_hat + (0.25 * robot.limb_reach) * tang

    ik_steps = 5 if robot.num_joints >= 5_000_000 else 10
    ik_res = robot.solve_ik(targets, limb="all", steps=ik_steps, lr=1.0, tol=1e-6)

    rss_mb = get_peak_rss_mb()
    print(f"  FK (all {robot.num_joints:,} joints):       {fk_ms:8.2f} ms  ({fk_jps / 1e6:.2f}M joints/s)")
    print(f"  Gravity torque (all joints):  {grav_ms:8.2f} ms")
    print(f"  IK DLS step (all limbs):      {ik_res['ms_per_step']:8.2f} ms/step "
          f"({ik_res['steps_run']} steps: {ik_res['initial_max_error_m']:.3f} m -> {ik_res['final_max_error_m']:.3e} m)")
    print(f"  Peak RSS memory:              {rss_mb:8.1f} MiB")


def export_pose(robot: HyperArticulatedRobot, path: str) -> None:
    fk = robot.forward_kinematics()
    tau = robot.static_gravity_torque(fk=fk)
    np.savez_compressed(
        path,
        angles=robot._to_numpy(robot.angles),
        p_joint=robot._to_numpy(fk["p_joint"]),
        p_end=robot._to_numpy(fk["p_end"]),
        q_out=robot._to_numpy(fk["q_out"]),
        p_tip=robot._to_numpy(fk["p_tip"]),
        gravity_torque=robot._to_numpy(tau),
        link_lengths=robot._to_numpy(robot.link_lengths),
        link_masses=robot._to_numpy(robot.link_masses),
        preset=np.array(robot.preset),
        topology=np.array(robot.topology),
        dof_per_joint=np.array(robot.dof_per_joint),
    )
    size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
    print(f"Exported pose ({robot.num_joints:,} joints, {robot.total_dofs:,} DOFs) to {path} ({size_mb:.2f} MiB)")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Max-DOF 3D Robot Kinematics, Inverse Kinematics & Statics Engine (1K to 10M+ joints)."
    )
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="1m",
                        help="Robot scale preset (default: 1m = 1,048,576 joints)")
    parser.add_argument("--topology", choices=["tree", "chain"], default="tree",
                        help="tree = multi-limb chassis; chain = single unbroken serial arm (default: tree)")
    parser.add_argument("--dof-per-joint", type=int, choices=[1, 2, 3], default=1,
                        help="DOFs per articulated joint: 1=revolute, 2=universal, 3=spherical (default: 1)")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32",
                        help="Floating point precision (default: float32)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Compute device (default: auto)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for initial pose")

    parser.add_argument("--info", action="store_true", help="Print robot architecture and specs")
    parser.add_argument("--verify", action="store_true", help="Run all 5 strict verification checks")
    parser.add_argument("--benchmark", action="store_true", help="Run FK, IK, and gravity torque benchmarks")
    parser.add_argument("--ik", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Solve inverse kinematics to reach 3D target (X, Y, Z) in meters")
    parser.add_argument("--limb", type=str, default="0",
                        help="Limb index for --ik (e.g. 0) or 'all' for simultaneous multi-limb IK (default: 0)")
    parser.add_argument("--steps", type=int, default=40, help="Max IK iterations (default: 40)")
    parser.add_argument("--lr", type=float, default=1.0, help="IK step size multiplier (default: 1.0)")
    parser.add_argument("--export-pose", type=str, metavar="FILE.npz",
                        help="Export full 3D pose and gravity torques to compressed .npz file")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    robot = HyperArticulatedRobot(
        preset=args.preset,
        topology=args.topology,
        dof_per_joint=args.dof_per_joint,
        dtype=args.dtype,
        device=args.device,
        seed=args.seed,
    )

    did_action = False

    if args.info or not (args.verify or args.benchmark or args.ik or args.export_pose):
        info = robot.info_dict()
        print("Max-DOF 3D Robot Configuration")
        print(f"  Preset:          {info['preset']}")
        print(f"  Topology:        {info['topology']} ({info['num_limbs']:,} limbs x {info['joints_per_limb']:,} joints/limb)")
        print(f"  Total joints:    {info['total_joints']:,}")
        print(f"  DOF per joint:   {info['dof_per_joint']} ({'revolute' if info['dof_per_joint']==1 else 'universal' if info['dof_per_joint']==2 else '3-axis spherical'})")
        print(f"  Total DOFs:      {info['total_dofs']:,}")
        print(f"  Link length:     {info['link_length_m']:.6f} m  (limb reach: {info['limb_reach_m']:.3f} m)")
        print(f"  Joint limits:    +/-{math.degrees(info['joint_limit_rad']):.1f} deg (+/-{info['joint_limit_rad']:.4f} rad)")
        print(f"  Total mass:      {info['total_mass_kg']:,.1f} kg")
        print(f"  Backend:         {info['device']} ({info['dtype']}, est. state {info['est_state_mb']:.1f} MiB)")
        did_action = True

    if args.verify:
        ok = run_verification(robot)
        did_action = True
        if not ok:
            return 1

    if args.ik is not None:
        target = np.array(args.ik, dtype=robot.np_dtype)
        res = robot.solve_ik(target, limb=args.limb, steps=args.steps, lr=args.lr)
        print(f"=== IK RESULT: preset={robot.preset}, limb={res['limb']} ({res['limbs_solved']:,} limb(s)) ===")
        print(f"  Target (m):      ({args.ik[0]:.4f}, {args.ik[1]:.4f}, {args.ik[2]:.4f})")
        if res["limbs_solved"] == 1:
            t = res["final_tip"][0]
            print(f"  Achieved tip:    ({t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f})")
        print(f"  Error (max):     {res['initial_max_error_m']:.4f} m -> {res['final_max_error_m']:.3e} m")
        print(f"  Steps:           {res['steps_run']} ({res['elapsed_ms']:.2f} ms total, {res['ms_per_step']:.2f} ms/step)")
        print(f"  Limit violations:{res['limit_violations']}")
        did_action = True

    if args.benchmark:
        run_benchmark(robot)
        did_action = True

    if args.export_pose:
        export_pose(robot, args.export_pose)
        did_action = True

    return 0 if did_action else 0


if __name__ == "__main__":
    raise SystemExit(main())
