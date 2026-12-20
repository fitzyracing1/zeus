"""
zeus_kinematics.api - clean library API over Zeus's verified vectorized math.

Each joint is a 1-DOF revolute joint about an arbitrary local unit axis, followed
by a rigid link of the given length along local +Z. Arbitrary robots (7-DOF arms,
continuum/snake arms, multi-limb trees) are expressed with custom link lengths,
axes, masses, asymmetric joint limits and base positions.

Math reused from ``robot.py`` (verified there): the O(log D) Hillis-Steele SE(3)
prefix-scan FK and quaternion helpers. The Jacobian, Damped Least Squares IK and
O(D) suffix-sum gravity torque follow the same formulas, generalized to arbitrary
axes and asymmetric joint limits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

import robot as _zr
from robot import _se3_prefix_scan, quat_mul, quat_rotate, quat_rotate_z, resolve_device

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

_AXIS_NAMES = {"x": 0, "y": 1, "z": 2}


@dataclass
class FKResult:
    """Forward-kinematics result.

    ``positions`` = joint pivot positions, ``orientations`` = link orientations as
    (w, x, y, z) quaternions, ``tip_positions`` = end-effector position(s),
    ``link_end_positions`` = distal end of each link.
    Chain: (N, 3), (N, 4), (3,).  Tree: (B, D, 3), (B, D, 4), (B, 3).
    """

    positions: np.ndarray
    orientations: np.ndarray
    tip_positions: np.ndarray
    link_end_positions: Optional[np.ndarray] = None


@dataclass
class IKResult:
    angles: np.ndarray
    final_error: float
    initial_error: float
    steps: int
    converged: bool
    max_limit_violation: float
    tip_positions: Optional[np.ndarray] = None
    per_target_error: Optional[np.ndarray] = None


def _axes_array(axes: Any, depth: int) -> np.ndarray:
    if axes is None:
        out = np.zeros((depth, 3), dtype=np.float64)
        idx = np.arange(depth)
        out[idx, idx & 1] = 1.0  # alternate X / Y, same as robot.py 1-DOF mode
        return out
    if isinstance(axes, str):
        axes = list(axes)
    if isinstance(axes, (list, tuple)) and len(axes) and isinstance(axes[0], str):
        arr = np.zeros((len(axes), 3), dtype=np.float64)
        for i, a in enumerate(axes):
            arr[i, _AXIS_NAMES[a.lower()]] = 1.0
    else:
        arr = np.asarray(axes, dtype=np.float64)
        if arr.ndim == 1 and arr.dtype.kind in "iu":
            out = np.zeros((arr.shape[0], 3))
            out[np.arange(arr.shape[0]), arr] = 1.0
            arr = out
        elif arr.ndim == 1 and arr.shape[0] == 3:
            arr = np.broadcast_to(arr, (depth, 3)).copy()
    if arr.shape != (depth, 3):
        raise ValueError(f"axes must have shape ({depth}, 3), got {arr.shape}")
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(n < 1e-12):
        raise ValueError("axes must be non-zero vectors")
    return arr / n


def _limits_array(joint_limits: Any, shape: tuple) -> tuple:
    depth = shape[-1]
    if joint_limits is None:
        return np.full(shape, -math.pi / 2), np.full(shape, math.pi / 2)
    jl = np.asarray(joint_limits, dtype=np.float64)
    if jl.ndim == 0:
        v = abs(float(jl))
        lo, hi = np.full(shape, -v), np.full(shape, v)
    elif jl.shape == (2,):
        lo, hi = np.full(shape, jl[0]), np.full(shape, jl[1])
    elif jl.shape == (depth, 2):
        lo = np.broadcast_to(jl[:, 0], shape).copy()
        hi = np.broadcast_to(jl[:, 1], shape).copy()
    elif len(shape) == 2 and jl.shape == shape + (2,):
        lo, hi = jl[..., 0].copy(), jl[..., 1].copy()
    else:
        raise ValueError(f"joint_limits shape {jl.shape} not understood for robot shape {shape}")
    if np.any(lo > hi):
        raise ValueError("joint_limits lower bound exceeds upper bound")
    return lo, hi


class _Robot:
    _squeeze = False

    def __init__(
        self,
        link_lengths: Any,
        axes: Any = None,
        masses: Any = None,
        joint_limits: Any = None,
        base_positions: Any = None,
        device: str = "cpu",
        dtype: str = "float64",
    ) -> None:
        L = np.asarray(link_lengths, dtype=np.float64)
        if L.ndim == 1:
            L2 = L[None, :]
        elif L.ndim == 2:
            L2 = L
        else:
            raise ValueError("link_lengths must be 1-D (shared) or 2-D (per limb)")
        if np.any(L2 < 0):
            raise ValueError("link lengths must be non-negative")
        self.num_limbs, self.depth = int(L2.shape[0]), int(L2.shape[1])
        if self.depth < 1:
            raise ValueError("need at least one link")
        self.num_joints = self.num_limbs * self.depth
        self.device = resolve_device(device)
        self.use_torch = self.device == "cuda"
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'")
        self.np_dtype = np.float32 if dtype == "float32" else np.float64
        self.dtype = dtype

        A = _axes_array(axes, self.depth)  # (D, 3)
        if masses is None:
            M = np.ones_like(L2)
        else:
            M = np.asarray(masses, dtype=np.float64)
            M = np.broadcast_to(M[None, :] if M.ndim == 1 else M, L2.shape).astype(np.float64).copy()
            if np.any(M < 0):
                raise ValueError("masses must be non-negative")
        lo, hi = _limits_array(joint_limits, (self.num_limbs, self.depth))

        if base_positions is None:
            P = np.zeros((self.num_limbs, 3))
        else:
            P = np.asarray(base_positions, dtype=np.float64).reshape(-1, 3)
            if P.shape[0] == 1 and self.num_limbs > 1:
                P = np.broadcast_to(P, (self.num_limbs, 3)).copy()
            if P.shape[0] != self.num_limbs:
                raise ValueError("base_positions must have one (x, y, z) per limb")
        Q = np.zeros((self.num_limbs, 4))
        Q[:, 0] = 1.0

        self.link_lengths_np, self.axes_np, self.masses_np = L2, A, M
        self.lower_np, self.upper_np, self.base_positions_np = lo, hi, P
        self.angles = np.clip(np.zeros((self.num_limbs, self.depth)), lo, hi).astype(self.np_dtype)

        cast = lambda x: np.asarray(x, dtype=self.np_dtype)
        if self.use_torch:
            td = torch.float32 if dtype == "float32" else torch.float64
            t = lambda x: torch.as_tensor(cast(x), dtype=td, device="cuda")
            self.link_lengths, self.axes_t, self.masses = t(L2), t(A), t(M)
            self.lo, self.hi, self.p_base, self.q_base = t(lo), t(hi), t(P), t(Q)
            self.gravity = torch.tensor([0.0, 0.0, -9.81], dtype=td, device="cuda")
        else:
            self.link_lengths, self.axes_t, self.masses = cast(L2), cast(A), cast(M)
            self.lo, self.hi, self.p_base, self.q_base = cast(lo), cast(hi), cast(P), cast(Q)
            self.gravity = np.array([0.0, 0.0, -9.81], dtype=self.np_dtype)

    # -- helpers ------------------------------------------------------------
    def _np(self, x: Any) -> np.ndarray:
        if _zr._is_torch(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _dev(self, x: np.ndarray) -> Any:
        if self.use_torch:
            td = torch.float32 if self.dtype == "float32" else torch.float64
            return torch.as_tensor(np.asarray(x), dtype=td, device="cuda")
        return x

    def _angles_batch(self, angles: Any) -> np.ndarray:
        if angles is None:
            return self.angles.astype(self.np_dtype)
        a = np.asarray(angles, dtype=self.np_dtype)
        if a.ndim == 1:
            if a.shape[0] != self.depth:
                raise ValueError(f"angles must have {self.depth} entries, got {a.shape}")
            a = np.broadcast_to(a, (self.num_limbs, self.depth)).copy()
        if a.shape != (self.num_limbs, self.depth):
            raise ValueError(f"angles shape {a.shape} != {(self.num_limbs, self.depth)}")
        return a

    def _local_rotations(self, ang: Any) -> Any:
        half = 0.5 * ang
        if self.use_torch:
            c, s = torch.cos(half), torch.sin(half)
            return torch.cat((c[..., None], self.axes_t[None] * s[..., None]), dim=-1)
        c, s = np.cos(half), np.sin(half)
        return np.concatenate((c[..., None], self.axes_t[None] * s[..., None]), axis=-1)

    # -- core math ----------------------------------------------------------
    def _fk_raw(self, ang: Any) -> dict:
        B = ang.shape[0]
        q_loc = self._local_rotations(ang)
        t_loc = quat_rotate_z(q_loc, self.link_lengths[:B])
        q_scan, t_scan = _se3_prefix_scan(q_loc, t_loc)
        qb, pb = self.q_base[:B], self.p_base[:B]
        q_out = quat_mul(qb[:, None, :], q_scan, normalize=True)
        p_end = pb[:, None, :] + quat_rotate(qb[:, None, :], t_scan)
        if self.use_torch:
            q_in, p_joint = torch.empty_like(q_out), torch.empty_like(p_end)
        else:
            q_in, p_joint = np.empty_like(q_out), np.empty_like(p_end)
        q_in[:, 0, :] = qb
        p_joint[:, 0, :] = pb
        if self.depth > 1:
            q_in[:, 1:, :] = q_out[:, :-1, :]
            p_joint[:, 1:, :] = p_end[:, :-1, :]
        return {"q_in": q_in, "q_out": q_out, "p_joint": p_joint, "p_end": p_end, "p_tip": p_end[:, -1, :]}

    def _world_axes(self, q_in: Any) -> Any:
        shp = q_in.shape[:2] + (3,)
        if self.use_torch:
            a = self.axes_t[None].expand(shp)
        else:
            a = np.broadcast_to(self.axes_t[None], shp)
        return quat_rotate(q_in, a)

    def _jacobian(self, fk: dict) -> Any:
        axes = self._world_axes(fk["q_in"])
        r = fk["p_tip"][:, None, :] - fk["p_joint"]
        if self.use_torch:
            return torch.linalg.cross(axes, r, dim=-1)
        return np.cross(axes, r)

    def _out(self, x: np.ndarray) -> np.ndarray:
        return x[0] if self._squeeze else x

    # -- public -------------------------------------------------------------
    def forward_kinematics(self, angles: Any = None) -> FKResult:
        fk = self._fk_raw(self._dev(self._angles_batch(angles)))
        return FKResult(
            positions=self._out(self._np(fk["p_joint"])),
            orientations=self._out(self._np(fk["q_out"])),
            tip_positions=self._out(self._np(fk["p_tip"])),
            link_end_positions=self._out(self._np(fk["p_end"])),
        )

    fk = forward_kinematics

    def jacobian(self, angles: Any = None) -> np.ndarray:
        fk = self._fk_raw(self._dev(self._angles_batch(angles)))
        return self._out(self._np(self._jacobian(fk)))

    def gravity_torques(self, angles: Any = None) -> np.ndarray:
        """Static gravity torque (N*m) at every joint via O(D) suffix sums:
        tau_i = a_i . ((c_i - p_i) x m_i g), (c_i, m_i) = COM/mass distal to joint i."""
        ang = self._dev(self._angles_batch(angles))
        fk = self._fk_raw(ang)
        p_joint, p_end = fk["p_joint"], fk["p_end"]
        c_link = 0.5 * (p_joint + p_end)
        axes = self._world_axes(fk["q_in"])
        B = ang.shape[0]
        m = self.masses[:B]
        if self.use_torch:
            m_down = torch.flip(torch.cumsum(torch.flip(m, dims=(1,)), dim=1), dims=(1,))
            mc_down = torch.flip(torch.cumsum(torch.flip(c_link * m[:, :, None], dims=(1,)), dim=1), dims=(1,))
            lever = mc_down / m_down.clamp_min(1e-30)[:, :, None] - p_joint
            moment = torch.linalg.cross(lever, m_down[:, :, None] * self.gravity, dim=-1)
            tau = torch.sum(axes * moment, dim=-1)
        else:
            m_down = np.cumsum(m[:, ::-1], axis=1)[:, ::-1]
            mc_down = np.cumsum((c_link * m[:, :, None])[:, ::-1, :], axis=1)[:, ::-1, :]
            lever = mc_down / np.maximum(m_down, 1e-30)[:, :, None] - p_joint
            moment = np.cross(lever, m_down[:, :, None] * self.gravity)
            tau = np.sum(axes * moment, axis=-1)
        return self._out(self._np(tau))

    def solve_ik(
        self,
        target: Any,
        angles: Any = None,
        steps: int = 100,
        lr: float = 1.0,
        damping: float = 1e-2,
        tol: float = 1e-5,
        update_state: bool = True,
    ) -> IKResult:
        """Damped Least Squares IK with hard (possibly asymmetric) joint limits.

        ``target``: (3,) for a Chain; (3,) or (B, 3) for a Tree (one target per limb).
        Starts from ``angles`` if given, else from the robot's current angles.
        """
        tgt_np = np.asarray(target, dtype=self.np_dtype).reshape(-1, 3)
        if tgt_np.shape[0] == 1 and self.num_limbs > 1 and not self._squeeze:
            tgt_np = np.broadcast_to(tgt_np, (self.num_limbs, 3)).copy()
        if self._squeeze and tgt_np.shape[0] != 1:
            raise ValueError("Chain target must be (3,)")
        if tgt_np.shape[0] != self.num_limbs:
            raise ValueError(f"target must be (3,) or ({self.num_limbs}, 3)")
        tgt = self._dev(tgt_np)
        ang = self._dev(self._angles_batch(angles).copy())
        lo, hi = self.lo, self.hi
        if self.use_torch:
            eye3 = torch.eye(3, dtype=ang.dtype, device="cuda")[None]

            def clip(x):
                return torch.minimum(torch.maximum(x, lo), hi)
        else:
            eye3 = np.eye(3, dtype=self.np_dtype)[None]

            def clip(x):
                return np.clip(x, lo, hi)
        ang = clip(ang)

        fk = self._fk_raw(ang)
        err = tgt - fk["p_tip"]
        n = np.linalg.norm(self._np(err), axis=-1)
        initial = float(n.max())
        cur_max, cur_mean = initial, float(n.mean())
        lam = float(damping)
        used = 0
        max_bend = 1.5
        for step in range(steps):
            if cur_max <= tol:
                break
            used = step + 1
            J = self._jacobian(fk)
            if self.use_torch:
                A = torch.einsum("bdi,bdj->bij", J, J) + (lam * lam) * eye3
                y = torch.linalg.solve(A, err[..., None])[..., 0]
                d = lr * torch.einsum("bdi,bi->bd", J, y)
                bend = d.abs().sum(dim=1, keepdim=True).clamp_min(max_bend)
            else:
                A = np.matmul(J.swapaxes(1, 2), J) + (lam * lam) * eye3
                y = np.linalg.solve(A, err[..., None])
                d = lr * np.matmul(J, y)[..., 0]
                bend = np.maximum(np.abs(d).sum(axis=1, keepdims=True), max_bend)
            d = d * (max_bend / bend)
            cand = clip(ang + d)
            fk_c = self._fk_raw(cand)
            err_c = tgt - fk_c["p_tip"]
            nc = np.linalg.norm(self._np(err_c), axis=-1)
            if float(nc.mean()) < cur_mean:
                ang, fk, err = cand, fk_c, err_c
                cur_max, cur_mean = float(nc.max()), float(nc.mean())
                lam = max(1e-6, lam * 0.5)
            else:
                lam = min(1e4, lam * 4.0)

        a_np = self._np(ang).astype(np.float64)
        viol = float(max(0.0, np.max(self.lower_np - a_np), np.max(a_np - self.upper_np)))
        if update_state:
            self.angles[:] = self._np(ang)
        tips = self._np(fk["p_tip"])
        per = np.linalg.norm(tgt_np.astype(np.float64) - tips.astype(np.float64), axis=-1)
        return IKResult(
            angles=a_np[0] if self._squeeze else a_np,
            final_error=cur_max,
            initial_error=initial,
            steps=used,
            converged=bool(cur_max <= tol),
            max_limit_violation=viol,
            tip_positions=tips[0] if self._squeeze else tips,
            per_target_error=per,
        )

    ik = solve_ik


class Chain(_Robot):
    """Single serial chain of revolute joints (e.g. a 7-DOF arm or a continuum snake)."""

    _squeeze = True

    def __init__(
        self,
        link_lengths: Sequence[float],
        axes: Any = None,
        masses: Any = None,
        joint_limits: Any = None,
        base_pos: Any = None,
        device: str = "cpu",
        dtype: str = "float64",
    ) -> None:
        L = np.asarray(link_lengths, dtype=np.float64)
        if L.ndim != 1:
            raise ValueError("Chain link_lengths must be 1-D")
        super().__init__(L, axes, masses, joint_limits, base_pos, device, dtype)


    def solve_pose_ik(self, target_pos: Any, target_quat: Any, q0: Any = None, **kw: Any) -> Any:
        """6-DOF pose IK (position + (w, x, y, z) quaternion orientation) for a single Chain."""
        from .urdf import solve_pose_ik as _solve_pose_ik
        return _solve_pose_ik(self, target_pos, target_quat, q0=q0, **kw)

class Tree(_Robot):
    """Batched multi-limb robot: ``[num_limbs, depth]`` independent serial limbs."""

    def __init__(
        self,
        link_lengths: Any,
        axes: Any = None,
        masses: Any = None,
        joint_limits: Any = None,
        base_positions: Any = None,
        device: str = "cpu",
        dtype: str = "float64",
        num_limbs: Optional[int] = None,
    ) -> None:
        L = np.asarray(link_lengths, dtype=np.float64)
        if L.ndim == 1:
            if not num_limbs:
                raise ValueError("Tree needs 2-D link_lengths, or num_limbs with 1-D link_lengths")
            L = np.broadcast_to(L, (int(num_limbs), L.shape[0])).copy()
        super().__init__(L, axes, masses, joint_limits, base_positions, device, dtype)


def _coerce(robot: Any) -> _Robot:
    if isinstance(robot, _Robot):
        return robot
    raise TypeError("expected a zeus_kinematics.Chain or Tree")


def forward_kinematics(robot: Any, angles: Any = None, **kw: Any) -> FKResult:
    """FK of a Chain/Tree. Also accepts raw link lengths: ``forward_kinematics([0.1]*7, angles)``."""
    if not isinstance(robot, _Robot):
        robot = Chain(robot, **kw)
    return robot.forward_kinematics(angles)


def solve_ik(robot: Any, target: Any, angles: Any = None, **kw: Any) -> IKResult:
    return _coerce(robot).solve_ik(target, angles, **kw)


def gravity_torques(robot: Any, angles: Any = None) -> np.ndarray:
    return _coerce(robot).gravity_torques(angles)

