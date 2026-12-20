"""
zeus_kinematics.urdf - pure-Python URDF chain loader, exact SE(3) FK, 6xN geometric
Jacobian and 6-DOF pose IK (position + orientation) with hard joint limits.

Only the Python standard library (xml.etree.ElementTree) and NumPy are used.
Quaternions are (w, x, y, z) throughout the Zeus library; ROS messages use
(x, y, z, w) and are converted at the MoveIt 2 bridge boundary.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

MOVABLE_TYPES = ("revolute", "continuous", "prismatic")
SUPPORTED_TYPES = MOVABLE_TYPES + ("fixed",)


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------
def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def axis_angle_to_matrix(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Batched Rodrigues rotation. angle: (B,), returns (B, 3, 3)."""
    a = np.asarray(axis, dtype=np.float64)
    th = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(th), np.sin(th)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3)[None] + s[:, None, None] * K[None] + (1.0 - c)[:, None, None] * (K @ K)[None]


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (..., 3, 3) -> unit quaternion (..., 4) (w, x, y, z), w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    flat = R.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4))
    for i, m in enumerate(flat):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0:
            s = math.sqrt(tr + 1.0) * 2.0
            q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        out[i] = q
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    out[out[:, 0] < 0] *= -1.0
    return out.reshape(R.shape[:-2] + (4,))


def quat_to_matrix(q: Any) -> np.ndarray:
    """Quaternion (..., 4) (w, x, y, z) -> rotation matrix (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def orientation_error(target_q: np.ndarray, current_q: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking current orientation to target (..., 3)."""
    tq = np.asarray(target_q, dtype=np.float64)
    cq = np.asarray(current_q, dtype=np.float64)
    flip = np.array([1.0, -1.0, -1.0, -1.0])
    tq = tq / np.linalg.norm(tq, axis=-1, keepdims=True)
    conj = (cq / np.linalg.norm(cq, axis=-1, keepdims=True)) * flip
    e = _quat_mul(tq, conj)
    e = np.where(e[..., :1] < 0, -e, e)  # shortest path
    v = e[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(s, e[..., :1])
    scale = np.where(s > 1e-12, ang / np.maximum(s, 1e-300), 2.0)
    return v * scale


def quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    d = np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(d)


# ---------------------------------------------------------------------------
# URDF parsing
# ---------------------------------------------------------------------------
@dataclass
class URDFJoint:
    name: str
    type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float

    @property
    def origin_matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = rpy_to_matrix(*self.origin_rpy)
        T[:3, 3] = self.origin_xyz
        return T

    @property
    def movable(self) -> bool:
        return self.type in MOVABLE_TYPES


def _floats(text: Optional[str], default: Sequence[float]) -> np.ndarray:
    if text is None or not text.strip():
        return np.asarray(default, dtype=np.float64)
    vals = [float(v) for v in text.split()]
    if len(vals) != 3:
        raise ValueError(f"expected 3 numbers, got {text!r}")
    return np.asarray(vals, dtype=np.float64)


def _is_xml(source: Any) -> bool:
    return isinstance(source, str) and "<" in source


def parse_urdf(source: Union[str, os.PathLike]):
    """Parse a URDF file path or XML string.

    Returns (robot_name, joints_by_child_link, children_by_parent_link, all_link_names).
    """
    if isinstance(source, os.PathLike):
        source = os.fspath(source)
    root = ET.fromstring(source) if _is_xml(source) else ET.parse(source).getroot()
    if root.tag != "robot":
        raise ValueError(f"URDF root element must be <robot>, got <{root.tag}>")
    by_child: Dict[str, URDFJoint] = {}
    children: Dict[str, List[str]] = {}
    links = {le.get("name", "") for le in root.findall("link")}
    for je in root.findall("joint"):
        name = je.get("name", "")
        jtype = je.get("type", "")
        pe, ce = je.find("parent"), je.find("child")
        if pe is None or ce is None:
            raise ValueError(f"joint {name!r} is missing <parent> or <child>")
        parent, child = pe.get("link", ""), ce.get("link", "")
        oe = je.find("origin")
        xyz = _floats(oe.get("xyz") if oe is not None else None, (0, 0, 0))
        rpy = _floats(oe.get("rpy") if oe is not None else None, (0, 0, 0))
        ae = je.find("axis")
        axis = _floats(ae.get("xyz") if ae is not None else None, (1, 0, 0))  # URDF default axis is +X
        n = float(np.linalg.norm(axis))
        if n < 1e-12:
            raise ValueError(f"joint {name!r} has a zero axis")
        axis = axis / n
        le = je.find("limit")
        if jtype == "continuous":
            lo, hi = -np.inf, np.inf
        elif jtype in ("revolute", "prismatic") and le is not None:
            lo = float(le.get("lower", "0"))
            hi = float(le.get("upper", "0"))
        elif jtype == "revolute":
            lo, hi = -math.pi, math.pi
        else:
            lo, hi = 0.0, 0.0
        if lo > hi:
            raise ValueError(f"joint {name!r}: lower limit {lo} > upper limit {hi}")
        if child in by_child:
            raise ValueError(f"link {child!r} has more than one parent joint")
        by_child[child] = URDFJoint(name, jtype, parent, child, xyz, rpy, axis, lo, hi)
        children.setdefault(parent, []).append(child)
        links.update((parent, child))
    return root.get("name", ""), by_child, children, links


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class URDFKinematicsResult:
    tip_position: np.ndarray          # (3,) or (B, 3)
    tip_quaternion: np.ndarray        # (4,) or (B, 4), (w, x, y, z)
    tip_rotation: np.ndarray          # (3, 3) or (B, 3, 3)
    joint_positions: np.ndarray       # actuated joint origins (N, 3) or (B, N, 3)
    joint_axes: np.ndarray            # actuated joint world axes (N, 3) or (B, N, 3)
    link_transforms: Dict[str, np.ndarray] = field(default_factory=dict)  # base_link -> link


@dataclass
class PoseIKResult:
    angles: np.ndarray                        # (N,) or (B, N)
    position_error: float                     # max over batch, metres
    orientation_error: float                  # max over batch, radians
    initial_position_error: float
    initial_orientation_error: float
    steps: int
    converged: bool
    max_limit_violation: float
    tip_position: Optional[np.ndarray] = None
    tip_quaternion: Optional[np.ndarray] = None
    per_target_position_error: Optional[np.ndarray] = None
    per_target_orientation_error: Optional[np.ndarray] = None
    converged_per_target: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Chain
# ---------------------------------------------------------------------------
class URDFChain:
    """Serial kinematic chain extracted from a URDF between base_link and tip_link.

    Joint configuration q has one entry per movable joint (revolute, continuous,
    prismatic) along the path, in base-to-tip order; fixed joints add constant offsets.
    Accepts single (N,) or batched (B, N) configurations.
    """

    def __init__(self, joints: List[URDFJoint], base_link: str, tip_link: str, robot_name: str = "") -> None:
        self.path_joints = list(joints)
        self.base_link, self.tip_link, self.robot_name = base_link, tip_link, robot_name
        self.joints = [j for j in self.path_joints if j.movable]
        self.joint_names = [j.name for j in self.joints]
        self.joint_types = [j.type for j in self.joints]
        self.dof = len(self.joints)
        self.lower = np.array([j.lower for j in self.joints], dtype=np.float64)
        self.upper = np.array([j.upper for j in self.joints], dtype=np.float64)
        self.angles = np.clip(np.zeros(self.dof), self.lower, self.upper)

    def _prep(self, q: Any):
        if q is None:
            return self.angles[None].copy(), True
        a = np.asarray(q, dtype=np.float64)
        single = a.ndim == 1
        if single:
            a = a[None]
        if a.ndim != 2 or a.shape[1] != self.dof:
            raise ValueError(f"joint configuration must have shape ({self.dof},) or (B, {self.dof}), got {np.shape(q)}")
        return a, single

    def random_config(self, batch: Optional[int] = None, rng: Any = None, margin: float = 0.0) -> np.ndarray:
        rng = np.random.default_rng(rng)
        lo = np.where(np.isfinite(self.lower), self.lower, -math.pi)
        hi = np.where(np.isfinite(self.upper), self.upper, math.pi)
        m = np.minimum(margin, 0.25 * (hi - lo))
        shape = (self.dof,) if batch is None else (batch, self.dof)
        return rng.uniform(lo + m, hi - m, size=shape)

    def _fk_batch(self, q: np.ndarray, want_links: bool = False) -> dict:
        B = q.shape[0]
        T = np.broadcast_to(np.eye(4), (B, 4, 4)).copy()
        jp, ja = [], []
        links: Dict[str, np.ndarray] = {self.base_link: T.copy()}
        k = 0
        for j in self.path_joints:
            T = T @ j.origin_matrix  # joint frame, before joint motion
            if j.movable:
                jp.append(T[:, :3, 3].copy())
                ja.append(T[:, :3, :3] @ j.axis)
                M = np.broadcast_to(np.eye(4), (B, 4, 4)).copy()
                if j.type == "prismatic":
                    M[:, :3, 3] = q[:, k, None] * j.axis[None]
                else:
                    M[:, :3, :3] = axis_angle_to_matrix(j.axis, q[:, k])
                T = T @ M
                k += 1
            if want_links:
                links[j.child] = T.copy()
        R = T[:, :3, :3]
        return {
            "p": T[:, :3, 3].copy(),
            "R": R.copy(),
            "quat": matrix_to_quat(R),
            "jp": np.stack(jp, axis=1) if jp else np.zeros((B, 0, 3)),
            "ja": np.stack(ja, axis=1) if ja else np.zeros((B, 0, 3)),
            "links": links,
        }

    def forward_kinematics(self, q: Any = None) -> URDFKinematicsResult:
        a, single = self._prep(q)
        fk = self._fk_batch(a, want_links=True)
        sq = (lambda x: x[0]) if single else (lambda x: x)
        return URDFKinematicsResult(
            tip_position=sq(fk["p"]),
            tip_quaternion=sq(fk["quat"]),
            tip_rotation=sq(fk["R"]),
            joint_positions=sq(fk["jp"]),
            joint_axes=sq(fk["ja"]),
            link_transforms={k: sq(v) for k, v in fk["links"].items()},
        )

    fk = forward_kinematics

    def _jac_batch(self, fk: dict) -> np.ndarray:
        B = fk["p"].shape[0]
        J = np.zeros((B, 6, self.dof))
        r = fk["p"][:, None, :] - fk["jp"]
        for k, t in enumerate(self.joint_types):
            if t == "prismatic":
                J[:, :3, k] = fk["ja"][:, k, :]
            else:
                J[:, :3, k] = np.cross(fk["ja"][:, k, :], r[:, k, :])
                J[:, 3:, k] = fk["ja"][:, k, :]
        return J

    def jacobian(self, q: Any = None) -> np.ndarray:
        """Exact 6xN geometric Jacobian [J_pos; J_rot] expressed in the base frame."""
        a, single = self._prep(q)
        J = self._jac_batch(self._fk_batch(a))
        return J[0] if single else J

    def max_limit_violation(self, q: Any) -> float:
        a = np.asarray(q, dtype=np.float64)
        return float(max(0.0, np.max(self.lower - a), np.max(a - self.upper)))

    def solve_pose_ik(self, target_pos: Any, target_quat: Any, q0: Any = None, **kw: Any) -> PoseIKResult:
        return solve_pose_ik(self, target_pos, target_quat, q0=q0, **kw)

    def __repr__(self) -> str:
        return f"URDFChain({self.base_link!r} -> {self.tip_link!r}, dof={self.dof}, joints={self.joint_names})"


def load_urdf(source: Union[str, os.PathLike], base_link: Optional[str] = None,
              tip_link: Optional[str] = None) -> URDFChain:
    """Load a URDF (file path or XML string) and return the chain base_link -> tip_link.

    Defaults: base_link = the root link, tip_link = the single leaf link (if unique).
    """
    name, by_child, children, all_links = parse_urdf(source)
    if base_link is None:
        roots = sorted(l for l in all_links if l not in by_child)
        if len(roots) != 1:
            raise ValueError(f"could not determine a unique root link (roots: {roots}); pass base_link")
        base_link = roots[0]
    if tip_link is None:
        leaves = sorted(l for l in all_links if l not in children)
        if len(leaves) != 1:
            raise ValueError(f"could not determine a unique tip link (leaves: {leaves}); pass tip_link")
        tip_link = leaves[0]
    if base_link not in all_links:
        raise ValueError(f"base_link {base_link!r} not found in URDF")
    if tip_link not in all_links:
        raise ValueError(f"tip_link {tip_link!r} not found in URDF")
    path: List[URDFJoint] = []
    link = tip_link
    while link != base_link:
        j = by_child.get(link)
        if j is None:
            raise ValueError(f"tip_link {tip_link!r} is not a descendant of base_link {base_link!r}")
        if j.type not in SUPPORTED_TYPES:
            raise ValueError(f"joint {j.name!r} has unsupported type {j.type!r}")
        path.append(j)
        link = j.parent
    path.reverse()
    return URDFChain(path, base_link, tip_link, name)


# ---------------------------------------------------------------------------
# Adapter: the existing Chain (link-length model) also gets 6-DOF pose IK
# ---------------------------------------------------------------------------
class _ChainPoseAdapter:
    """Wraps zeus_kinematics.Chain as a revolute-only chain with tip orientation."""

    def __init__(self, chain: Any) -> None:
        if getattr(chain, "num_limbs", 1) != 1:
            raise ValueError("pose IK on Chain requires a single chain (num_limbs == 1)")
        self.chain = chain
        self.dof = int(chain.depth)
        self.joint_types = ["revolute"] * self.dof
        self.lower = np.asarray(chain.lower_np, dtype=np.float64).reshape(-1)[: self.dof]
        self.upper = np.asarray(chain.upper_np, dtype=np.float64).reshape(-1)[: self.dof]
        self.angles = np.asarray(chain.angles, dtype=np.float64).reshape(-1)[: self.dof].copy()
        self.joint_names = [f"joint_{i}" for i in range(self.dof)]

    def _fk_batch(self, q: np.ndarray, want_links: bool = False) -> dict:
        c = self.chain
        B = q.shape[0]
        ang = np.broadcast_to(q, (B, c.depth)).astype(c.np_dtype)
        if c.num_limbs != B:  # engine arrays are sized for num_limbs; recompute with matching batch
            raw = _fk_chain_batch(c, ang)
        else:
            raw = c._fk_raw(c._dev(ang.copy()))
        p_tip = c._np(raw["p_tip"]).astype(np.float64)
        q_tip = c._np(raw["q_out"][:, -1, :]).astype(np.float64)
        q_tip = q_tip / np.linalg.norm(q_tip, axis=-1, keepdims=True)
        pj = c._np(raw["p_joint"]).astype(np.float64)
        ax = c._np(c._world_axes(raw["q_in"])).astype(np.float64)
        return {"p": p_tip, "quat": q_tip, "R": quat_to_matrix(q_tip), "jp": pj, "ja": ax, "links": {}}

    def _jac_batch(self, fk: dict) -> np.ndarray:
        B = fk["p"].shape[0]
        J = np.zeros((B, 6, self.dof))
        r = fk["p"][:, None, :] - fk["jp"]
        J[:, :3, :] = np.cross(fk["ja"], r).swapaxes(1, 2)
        J[:, 3:, :] = fk["ja"].swapaxes(1, 2)
        return J

    def jacobian(self, q: Any = None) -> np.ndarray:
        a = self.angles if q is None else np.asarray(q, dtype=np.float64)
        single = a.ndim == 1
        J = self._jac_batch(self._fk_batch(a[None] if single else a))
        return J[0] if single else J

    def max_limit_violation(self, q: Any) -> float:
        a = np.asarray(q, dtype=np.float64)
        return float(max(0.0, np.max(self.lower - a), np.max(a - self.upper)))

    def random_config(self, batch: Optional[int] = None, rng: Any = None, margin: float = 0.0) -> np.ndarray:
        rng = np.random.default_rng(rng)
        m = np.minimum(margin, 0.25 * (self.upper - self.lower))
        shape = (self.dof,) if batch is None else (batch, self.dof)
        return rng.uniform(self.lower + m, self.upper - m, size=shape)


def _fk_chain_batch(c: Any, ang: np.ndarray) -> dict:
    """Run Chain FK for an arbitrary batch by temporarily building per-row views."""
    from robot import _se3_prefix_scan, quat_mul, quat_rotate, quat_rotate_z
    B = ang.shape[0]
    if c.use_torch:
        ang_d = c._dev(ang)
    else:
        ang_d = ang
    half = 0.5 * ang_d
    if c.use_torch:
        import torch
        q_loc = torch.cat((torch.cos(half)[..., None], c.axes_t[None] * torch.sin(half)[..., None]), dim=-1)
    else:
        q_loc = np.concatenate((np.cos(half)[..., None], c.axes_t[None] * np.sin(half)[..., None]), axis=-1)
    L = np.broadcast_to(c._np(c.link_lengths)[:1], (B, c.depth)).astype(c.np_dtype)
    t_loc = quat_rotate_z(q_loc, c._dev(L) if c.use_torch else L)
    q_scan, t_scan = _se3_prefix_scan(q_loc, t_loc)
    qb = c.q_base[:1]
    pb = c.p_base[:1]
    if c.use_torch:
        qb = qb.expand(B, 4); pb = pb.expand(B, 3)
    else:
        qb = np.broadcast_to(qb, (B, 4)); pb = np.broadcast_to(pb, (B, 3))
    q_out = quat_mul(qb[:, None, :], q_scan, normalize=True)
    p_end = pb[:, None, :] + quat_rotate(qb[:, None, :], t_scan)
    if c.use_torch:
        import torch
        q_in, p_joint = torch.empty_like(q_out), torch.empty_like(p_end)
    else:
        q_in, p_joint = np.empty_like(q_out), np.empty_like(p_end)
    q_in[:, 0, :] = qb
    p_joint[:, 0, :] = pb
    if c.depth > 1:
        q_in[:, 1:, :] = q_out[:, :-1, :]
        p_joint[:, 1:, :] = p_end[:, :-1, :]
    return {"q_in": q_in, "q_out": q_out, "p_joint": p_joint, "p_end": p_end, "p_tip": p_end[:, -1, :]}


def as_pose_chain(robot: Any) -> Any:
    if isinstance(robot, (URDFChain, _ChainPoseAdapter)):
        return robot
    if hasattr(robot, "_fk_raw") and hasattr(robot, "depth"):
        return _ChainPoseAdapter(robot)
    raise TypeError("expected a URDFChain or zeus_kinematics.Chain")


# ---------------------------------------------------------------------------
# 6-DOF pose IK
# ---------------------------------------------------------------------------
def _errors(fk: dict, tp: np.ndarray, tq: np.ndarray):
    ep = tp - fk["p"]
    er = orientation_error(tq, fk["quat"])
    return ep, er, np.concatenate([ep, er], axis=-1)


def _solve_linear(H: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(H, rhs)[..., 0]
    except np.linalg.LinAlgError:  # fall back to a least-squares solve per system
        return np.stack([np.linalg.lstsq(H[i], rhs[i], rcond=None)[0][:, 0] for i in range(H.shape[0])])


def _lm_multi(ch: Any, Q: np.ndarray, tp: np.ndarray, tq: np.ndarray, steps: int, damping: float,
              pos_tol: float, rot_tol: float, ow: float, stall_patience: int = 12):
    """Vectorized Levenberg-Marquardt damped least squares over S seeds x B targets.

    Q: (S, B, N). Each (seed, target) system adapts its own damping; systems that stop
    improving for stall_patience iterations (local minima) are frozen early.
    Returns (q (S, B, N), iterations).
    """
    S, B, N = Q.shape
    lo = np.where(np.isfinite(ch.lower), ch.lower, -np.inf)
    hi = np.where(np.isfinite(ch.upper), ch.upper, np.inf)
    q = np.clip(Q, lo, hi).reshape(S * B, N)
    TP = np.tile(tp, (S, 1))
    TQ = np.tile(tq, (S, 1))
    w = np.array([1.0, 1.0, 1.0, ow, ow, ow])
    fk = ch._fk_batch(q)
    ep, er, e = _errors(fk, TP, TQ)
    cost = np.sum((e * w) ** 2, axis=-1)
    best_cost = cost.copy()
    stall = np.zeros(q.shape[0], dtype=int)
    lam = np.full(q.shape[0], float(damping))
    eye = np.eye(N)[None]
    used = 0
    for it in range(steps):
        done = (np.linalg.norm(ep, axis=-1) <= pos_tol) & (np.linalg.norm(er, axis=-1) <= rot_tol)
        active = ~(done | (stall >= stall_patience))
        if not active.any():
            break
        used = it + 1
        J = ch._jac_batch(fk) * w[None, :, None]
        ew = e * w[None]
        H = np.matmul(J.swapaxes(1, 2), J) + (lam ** 2)[:, None, None] * eye
        dq = _solve_linear(H, np.matmul(J.swapaxes(1, 2), ew[..., None]))
        n = np.abs(dq).max(axis=1, keepdims=True)
        dq = dq * np.minimum(1.0, 0.5 / np.maximum(n, 1e-300))
        cand = np.clip(q + dq, lo, hi)
        fk_c = ch._fk_batch(cand)
        ep_c, er_c, e_c = _errors(fk_c, TP, TQ)
        cost_c = np.sum((e_c * w) ** 2, axis=-1)
        acc = active & (cost_c < cost)
        q = np.where(acc[:, None], cand, q)
        fk = {k: (np.where(acc.reshape((-1,) + (1,) * (v.ndim - 1)), v, fk[k]) if isinstance(v, np.ndarray) else v)
              for k, v in fk_c.items()}
        ep = np.where(acc[:, None], ep_c, ep)
        er = np.where(acc[:, None], er_c, er)
        e = np.where(acc[:, None], e_c, e)
        cost = np.where(acc, cost_c, cost)
        lam = np.where(acc, np.maximum(lam * 0.5, 1e-9), np.minimum(lam * 4.0, 1e4))
        improved = acc & (cost < best_cost * (1.0 - 1e-4))
        best_cost = np.where(acc, np.minimum(best_cost, cost), best_cost)
        stall = np.where(~active, stall, np.where(improved, 0, stall + 1))
    return q.reshape(S, B, N), used


def solve_pose_ik(
    robot: Any,
    target_pos: Any,
    target_quat: Any,
    q0: Any = None,
    steps: int = 150,
    damping: float = 1e-2,
    pos_tol: float = 1e-9,
    rot_tol: float = 1e-9,
    orientation_weight: float = 0.5,
    restarts: int = 24,
    seed: Optional[int] = 0,
) -> PoseIKResult:
    """6-DOF pose IK: match 3D position AND (w, x, y, z) quaternion orientation.

    Levenberg-Marquardt damped least squares on the exact 6xN geometric Jacobian with
    hard joint limits. The solve starts from q0 (or the chain's current configuration);
    targets that do not converge are retried from up to restarts random seeds inside
    the joint limits (vectorized), which escapes local minima.
    target_pos: (3,) or (B, 3); target_quat: (4,) or (B, 4) -> batched multi-target IK.
    """
    ch = as_pose_chain(robot)
    tp_in, tq_in = np.asarray(target_pos, dtype=np.float64), np.asarray(target_quat, dtype=np.float64)
    single_target = tp_in.ndim == 1
    tp, tq = np.atleast_2d(tp_in), np.atleast_2d(tq_in)
    B = max(tp.shape[0], tq.shape[0])
    if tp.shape[0] == 1 and B > 1:
        tp = np.broadcast_to(tp, (B, 3)).copy()
    if tq.shape[0] == 1 and B > 1:
        tq = np.broadcast_to(tq, (B, 4)).copy()
    if tp.shape != (B, 3) or tq.shape != (B, 4):
        raise ValueError("target_pos must be (3,) or (B, 3) and target_quat (4,) or (B, 4)")
    tq = tq / np.linalg.norm(tq, axis=-1, keepdims=True)

    lo = np.where(np.isfinite(ch.lower), ch.lower, -np.inf)
    hi = np.where(np.isfinite(ch.upper), ch.upper, np.inf)
    if q0 is None:
        base = np.clip(np.asarray(ch.angles, dtype=np.float64).reshape(-1), lo, hi)
        if np.allclose(base, 0.0):
            # nudge off the all-zero pose, which is singular for many arms
            base = np.clip(base + 0.2 * np.cos(np.arange(ch.dof) * 1.3), lo, hi)
        q = np.broadcast_to(base, (B, ch.dof)).copy()
    else:
        q0a = np.asarray(q0, dtype=np.float64)
        q = np.broadcast_to(q0a[None] if q0a.ndim == 1 else q0a, (B, ch.dof)).copy()
    q = np.clip(q, lo, hi)

    fk0 = ch._fk_batch(q)
    ep0, er0, _ = _errors(fk0, tp, tq)
    init_p, init_r = np.linalg.norm(ep0, axis=-1), np.linalg.norm(er0, axis=-1)

    qs, total = _lm_multi(ch, q[None], tp, tq, steps, damping, pos_tol, rot_tol, orientation_weight)
    best_q = qs[0].copy()
    fk = ch._fk_batch(best_q)
    ep, er, _ = _errors(fk, tp, tq)
    best_p, best_r = np.linalg.norm(ep, axis=-1), np.linalg.norm(er, axis=-1)
    best_cost = best_p + orientation_weight * best_r

    rng = np.random.default_rng(seed)
    bad = np.where(~((best_p <= pos_tol) & (best_r <= rot_tol)))[0]
    if bad.size and restarts > 0:
        S = int(restarts)
        rlo = np.where(np.isfinite(ch.lower), ch.lower, -math.pi)
        rhi = np.where(np.isfinite(ch.upper), ch.upper, math.pi)
        seeds = rng.uniform(rlo, rhi, size=(S, bad.size, ch.dof))
        qr, u = _lm_multi(ch, seeds, tp[bad], tq[bad], steps, damping, pos_tol, rot_tol, orientation_weight)
        total += u
        flat = qr.reshape(S * bad.size, ch.dof)
        fkr = ch._fk_batch(flat)
        epr, err_, _ = _errors(fkr, np.tile(tp[bad], (S, 1)), np.tile(tq[bad], (S, 1)))
        pn = np.linalg.norm(epr, axis=-1).reshape(S, bad.size)
        rn = np.linalg.norm(err_, axis=-1).reshape(S, bad.size)
        c = pn + orientation_weight * rn
        k = c.argmin(axis=0)
        cols = np.arange(bad.size)
        better = c[k, cols] < best_cost[bad]
        sel = bad[better]
        best_q[sel] = qr[k[better], cols[better]]

    fk = ch._fk_batch(best_q)
    ep, er, _ = _errors(fk, tp, tq)
    per_p, per_r = np.linalg.norm(ep, axis=-1), np.linalg.norm(er, axis=-1)
    conv = (per_p <= pos_tol) & (per_r <= rot_tol)
    viol = max(ch.max_limit_violation(best_q[b]) for b in range(B)) if B else 0.0
    return PoseIKResult(
        angles=best_q[0] if single_target else best_q,
        position_error=float(per_p.max()),
        orientation_error=float(per_r.max()),
        initial_position_error=float(init_p.max()),
        initial_orientation_error=float(init_r.max()),
        steps=int(total),
        converged=bool(conv.all()),
        max_limit_violation=float(viol),
        tip_position=fk["p"][0] if single_target else fk["p"],
        tip_quaternion=fk["quat"][0] if single_target else fk["quat"],
        per_target_position_error=per_p,
        per_target_orientation_error=per_r,
        converged_per_target=conv,
    )
