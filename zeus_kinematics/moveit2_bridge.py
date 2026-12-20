"""
zeus_kinematics.moveit2_bridge - drop-in ROS 2 moveit_msgs/srv/GetPositionIK service
that lets MoveIt 2's srv_kinematics_plugin use Zeus 6-DOF pose IK.

rclpy and moveit_msgs are imported lazily (only when the ROS 2 node starts), so
zeus_kinematics itself still depends only on NumPy. The request handling lives in
MoveIt2IKHandler, which works on any ROS-shaped objects (attribute access), so it
can be unit-tested without ROS 2 installed.
"""
from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .urdf import URDFChain, load_urdf, solve_pose_ik

# moveit_msgs/MoveItErrorCodes values
SUCCESS = 1
NO_IK_SOLUTION = -31
INVALID_LINK_NAME = -18


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        obj = getattr(obj, n, None)
        if obj is None:
            return default
    return obj


def _xyz(p: Any) -> np.ndarray:
    return np.array([float(p.x), float(p.y), float(p.z)], dtype=np.float64)


def _xyzw_to_wxyz(q: Any) -> np.ndarray:
    v = np.array([float(q.w), float(q.x), float(q.y), float(q.z)], dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def make_response(joint_names: Sequence[str] = (), positions: Sequence[float] = (), code: int = SUCCESS) -> Any:
    """Build a plain GetPositionIK-shaped response (used when the caller passes none)."""
    return SimpleNamespace(
        solution=SimpleNamespace(joint_state=SimpleNamespace(name=list(joint_names), position=[float(v) for v in positions])),
        error_code=SimpleNamespace(val=int(code)),
    )


class MoveIt2IKHandler:
    """Maps moveit_msgs/srv/GetPositionIK requests to Zeus 6-DOF pose IK.

    The target pose is interpreted in the chain's base_link frame (MoveIt 2 transforms
    the request pose into the model frame before calling the solver when configured
    accordingly; otherwise publish poses in base_link).
    """

    def __init__(self, chain: URDFChain, device: str = "cpu", pos_tol: float = 1e-5, rot_tol: float = 1e-4,
                 **ik_kwargs: Any) -> None:
        self.chain = chain
        self.device = device  # NumPy CPU solver; kept for CLI/config compatibility
        self.pos_tol = float(pos_tol)
        self.rot_tol = float(rot_tol)
        self.ik_kwargs = dict(ik_kwargs)
        self.ik_kwargs.setdefault("pos_tol", min(self.pos_tol * 1e-2, 1e-7))
        self.ik_kwargs.setdefault("rot_tol", min(self.rot_tol * 1e-2, 1e-6))

    @classmethod
    def from_urdf(cls, source: Any, base_link: Optional[str] = None, tip_link: Optional[str] = None, **kw: Any) -> "MoveIt2IKHandler":
        return cls(load_urdf(source, base_link, tip_link), **kw)

    def _seed(self, req: Any) -> Optional[np.ndarray]:
        js = _get(req, "ik_request", "robot_state", "joint_state")
        if js is None:
            return None
        names = list(getattr(js, "name", []) or [])
        pos = list(getattr(js, "position", []) or [])
        if not names or len(names) != len(pos):
            return None
        table: Dict[str, float] = {n: float(v) for n, v in zip(names, pos)}
        if not any(n in table for n in self.chain.joint_names):
            return None
        cur = np.asarray(self.chain.angles, dtype=np.float64).copy()
        return np.array([table.get(n, cur[i]) for i, n in enumerate(self.chain.joint_names)], dtype=np.float64)

    def solve(self, req: Any):
        """Return (code, joint_positions, PoseIKResult or None)."""
        ik = getattr(req, "ik_request", None)
        pose = _get(ik, "pose_stamped", "pose")
        if pose is None or getattr(pose, "position", None) is None or getattr(pose, "orientation", None) is None:
            return NO_IK_SOLUTION, None, None
        link = getattr(ik, "ik_link_name", "") or ""
        if link and link != self.chain.tip_link:
            return INVALID_LINK_NAME, None, None
        target_p = _xyz(pose.position)
        target_q = _xyzw_to_wxyz(pose.orientation)
        res = solve_pose_ik(self.chain, target_p, target_q, q0=self._seed(req), **self.ik_kwargs)
        ok = res.position_error <= self.pos_tol and res.orientation_error <= self.rot_tol and res.max_limit_violation <= 1e-9
        return (SUCCESS if ok else NO_IK_SOLUTION), np.asarray(res.angles, dtype=np.float64), res

    def handle_request(self, req: Any, response: Any = None) -> Any:
        """Fill and return a GetPositionIK response for req."""
        code, q, _ = self.solve(req)
        if response is None:
            response = make_response()
        names_out = list(self.chain.joint_names)
        pos_out = [float(v) for v in q] if q is not None else []
        # keep non-chain joints from the request state (e.g. gripper fingers) unchanged
        js = _get(req, "ik_request", "robot_state", "joint_state")
        if js is not None and q is not None:
            for n, v in zip(list(getattr(js, "name", []) or []), list(getattr(js, "position", []) or [])):
                if n not in names_out:
                    names_out.append(n)
                    pos_out.append(float(v))
        sol = getattr(response, "solution", None)
        if sol is None:
            response.solution = sol = SimpleNamespace(joint_state=SimpleNamespace(name=[], position=[]))
        if getattr(sol, "joint_state", None) is None:
            sol.joint_state = SimpleNamespace(name=[], position=[])
        sol.joint_state.name = names_out if q is not None else []
        sol.joint_state.position = pos_out
        if getattr(response, "error_code", None) is None:
            response.error_code = SimpleNamespace(val=int(code))
        else:
            response.error_code.val = int(code)
        return response


class ZeusMoveIt2IKServer:
    """ROS 2 node serving moveit_msgs/srv/GetPositionIK with Zeus (rclpy imported lazily)."""

    def __init__(self, urdf: str, base_link: Optional[str] = None, tip_link: Optional[str] = None,
                 service_name: str = "zeus_ik", device: str = "cpu", node_name: str = "zeus_moveit2_ik") -> None:
        try:
            import rclpy  # noqa: F401
            from moveit_msgs.srv import GetPositionIK
        except ImportError as exc:  # pragma: no cover
            raise ImportError("zeus-moveit2-bridge needs a ROS 2 environment with rclpy and moveit_msgs "
                              "(e.g. source /opt/ros/<distro>/setup.bash)") from exc
        import rclpy
        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node(node_name)
        self.handler = MoveIt2IKHandler.from_urdf(urdf, base_link, tip_link, device=device)
        self.service = self.node.create_service(GetPositionIK, service_name, self._callback)
        self.node.get_logger().info(
            f"Zeus IK service '{service_name}' ready: {self.handler.chain!r}")

    def _callback(self, request: Any, response: Any) -> Any:
        return self.handler.handle_request(request, response)

    def spin(self) -> None:
        try:
            self._rclpy.spin(self.node)
        finally:
            self.node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Zeus MoveIt 2 srv_kinematics_plugin bridge (GetPositionIK service)")
    ap.add_argument("--urdf", required=True, help="URDF file path")
    ap.add_argument("--base-link", default=None)
    ap.add_argument("--tip-link", default=None)
    ap.add_argument("--service-name", default="zeus_ik")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    a = ap.parse_args(argv)
    try:
        server = ZeusMoveIt2IKServer(a.urdf, a.base_link, a.tip_link, a.service_name, a.device)
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    server.spin()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
