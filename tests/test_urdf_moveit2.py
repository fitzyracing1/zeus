"""URDF loading, exact SE(3) FK, 6xN Jacobian, 6-DOF pose IK and the MoveIt 2 bridge."""
import math
import os
import unittest
from types import SimpleNamespace

import numpy as np

import zeus_kinematics as zk
from zeus_kinematics import Chain, PoseIKResult, URDFChain, load_urdf, solve_pose_ik
from zeus_kinematics.moveit2_bridge import (
    INVALID_LINK_NAME, NO_IK_SOLUTION, SUCCESS, MoveIt2IKHandler, make_response,
)
from zeus_kinematics.urdf import quat_angle, quat_to_matrix

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PANDA = os.path.join(DATA, "panda_like_7dof.urdf")
MIXED = os.path.join(DATA, "mixed_revolute_prismatic.urdf")


# ---- independent reference: plain 4x4 homogeneous transforms -----------------
def ref_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def ref_rot(axis, th):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def reference_fk(chain, q):
    """Sequentially multiply 4x4 transforms along the URDF path."""
    T = np.eye(4)
    k = 0
    for j in chain.path_joints:
        O = np.eye(4)
        O[:3, :3] = ref_rpy(*j.origin_rpy)
        O[:3, 3] = j.origin_xyz
        T = T @ O
        if j.movable:
            M = np.eye(4)
            if j.type == "prismatic":
                M[:3, 3] = q[k] * j.axis
            else:
                M[:3, :3] = ref_rot(j.axis, q[k])
            T = T @ M
            k += 1
    return T


def rot_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if ang < 1e-9:
        return 0.5 * v
    if abs(ang - math.pi) < 1e-6:
        w, V = np.linalg.eigh(R)
        ax = V[:, np.argmax(w)]
        return ang * ax / np.linalg.norm(ax)
    return v * ang / (2 * math.sin(ang))


def fd_jacobian(chain, q, h=1e-6):
    J = np.zeros((6, chain.dof))
    for k in range(chain.dof):
        qp, qm = q.copy(), q.copy()
        qp[k] += h
        qm[k] -= h
        Tp, Tm = reference_fk(chain, qp), reference_fk(chain, qm)
        J[:3, k] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
        J[3:, k] = rot_log(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)
    return J


def ros_request(pos, quat_wxyz, names=(), positions=(), link=""):
    w, x, y, z = quat_wxyz
    return SimpleNamespace(ik_request=SimpleNamespace(
        group_name="arm",
        robot_state=SimpleNamespace(joint_state=SimpleNamespace(name=list(names), position=list(positions))),
        pose_stamped=SimpleNamespace(header=SimpleNamespace(frame_id="base"), pose=SimpleNamespace(
            position=SimpleNamespace(x=pos[0], y=pos[1], z=pos[2]),
            orientation=SimpleNamespace(x=x, y=y, z=z, w=w))),
        ik_link_name=link,
    ))


class URDFChecks:
    urdf = None
    base = None
    tip = None

    def setUp(self):
        self.chain = load_urdf(self.urdf, self.base, self.tip)
        self.rng = np.random.default_rng(123)

    def test_parse(self):
        c = self.chain
        self.assertIsInstance(c, URDFChain)
        self.assertGreaterEqual(c.dof, 6)
        with open(self.urdf) as f:
            xml = f.read()
        c2 = load_urdf(xml, self.base, self.tip)  # XML string input
        self.assertEqual(c.joint_names, c2.joint_names)

    def test_fk_vs_homogeneous_reference(self):
        c = self.chain
        Q = c.random_config(25, self.rng)
        worst = 0.0
        for q in Q:
            fk = c.forward_kinematics(q)
            T = reference_fk(c, q)
            worst = max(worst, np.abs(fk.tip_position - T[:3, 3]).max(), np.abs(fk.tip_rotation - T[:3, :3]).max())
            self.assertLess(quat_angle(fk.tip_quaternion, zk.urdf.matrix_to_quat(T[:3, :3])), 1e-9)
        fb = c.forward_kinematics(Q)  # batched (B, N)
        for i, q in enumerate(Q):
            T = reference_fk(c, q)
            worst = max(worst, np.abs(fb.tip_position[i] - T[:3, 3]).max(), np.abs(fb.tip_rotation[i] - T[:3, :3]).max())
        self.fk_err = worst
        print(f"  [{c.robot_name}] FK vs 4x4 reference max err = {worst:.3e}")
        self.assertLess(worst, 1e-10)

    def test_jacobian_vs_finite_differences(self):
        c = self.chain
        worst = 0.0
        Q = c.random_config(15, self.rng)
        for q in Q:
            worst = max(worst, np.abs(c.jacobian(q) - fd_jacobian(c, q)).max())
        Jb = c.jacobian(Q)
        for i, q in enumerate(Q):
            worst = max(worst, np.abs(Jb[i] - fd_jacobian(c, q)).max())
        print(f"  [{c.robot_name}] 6xN Jacobian vs finite diff max err = {worst:.3e}")
        self.assertLess(worst, 1e-5)

    def test_pose_ik_single_and_batched(self):
        c = self.chain
        Q = c.random_config(20, self.rng, margin=0.05)
        T = c.forward_kinematics(Q)
        wp = wr = viol = 0.0
        for i in range(len(Q)):
            r = c.solve_pose_ik(T.tip_position[i], T.tip_quaternion[i])
            self.assertIsInstance(r, PoseIKResult)
            self.assertTrue(r.converged, f"target {i} did not converge: {r.position_error} {r.orientation_error}")
            chk = c.forward_kinematics(r.angles)
            pe = np.linalg.norm(chk.tip_position - T.tip_position[i])
            re = max(float(quat_angle(chk.tip_quaternion, T.tip_quaternion[i])), float(np.linalg.norm(zk.urdf.orientation_error(T.tip_quaternion[i], chk.tip_quaternion))))
            wp, wr, viol = max(wp, pe), max(wr, re), max(viol, c.max_limit_violation(r.angles))
        rb = solve_pose_ik(c, T.tip_position, T.tip_quaternion)
        self.assertTrue(rb.converged)
        chk = c.forward_kinematics(rb.angles)
        bpe = np.linalg.norm(chk.tip_position - T.tip_position, axis=-1).max()
        bre = max(float(quat_angle(chk.tip_quaternion, T.tip_quaternion).max()), float(np.linalg.norm(zk.urdf.orientation_error(T.tip_quaternion, chk.tip_quaternion), axis=-1).max()))
        bviol = max(c.max_limit_violation(a) for a in rb.angles)
        print(f"  [{c.robot_name}] pose IK single: pos {wp:.3e} m, rot {wr:.3e} rad, viol {viol:g} | "
              f"batched(20): pos {bpe:.3e} m, rot {bre:.3e} rad, viol {bviol:g}")
        self.assertLess(wp, 1e-5); self.assertLess(wr, 1e-4); self.assertEqual(viol, 0.0)
        self.assertLess(bpe, 1e-5); self.assertLess(bre, 1e-4); self.assertEqual(bviol, 0.0)

    def test_moveit2_bridge(self):
        c = self.chain
        h = MoveIt2IKHandler(c)
        q = c.random_config(rng=self.rng, margin=0.05)
        fk = c.forward_kinematics(q)
        names = c.joint_names + ["finger_joint"]
        req = ros_request(fk.tip_position, fk.tip_quaternion, names, list(q * 0.5) + [0.02], link=c.tip_link)
        resp = h.handle_request(req, make_response())
        self.assertEqual(resp.error_code.val, SUCCESS)
        sol = dict(zip(resp.solution.joint_state.name, resp.solution.joint_state.position))
        qs = np.array([sol[n] for n in c.joint_names])
        chk = c.forward_kinematics(qs)
        pe = np.linalg.norm(chk.tip_position - fk.tip_position)
        re = max(float(quat_angle(chk.tip_quaternion, fk.tip_quaternion)), float(np.linalg.norm(zk.urdf.orientation_error(fk.tip_quaternion, chk.tip_quaternion))))
        self.assertEqual(sol["finger_joint"], 0.02)
        self.assertEqual(c.max_limit_violation(qs), 0.0)
        bad = h.handle_request(ros_request([5.0, 5.0, 5.0], [1, 0, 0, 0]), make_response())
        self.assertEqual(bad.error_code.val, NO_IK_SOLUTION)
        wrong_link = h.handle_request(ros_request(fk.tip_position, fk.tip_quaternion, link="no_such_link"))
        self.assertEqual(wrong_link.error_code.val, INVALID_LINK_NAME)
        print(f"  [{c.robot_name}] MoveIt2 bridge: SUCCESS, pos {pe:.3e} m, rot {re:.3e} rad; "
              f"unreachable -> {bad.error_code.val}")
        self.assertLess(pe, 1e-5); self.assertLess(re, 1e-4)


class TestPanda7DOF(URDFChecks, unittest.TestCase):
    urdf, base, tip = PANDA, "panda_link0", "panda_link8"

    def test_panda_structure(self):
        c = self.chain
        self.assertEqual(c.dof, 7)
        self.assertEqual([j.type for j in c.path_joints][-1], "fixed")
        self.assertAlmostEqual(c.lower[3], -3.0718)
        self.assertAlmostEqual(c.upper[3], -0.0698)
        self.assertTrue(any(np.any(j.origin_rpy != 0) for j in c.path_joints))
        self.assertTrue(any(np.any(j.origin_xyz != 0) for j in c.path_joints))


class TestMixedRevolutePrismatic(URDFChecks, unittest.TestCase):
    urdf, base, tip = MIXED, None, None

    def test_mixed_structure(self):
        c = self.chain
        self.assertEqual(c.base_link, "base")
        self.assertEqual(c.tip_link, "tool")
        self.assertIn("prismatic", c.joint_types)
        self.assertIn("continuous", c.joint_types)
        self.assertIn("revolute", c.joint_types)


class TestChainPoseIK(unittest.TestCase):
    def test_chain_pose_ik(self):
        arm = Chain([0.3, 0.25, 0.2, 0.15, 0.1, 0.08, 0.05], axes="zyzyzyz",
                    joint_limits=[(-2.9, 2.9), (-1.7, 1.7), (-2.9, 2.9), (-3.0, -0.1), (-2.9, 2.9), (-0.1, 3.7), (-2.9, 2.9)])
        rng = np.random.default_rng(5)
        Q = rng.uniform(arm.lower_np[0] + 0.05, arm.upper_np[0] - 0.05, size=(8, 7))
        raw = arm._fk_raw(Q)
        p = raw["p_tip"]
        quat = raw["q_out"][:, -1, :]
        r = arm.solve_pose_ik(p, quat)
        self.assertTrue(r.converged)
        self.assertLess(r.position_error, 1e-5)
        self.assertLess(r.orientation_error, 1e-4)
        self.assertEqual(r.max_limit_violation, 0.0)
        # batched FK path with a batch size different from num_limbs
        from zeus_kinematics.urdf import as_pose_chain
        a = as_pose_chain(arm)
        fb = a._fk_batch(Q)
        self.assertLess(np.abs(fb["p"] - p).max(), 1e-12)
        print(f"  [Chain 7-DOF] batched pose IK: pos {r.position_error:.3e} m, rot {r.orientation_error:.3e} rad")


if __name__ == "__main__":
    unittest.main(verbosity=2)
