import math
import unittest

import numpy as np

import zeus_kinematics as zk
from zeus_kinematics import Chain, Tree


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    r = np.array([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                  aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw])
    return r / np.linalg.norm(r)


def qrot(q, v):
    u = q[1:]
    t = 2.0 * np.cross(u, v)
    return v + q[0] * t + np.cross(u, t)


def sequential_fk(lengths, axes, angles, base):
    """Scalar loop reference: rotate about local axis, then translate L along local +Z."""
    q = np.array([1.0, 0, 0, 0])
    p = np.asarray(base, dtype=float).copy()
    pj, pe = [], []
    for L, ax, th in zip(lengths, axes, angles):
        pj.append(p.copy())
        h = 0.5 * th
        q = qmul(q, np.concatenate([[math.cos(h)], np.asarray(ax) * math.sin(h)]))
        p = p + qrot(q, np.array([0.0, 0.0, L]))
        pe.append(p.copy())
    return np.array(pj), np.array(pe)


def naive_gravity(robot, limb, angles):
    fk = robot.forward_kinematics(angles)
    pj = np.atleast_2d(fk.positions if robot.num_limbs == 1 and fk.positions.ndim == 2 else fk.positions[limb])
    pe = fk.link_end_positions if fk.link_end_positions.ndim == 2 else fk.link_end_positions[limb]
    # world axes via finite orientation: recompute from q_in using stored axes
    ang = np.asarray(angles)
    ang2 = ang if ang.ndim == 2 else ang[None]
    raw = robot._fk_raw(robot._dev(ang2.astype(robot.np_dtype)))
    axes = robot._np(robot._world_axes(raw["q_in"]))[limb]
    c = 0.5 * (pj + pe)
    m = robot.masses_np[limb]
    g = np.array([0, 0, -9.81])
    D = len(m)
    tau = np.zeros(D)
    for i in range(D):
        mom = sum((np.cross(c[k] - pj[i], m[k] * g) for k in range(i, D)), np.zeros(3))
        tau[i] = axes[i] @ mom
    return tau


ARM_L = [0.33, 0.0, 0.316, 0.0, 0.384, 0.0, 0.107]  # Panda-like 7-DOF link offsets
ARM_AX = "zyzyzyz"
ARM_LIM = [(-2.9, 2.9), (-1.76, 1.76), (-2.9, 2.9), (-3.07, -0.07), (-2.9, 2.9), (-0.02, 3.75), (-2.9, 2.9)]


class TestArm7(unittest.TestCase):
    def setUp(self):
        self.arm = Chain(ARM_L, axes=ARM_AX, masses=[3, 3, 2, 2, 1.5, 1.5, 0.5],
                         joint_limits=ARM_LIM, base_pos=[0.1, -0.2, 0.5])
        rng = np.random.default_rng(1)
        lo, hi = self.arm.lower_np[0], self.arm.upper_np[0]
        self.ang = rng.uniform(lo + 0.1, hi - 0.1)

    def test_fk_vs_sequential(self):
        fk = self.arm.forward_kinematics(self.ang)
        pj, pe = sequential_fk(ARM_L, self.arm.axes_np, self.ang, [0.1, -0.2, 0.5])
        self.assertLess(np.abs(fk.positions - pj).max(), 1e-10)
        self.assertLess(np.abs(fk.link_end_positions - pe).max(), 1e-10)
        np.testing.assert_allclose(fk.tip_positions, pe[-1], atol=1e-10)
        self.assertEqual(fk.positions.shape, (7, 3))
        self.assertEqual(fk.orientations.shape, (7, 4))

    def test_jacobian_finite_diff(self):
        J = self.arm.jacobian(self.ang)
        eps = 1e-6
        for j in range(7):
            a1, a2 = self.ang.copy(), self.ang.copy()
            a1[j] += eps
            a2[j] -= eps
            fd = (self.arm.fk(a1).tip_positions - self.arm.fk(a2).tip_positions) / (2 * eps)
            self.assertLess(np.abs(J[j] - fd).max(), 1e-6)

    def test_ik(self):
        target = self.arm.fk(self.ang).tip_positions
        start = np.clip(self.ang + 0.3, self.arm.lower_np[0], self.arm.upper_np[0])
        res = zk.solve_ik(self.arm, target, angles=start, steps=300, tol=1e-6)
        print(f"\n7-DOF IK: {res.initial_error:.4f} m -> {res.final_error:.3e} m in {res.steps} steps, "
              f"limit violation {res.max_limit_violation}")
        self.assertLess(res.final_error, 1e-4)
        self.assertEqual(res.max_limit_violation, 0.0)
        self.assertTrue(res.converged)
        self.assertTrue(np.all(res.angles >= self.arm.lower_np[0] - 1e-12))
        self.assertTrue(np.all(res.angles <= self.arm.upper_np[0] + 1e-12))

    def test_ik_respects_limits_unreachable(self):
        res = self.arm.solve_ik([5.0, 5.0, 5.0], steps=200)
        self.assertEqual(res.max_limit_violation, 0.0)
        self.assertFalse(res.converged)

    def test_gravity(self):
        tau = zk.gravity_torques(self.arm, self.ang)
        ref = naive_gravity(self.arm, 0, self.ang)
        self.assertLess(np.abs(tau - ref).max(), 1e-10)


class TestSnake256(unittest.TestCase):
    def test_snake(self):
        n = 256
        snake = Chain(np.full(n, 0.02), axes=["x" if i % 2 == 0 else "y" for i in range(n)],
                      joint_limits=(-0.3, 0.25))
        rng = np.random.default_rng(2)
        goal = rng.uniform(-0.2, 0.2, n)
        ang = rng.uniform(-0.1, 0.1, n)
        fk = snake.fk(ang)
        pj, pe = sequential_fk(snake.link_lengths_np[0], snake.axes_np, ang, [0, 0, 0])
        self.assertLess(np.abs(fk.positions - pj).max(), 1e-10)
        target = snake.fk(goal).tip_positions
        res = snake.solve_ik(target, angles=ang, steps=200, tol=1e-6)
        print(f"\n256-DOF snake IK: {res.initial_error:.4f} m -> {res.final_error:.3e} m in {res.steps} steps, "
              f"limit violation {res.max_limit_violation}")
        self.assertLess(res.final_error, 1e-4)
        self.assertEqual(res.max_limit_violation, 0.0)
        tau = snake.gravity_torques(ang)
        self.assertLess(np.abs(tau - naive_gravity(snake, 0, ang)).max(), 1e-10)


class TestTree16x64(unittest.TestCase):
    def test_tree(self):
        B, D = 16, 64
        rng = np.random.default_rng(3)
        bases = rng.uniform(-1, 1, (B, 3))
        tree = Tree(np.full(D, 0.05), axes="zyxzyx" * 10 + "zyxz", masses=np.linspace(1, 0.2, D),
                    joint_limits=[(-0.4, 0.6)] * D, base_positions=bases, num_limbs=B)
        self.assertEqual((tree.num_limbs, tree.depth), (B, D))
        ang = rng.uniform(-0.3, 0.5, (B, D))
        fk = zk.forward_kinematics(tree, ang)
        self.assertEqual(fk.positions.shape, (B, D, 3))
        for b in (0, 7, 15):
            pj, _ = sequential_fk(tree.link_lengths_np[b], tree.axes_np, ang[b], bases[b])
            self.assertLess(np.abs(fk.positions[b] - pj).max(), 1e-10)
        goal = rng.uniform(-0.3, 0.5, (B, D))
        targets = tree.fk(goal).tip_positions
        res = zk.solve_ik(tree, targets, angles=ang, steps=200, tol=1e-6)
        print(f"\n16x64 tree IK: max {res.initial_error:.4f} m -> {res.final_error:.3e} m in {res.steps} steps, "
              f"limit violation {res.max_limit_violation}")
        self.assertLess(res.final_error, 1e-4)
        self.assertEqual(res.max_limit_violation, 0.0)
        self.assertEqual(res.angles.shape, (B, D))
        tau = tree.gravity_torques(ang)
        for b in (0, 9):
            self.assertLess(np.abs(tau[b] - naive_gravity(tree, b, ang)).max(), 1e-10)


class TestMatchesRobotPy(unittest.TestCase):
    def test_default_axes_match_preset(self):
        import robot
        rc = robot.HyperArticulatedRobot(preset="small", topology="chain", dof_per_joint=1, dtype="float64", device="cpu")
        ch = Chain(np.full(rc.depth, rc.link_length), masses=rc.link_masses)
        a = rc._to_numpy(rc.angles)[0, :, 0]
        ref = rc.forward_kinematics()
        got = ch.fk(a)
        self.assertLess(np.abs(got.positions - rc._to_numpy(ref["p_joint"])[0]).max(), 1e-9)
        self.assertLess(np.abs(ch.gravity_torques(a) - rc._to_numpy(rc.static_gravity_torque())[0, :, 0]).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()
