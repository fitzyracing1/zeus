# Zeus — 10M-Joint 3D Robot Kinematics, Inverse Kinematics & Statics Engine

A self-contained, single-file Python + NumPy (with optional PyTorch CUDA auto-detection) 3D articulated robot engine scaling from **1,024** to **10,485,760 articulated 3D joints** (up to **31,457,280 degrees of freedom** with 3-axis spherical joints).

Every joint is a real, mathematically valid 3D revolute (1-DOF), universal (2-DOF), or spherical gimbal (3-DOF) joint with exact SE(3) forward kinematics, exact analytical 3D geometric Jacobians, Damped Least Squares (Levenberg-Marquardt) inverse kinematics with hard joint-angle limits, and exact static gravity torques.

## Presets & Topologies

| Preset | Total Joints | `tree` Topology (Limbs × Depth) | `chain` Topology (Serial Arm) | Total DOFs (1-DOF / 3-DOF) |
| :--- | ---: | :--- | :--- | ---: |
| `small` | 1,024 | 16 × 64 | 1 × 1,024 | 1,024 / 3,072 |
| `medium` | 65,536 | 256 × 256 | 1 × 65,536 | 65,536 / 196,608 |
| `1m` *(default)* | **1,048,576** | 1,024 × 1,024 | 1 × 1,048,576 | 1,048,576 / 3,145,728 |
| `10m` | **10,485,760** | 2,048 × 5,120 | 1 × 10,485,760 | 10,485,760 / 31,457,280 |

- **`tree`**: Multi-limb hyper-redundant robot mounted radially around a central helical chassis spine.
- **`chain`**: Single unbroken serial continuum arm of sequential 3D joints.

## Verified CPU Benchmarks & Strict Checks

Measured on an 8-core Linux CPU (Python 3.13, NumPy 2.5, `float32`, `--dof-per-joint 1`):

| Preset & Topology | Joints | FK Time | Gravity Torque | All-Limbs IK Step | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `small` (`tree`) | 1,024 | 0.82 ms (1.24M j/s) | 0.09 ms | 1.13 ms/step | 39.2 MiB |
| `medium` (`tree`) | 65,536 | 35.86 ms (1.83M j/s) | 3.69 ms | 41.08 ms/step | 53.0 MiB |
| `1m` (`tree`) | 1,048,576 | 794.05 ms (1.32M j/s) | 53.28 ms | 913.24 ms/step | 315.7 MiB |
| `1m` (`chain`) | 1,048,576 | 1,098.72 ms (0.95M j/s) | 57.25 ms | 1,331.62 ms/step | 274.3 MiB |
| `10m` (`tree`) | 10,485,760 | — *(verified via `--verify`)* | — *(verified)* | 38.45 s/step (single limb: 30.9 ms / 7 steps) | 2,073.0 MiB |

### Strict Verification Results (`--verify`)

All 5 mathematical checks passed on `small` (1-DOF & 3-DOF), `medium`, `1m` (`tree` & `chain`), and `10m` (`tree`):

1. **Parallel-scan FK vs. naive sequential reference** (`< 1e-4 m`):
   - `1m tree`: `3.271e-06 m` | `1m chain`: `5.236e-09 m` | `10m tree`: `9.685e-07 m`
2. **Link-length invariance across ALL joints** (`max | ||p[i] - p[i-1]|| - L_i | < 1e-4 m`):
   - `1m tree`: `5.359e-06 m` | `1m chain`: `4.383e-06 m` | `10m tree`: `5.379e-06 m`
3. **Analytical 3D Jacobian vs. central finite differences** (`< 1e-3`):
   - `1m tree`: `7.071e-04` | `1m chain`: `9.864e-04` | `10m tree`: `9.724e-04`
4. **Damped Least Squares IK convergence** (`< 1e-4 m`, `0` joint-limit violations):
   - `1m tree` single limb: `6.484 m -> 5.561e-06 m` (7 steps, 11.0 ms)
   - `1m tree` all 1,024 limbs simultaneous: `5.941 m -> 3.464e-06 m` (8 steps)
   - `1m chain` 1,048,576 sequential joints: `6.798 m -> 4.404e-06 m` (8 steps)
   - `10m tree` single limb (5,120 joints): `6.479 m -> 1.318e-06 m` (7 steps, 30.9 ms)
   - `10m tree` all 2,048 limbs (10,485,760 joints) simultaneous: `5.940 m -> 2.939e-06 m` (9 steps)
5. **Static gravity torque vs. naive O(D²) reference** (`< 1e-4` rel. error):
   - `small` (1-DOF): `2.064e-07` | `small` (3-DOF): `4.139e-07` | `medium`: `1.688e-07`

## RTX 5070 CUDA Benchmarks (v0.3.1)

v0.3.1 fixes `robot.py` on Windows (the Unix-only `resource` module is now optional, with a `GetProcessMemoryInfo` fallback for peak memory) and fixes PyTorch quaternion broadcasting so batched CUDA forward kinematics and IK run without tensor-size errors.

Measured on an NVIDIA GeForce RTX 5070 (12 GB VRAM, Windows 11, PyTorch 2.11.0+cu128, CUDA 12.8, `float32`, `--device cuda`):

| Preset & Topology | Joints | FK Time | Gravity Torque (all joints) | All-Limbs IK |
| :--- | ---: | ---: | ---: | ---: |
| `1m` (`tree`) | 1,048,576 | **8.12 ms** (129.19M j/s, 98× faster than CPU) | 0.73 ms | 23.07 ms/step, all 1,024 limbs (`4.707 m -> 2.995e-6 m`, 10 steps) |
| `10m` (`tree`) | 10,485,760 | **228.67 ms** (45.86M j/s) | 13.88 ms | 311.56 ms/step, all 2,048 limbs (123× faster than CPU) |

- Windows unit tests: 21/21 passed (4.75 s).
- `small` CUDA `--verify`: all 5/5 checks passed.

## Math Overview

- **SE(3) Forward Kinematics**: Each joint transform is represented as a unit quaternion and rotated link vector `(q_j, R(q_j)(0, 0, L_j))`. Exact world poses for every joint are computed in `O(log depth)` vectorized steps via an associative Hillis-Steele parallel prefix scan:
  `(q_1, t_1) o (q_2, t_2) = (q_1 * q_2, t_1 + rotate(q_1, t_2))`.
- **Inverse Kinematics**: Exact analytical 3D geometric Jacobian `J_i = a_i × (p_tip - p_i)` solved per limb via exact 3×3 normal-equation Damped Least Squares `dtheta = J^T (J J^T + λ² I_3)^{-1} e`, with a per-limb L1 cumulative bend trust-region cap and hard joint-angle clamping `[-π/2, +π/2]`.
- **Static Gravity Torque**: Exact `O(depth)` bottom-up suffix sum of downstream link masses `m_down,i` and mass-weighted centers of mass `c_down,i`, yielding `τ_i = a_i · ((c_down,i - p_i) × (m_down,i g))` at every joint.

## Quickstart

```bash
pip install -r requirements.txt

# Inspect 1M-joint robot configuration (1-DOF revolute or 3-DOF spherical)
python3 robot.py --preset 1m --info
python3 robot.py --preset 1m --dof-per-joint 3 --info

# Run all 5 strict mathematical verification checks
python3 robot.py --preset small --verify
python3 robot.py --preset 1m --topology tree --verify
python3 robot.py --preset 1m --topology chain --verify
python3 robot.py --preset 10m --topology tree --verify

# Benchmark FK, gravity torque, IK, and peak RSS
python3 robot.py --preset 1m --benchmark

# Solve IK for a 3D target (X, Y, Z) in meters and export the full pose
python3 robot.py --preset small --ik 1.5 -1.0 0.5 --limb 0 --steps 40 --export-pose pose.npz

# Auto-detect PyTorch CUDA GPU if installed (or force --device cpu / --device cuda)
python3 robot.py --preset 1m --device auto --benchmark
```

## License

MIT — see [LICENSE](LICENSE).

## Use as a Python Library

```bash
pip install git+https://github.com/fitzyracing1/zeus.git
```

```python
import numpy as np
from zeus_kinematics import Chain, Tree, solve_ik

# Custom 7-DOF arm: link lengths (m), joint axes, asymmetric limits (rad)
arm = Chain(
    link_lengths=[0.33, 0.0, 0.316, 0.0, 0.384, 0.0, 0.107],
    axes="zyzyzyz",
    joint_limits=[(-2.9, 2.9), (-1.76, 1.76), (-2.9, 2.9), (-3.07, -0.07),
                  (-2.9, 2.9), (-0.02, 3.75), (-2.9, 2.9)],
    base_pos=[0, 0, 0],
)
fk = arm.forward_kinematics([0.1, -0.3, 0.2, -1.5, 0.1, 1.2, 0.4])
print(fk.tip_positions, fk.positions.shape)          # FKResult

ik = solve_ik(arm, target=[0.4, 0.2, 0.5], steps=300)
print(ik.angles, ik.final_error, ik.converged, ik.max_limit_violation)  # IKResult
print(arm.gravity_torques(ik.angles))                # N*m at every joint

# 256-DOF continuum snake arm
snake = Chain(np.full(256, 0.02), axes="xy" * 128, joint_limits=(-0.3, 0.25))

# Batched 16-limb x 64-joint tree, one IK target per limb
tree = Tree(np.full(64, 0.05), num_limbs=16, base_positions=np.zeros((16, 3)))
res = tree.solve_ik(np.tile([1.0, 0.5, 2.0], (16, 1)))
```

Model: each joint is a 1-DOF revolute joint about an arbitrary local axis, followed by a
rigid link of the given length along local +Z. `axes` accepts `"xyz"` strings, axis indices,
or `(N, 3)` unit vectors (default: alternating X/Y, same as the CLI). `joint_limits` accepts a
symmetric scalar, a `(lo, hi)` pair, or per-joint `(N, 2)` (per-limb `(B, N, 2)` for `Tree`).
The CLI (`zeus ...` / `python3 robot.py ...`) is unchanged.

```bash
python3 -m unittest discover -s tests -v   # library API tests
```

## URDF Chains & 6-DOF Pose IK (v0.3.0)

`load_urdf` reads a URDF file or XML string with the Python standard library (no extra dependencies) and
extracts the chain from `base_link` to `tip_link`, including arbitrary joint `<origin xyz rpy>`, `<axis>`,
`<limit>`, and `revolute`, `continuous`, `prismatic` and `fixed` joints.

```python
import numpy as np
from zeus_kinematics import load_urdf, solve_pose_ik

arm = load_urdf("panda.urdf", base_link="panda_link0", tip_link="panda_link8")
print(arm.joint_names, arm.dof)

q = arm.random_config()
fk = arm.forward_kinematics(q)          # single (N,) or batched (B, N)
print(fk.tip_position, fk.tip_quaternion)   # quaternion is (w, x, y, z)

J = arm.jacobian(q)                     # exact 6xN geometric Jacobian [J_pos; J_rot]

# 6-DOF pose IK: match position AND orientation (damped least squares, hard joint limits)
res = solve_pose_ik(arm, target_pos=[0.4, 0.1, 0.5], target_quat=[0, 1, 0, 0])
print(res.angles, res.position_error, res.orientation_error, res.converged)

# Batched multi-target pose IK: (B, 3) positions and (B, 4) quaternions
batch = solve_pose_ik(arm, np.tile([0.4, 0.1, 0.5], (16, 1)), np.tile([0, 1, 0, 0], (16, 1)))
```

`Chain.solve_pose_ik(target_pos, target_quat)` provides the same 6-DOF pose IK for the built-in link-length `Chain`.

## MoveIt 2 Bridge (`srv_kinematics_plugin`)

`zeus-moveit2-bridge` runs a ROS 2 `moveit_msgs/srv/GetPositionIK` service that MoveIt 2's
`srv_kinematics_plugin` can call, solving each request with Zeus 6-DOF pose IK. `rclpy` and `moveit_msgs`
are only imported when the node starts, so `zeus_kinematics` still only requires NumPy.

```bash
source /opt/ros/<distro>/setup.bash
zeus-moveit2-bridge --urdf /path/to/robot.urdf --base-link panda_link0 --tip-link panda_link8 --service-name zeus_ik
```

Point the planning group at the service plugin in the robot's `kinematics.yaml`:

```yaml
panda_arm:
  kinematics_solver: srv_kinematics_plugin/SrvKinematicsPlugin
  kinematics_solver_service_name: zeus_ik
  kinematics_solver_timeout: 0.5
```

The request pose is interpreted in the `base_link` frame. A reachable pose returns
`error_code.val = 1` (`SUCCESS`) with the solved `solution.joint_state`; an unreachable pose returns
`-31` (`NO_IK_SOLUTION`). The request handling (`MoveIt2IKHandler.handle_request`) is pure Python and is
unit-tested without ROS 2 in `tests/test_urdf_moveit2.py`.
