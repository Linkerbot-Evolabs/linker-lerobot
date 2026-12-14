import numpy as np

from tests.linker.conftest import requires_pin

JOINTS = [f"joint{i}" for i in range(1, 8)]


@requires_pin
def test_fk_jacobian_consistency(arm7_urdf):
    from linker_lerobot.kinematics import RobotModel

    m = RobotModel(arm7_urdf, "ee_link", JOINTS)
    q = np.array([0.1, -0.5, 0.2, -1.5, 0.3, 1.2, -0.2])
    pos, quat = m.fk(q)
    assert abs(np.linalg.norm(quat) - 1) < 1e-9
    jac = m.jacobian(q)
    assert jac.shape == (6, 7)
    eps = 1e-6
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = eps
        p2, _ = m.fk(q + dq)
        np.testing.assert_allclose((p2 - pos) / eps, jac[:3, i], atol=1e-4)


@requires_pin
def test_dls_ik_converges(arm7_urdf):
    from linker_lerobot.kinematics import DlsIkConfig, DlsIkSolver, RobotModel

    m = RobotModel(arm7_urdf, "ee_link", JOINTS)
    q0 = np.array([0.0, -0.4, 0.0, -1.6, 0.0, 1.3, 0.0])
    pos0, quat0 = m.fk(q0)
    target = pos0 + np.array([0.05, -0.03, 0.04])
    solver = DlsIkSolver(m, DlsIkConfig(max_joint_step=0.2, iterations=1), q_ref=q0)
    q = q0.copy()
    for _ in range(200):
        q = solver.solve(q, target, quat0)
    pos, quat = m.fk(q)
    assert np.linalg.norm(pos - target) < 2e-3
    assert abs(abs(np.dot(quat, quat0)) - 1) < 5e-3
