"""Run with the pinned benchmark, robosuite_src and g1_backend on PYTHONPATH."""

from pathlib import Path
import pytest

from locomanilab.runtime.hmv2 import DEX3, REVO2, description


@pytest.mark.parametrize("robot,width", [(DEX3, 7), (REVO2, 11)])
def test_profile_matches_simulator(tmp_path, robot, width):
    np = pytest.importorskip("numpy")
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("robosuite")
    pytest.importorskip("g1_bridge")
    from locomanilab.runtime.hmv2 import backend, robots
    from robosuite.models.robots.manipulators.g1_robot import G1FloatingBody

    old_path = G1FloatingBody.xml_path
    with robots.simulation_robot(robot):
        if robot == DEX3:
            assert "wrist_left_p1w" in Path(G1FloatingBody.xml_path).read_text()
            assert G1FloatingBody().physical_root_body == "robot0_pelvis"
    assert G1FloatingBody.xml_path == old_path
    urdf = mj.MjModel.from_xml_path(robots.export(robot, tmp_path))
    native = mj.MjModel.from_xml_path(str(robots.model_path(robot)))
    assert urdf.nq == 29 + 2 * width == native.nu
    a, b = mj.MjData(urdf), mj.MjData(native)
    b.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    rng = np.random.default_rng(112)
    for _ in range(3):
        for j in range(urdf.nq):
            name = urdf.joint(j).name
            a.joint(name).qpos[:] = b.joint(name).qpos[:] = rng.uniform(*urdf.jnt_range[j])
        mj.mj_forward(urdf, a)
        mj.mj_forward(native, b)
        for j in range(urdf.nq):
            name = urdf.body(urdf.jnt_bodyid[j]).name
            np.testing.assert_allclose(a.body(name).xpos, b.body(name).xpos, atol=1e-8)
            np.testing.assert_allclose(a.body(name).xmat, b.body(name).xmat, atol=1e-8)

    frames = np.zeros((6, 65 + 2 * width))
    frames[:, 61] = 1
    frames[0, 65:] = np.arange(2 * width)
    controller = backend.Dex3() if robot == DEX3 else backend.Revo2()
    left, right = controller.vla_hand_targets({"reference_window": frames})
    np.testing.assert_array_equal(left, np.arange(width))
    np.testing.assert_array_equal(right, np.arange(width, 2 * width))

    # A corrupt model must fail before ONNX Runtime is called.
    policy = tmp_path / "policy.yaml"
    policy.write_text(description(robot).with_name("policy.yaml").read_text())
    (tmp_path / "model_10000.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        backend.Tracking(policy, "onnx-cpu")
