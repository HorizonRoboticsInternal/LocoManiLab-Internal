"""Portable contract tests. Simulator checks run separately with the private model bundle."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import yaml

from locomanilab.runtime.hmv2 import BACKEND, DEX3, REVO2, check_manifest, description


@pytest.mark.parametrize("robot,count,mimics,wrist", [(DEX3, 43, 0, "wrist_left_p1w"), (REVO2, 51, 10, "wrist_left")])
def test_descriptions(robot, count, mimics, wrist):
    tree = ET.parse(description(robot))
    links = {x.get("name") for x in tree.findall("link")}
    joints = tree.findall("joint")
    assert len(links) == len(joints) + 1
    assert links - {j.find("child").get("link") for j in joints} == {"pelvis"}
    assert wrist + "_optical_frame" in links
    moving = {j.get("name") for j in joints if j.get("type") == "revolute"}
    assert len(moving) == count
    constraints = tree.findall("joint/mimic")
    assert len(constraints) == mimics
    assert all(c.get("joint") in moving for c in constraints)
    for mesh in tree.findall(".//mesh"):
        assert Path(mesh.get("filename")).parent == Path("meshes")


def manifest():
    return yaml.safe_load(description(DEX3).with_name("policy.yaml").read_text())


def test_manifest():
    cfg = manifest()
    check_manifest(cfg)
    with pytest.raises(ValueError, match="WholeBody"):
        check_manifest(dict(cfg, controller="holomotion"))
    with pytest.raises(ValueError, match="sha256"):
        check_manifest(dict(cfg, sha256={}))


@pytest.mark.parametrize("robot,width", [(DEX3, 79), (REVO2, 87)])
def test_windows_and_reset(tmp_path, robot, width):
    np = pytest.importorskip("numpy")
    from locomanilab.runtime.hmv2.driver import ReferenceDriver, LocalReference, validate

    a = np.zeros((34, width), dtype=np.float32)
    a[:, 0] = np.arange(34)
    a[:, 61] = 1
    p = tmp_path / "ref.npy"
    np.save(p, a)
    policy = LocalReference(robot, p)
    driver = ReferenceDriver(policy, robot)
    for i in range(34):
        step = driver.step({})
        assert step["reference_step"] == i
        assert step["reference_new_chunk"] == (i % 16 == 0)
        np.testing.assert_array_equal(step["reference_window"], a[np.minimum(i + np.arange(6), 33)])
    with pytest.raises(ValueError, match="exhausted"):
        driver.step({})
    driver.reset()
    policy.reset()
    np.testing.assert_array_equal(driver.step({})["reference_window"], a[:6])
    with pytest.raises(ValueError, match="finite"):
        validate(a, REVO2 if robot == DEX3 else DEX3, len(a))
    a[1, 61] = 0
    with pytest.raises(ValueError, match="quaternions"):
        validate(a, robot, len(a))
    a[1, 61] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate(a, robot, len(a))


def test_roboorchard_config(tmp_path):
    from locomanilab.runtime.roboorchard.evaluate import SCHEMA, load_config, task_command
    from locomanilab.benchmark import load_tasks

    task = "IThorKitchenLiftEggplant_scene13"
    cfg = dict(
        schema=SCHEMA,
        job="saved",
        checkpoint="checkpoint_1",
        policy_config="policy.yaml",
        assets_archive="assets.tgz",
        roboorchard_repo="repo",
        benchmark_repo="repo",
        g1_backend_repo="repo",
        tasks=[task],
        output="results",
    )
    (tmp_path / "repo").mkdir()
    (tmp_path / "saved/checkpoints/checkpoint_1").mkdir(parents=True)
    manifest_path = tmp_path / "policy.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest()))
    for file in ("assets.tgz", "assets.tgz.sha256", "model_10000.onnx"):
        (tmp_path / file).touch()
    job = tmp_path / "eval.json"
    job.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="robot.urdf"):
        load_config(job)
    (tmp_path / "robot.urdf").touch()
    resolved = load_config(job)
    assert resolved["resolved_policy"]["model"] == str(tmp_path / "model_10000.onnx")
    cmd = task_command(resolved, load_tasks()[task], 5550, tmp_path / "results")
    assert cmd[cmd.index("--backend") + 1] == BACKEND
    assert cmd[cmd.index("--robot") + 1] == REVO2
    manifest_path.write_text("models_dir: repo\n")
    assert load_config(job)["backend"] == "holomotion"
