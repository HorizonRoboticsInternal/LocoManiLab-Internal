"""Validate the chosen simulation description and add Dex3's two P1w cameras locally."""

from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

from . import DEX3, P1W, PROFILES, description


def model_path(robot):
    from robosuite.utils.mjcf_utils import xml_path_completion

    return Path(xml_path_completion(f"robots/{PROFILES[robot][1]}/robot.xml"))


def export(robot, output):
    folder = Path(output) / PROFILES[robot][0]
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copytree(model_path(robot).parent / "meshes", folder / "meshes")
    return shutil.copy2(description(robot), folder)


@contextmanager
def simulation_robot(robot):
    source = model_path(robot)
    tree = ET.parse(source)
    desc = ET.parse(description(robot))
    names = {j.get("name") for j in desc.findall("joint") if j.get("type") == "revolute"}
    actuators = {a.get("joint") for a in tree.find("actuator")}
    if names != actuators or len(names) != 29 + 2 * PROFILES[robot][2]:
        raise ValueError(f"Actuators in {source.name} do not match {description(robot).name}")
    if robot != DEX3:
        yield
        return
    from robosuite.models.robots.manipulators.g1_robot import G1FloatingBody

    for mesh in tree.findall("asset/mesh"):
        mesh.set("file", str(source.parent / mesh.get("file")))
    for side, (pos, quat) in P1W.items():
        wrist = tree.find(f".//body[@name='{side}_wrist_yaw_link']")
        ET.SubElement(wrist, "camera", name=f"wrist_{side}_p1w", pos=pos, quat=quat, fovy="72")
    with tempfile.TemporaryDirectory(prefix="g1-dex3-") as tmp:
        path = Path(tmp) / "robot.xml"
        tree.write(path)
        # The benchmark attaches both G1 pelvis bodies to the mount above a
        # floor-level free joint. Expose the physical body for the VLA pose.
        from robosuite.models.robots.manipulators.g1_revo2_robot import G1Revo2

        attributes = dict(xml_path=str(path), physical_root_body=G1Revo2.physical_root_body)
        old = {k: G1FloatingBody.__dict__[k] for k in attributes if k in G1FloatingBody.__dict__}
        try:
            for key, value in attributes.items():
                setattr(G1FloatingBody, key, value)
            yield
        finally:
            for key in attributes:
                if key in old:
                    setattr(G1FloatingBody, key, old[key])
                else:
                    delattr(G1FloatingBody, key)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export URDFs and mesh directories to a new location.")
    parser.add_argument("output")
    args = parser.parse_args()
    for robot in PROFILES:
        print(export(robot, args.output))
