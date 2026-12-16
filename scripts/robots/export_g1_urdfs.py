"""Export portable descriptions from the two pinned benchmark MJCFs.

Pass the corresponding vendor URDFs for velocity limits, which MJCF omits.
The base is the pelvis. Floating-base poses are supplied by the simulator.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from locomanilab.runtime.hmv2 import DEX3, P1W, PROFILES, REVO2, description


def fmt(v):
    return " ".join(f"{x:.12g}" if abs(x) > 1e-12 else "0" for x in v)


def matrix(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def origin(node, pos, rot):
    ET.SubElement(node, "origin", xyz=fmt(pos), rpy=fmt(Rotation.from_matrix(rot).as_euler("xyz")))


def joint(root, name, parent, child, pos, rot, kind="fixed"):
    node = ET.SubElement(root, "joint", name=name, type=kind)
    ET.SubElement(node, "parent", link=parent)
    ET.SubElement(node, "child", link=child)
    origin(node, pos, rot)
    return node


def export(robot, assets, limits):
    name, folder, _ = PROFILES[robot]
    xml = assets / folder / "robot.xml"
    m = mj.MjModel.from_xml_path(str(xml))
    velocity = {
        j.get("name"): j.find("limit").get("velocity")
        for j in ET.parse(limits).findall("joint")
        if j.find("limit") is not None
    }
    files = {e.get("name"): Path(e.get("file")).name for e in ET.parse(xml).findall("asset/mesh")}
    root = ET.Element("robot", name=name)
    root.append(ET.Comment(" Generated from the pinned humanoid_benchmark MJCF. See docs/holomotion_v2.md. "))
    ET.SubElement(
        ET.SubElement(root, "mujoco"), "compiler", meshdir="meshes", discardvisual="false", inertiafromgeom="false"
    )
    assert not np.any(m.jnt_pos) and not np.any(m.qpos0[7:])
    for i in range(1, m.nbody):
        body = m.body(i)
        node = ET.SubElement(root, "link", name=body.name)
        if m.body_mass[i] > 0:
            inertial = ET.SubElement(node, "inertial")
            origin(inertial, body.ipos, matrix(body.iquat))
            ET.SubElement(inertial, "mass", value=str(m.body_mass[i]))
            xx, yy, zz = map(str, body.inertia)
            ET.SubElement(inertial, "inertia", ixx=xx, iyy=yy, izz=zz, ixy="0", ixz="0", iyz="0")
        for j in np.flatnonzero(m.geom_bodyid == i):
            geom = m.geom(j)
            visual = not (m.geom_contype[j] or m.geom_conaffinity[j])
            tag = ET.SubElement(node, "visual" if visual else "collision", name=f"geom_{j}")
            rot = matrix(geom.quat)
            pos = geom.pos.copy()
            mesh = m.geom_dataid[j]
            if mesh >= 0:
                # MuJoCo compiled meshes use principal axes about the centroid.
                rot = rot @ matrix(m.mesh_quat[mesh]).T
                pos -= rot @ m.mesh_pos[mesh]
            origin(tag, pos, rot)
            shape = ET.SubElement(tag, "geometry")
            size = geom.size
            if mesh >= 0:
                file = files[m.mesh(mesh).name]
                assert (xml.parent / "meshes" / file).is_file()
                ET.SubElement(shape, "mesh", filename="meshes/" + file, scale=fmt(m.mesh_scale[mesh]))
            elif m.geom_type[j] == mj.mjtGeom.mjGEOM_SPHERE:
                ET.SubElement(shape, "sphere", radius=str(size[0]))
            elif m.geom_type[j] == mj.mjtGeom.mjGEOM_CYLINDER:
                ET.SubElement(shape, "cylinder", radius=str(size[0]), length=str(2 * size[1]))
            else:
                assert m.geom_type[j] == mj.mjtGeom.mjGEOM_BOX
                ET.SubElement(shape, "box", size=fmt(2 * size))
            if visual:
                mat = ET.SubElement(tag, "material", name=f"surface_{j}")
                rgba = geom.rgba if m.geom_matid[j] < 0 else m.mat_rgba[m.geom_matid[j]]
                ET.SubElement(mat, "color", rgba=fmt(rgba))
        if i == 1:
            assert body.name == "pelvis"
            continue
        parent = m.body(m.body_parentid[i]).name
        args = (parent, body.name, body.pos, matrix(body.quat))
        if not m.body_jntnum[i]:
            joint(root, body.name + "_fixed", *args)
            continue
        assert m.body_jntnum[i] == 1
        j = m.body_jntadr[i]
        n = m.joint(j).name
        entry = joint(root, n, *args, "revolute")
        ET.SubElement(entry, "axis", xyz=fmt(m.jnt_axis[j]))
        lo, hi = map(str, m.jnt_range[j])
        act = np.flatnonzero(m.actuator_trnid[:, 0] == j).item()
        ET.SubElement(
            entry, "limit", lower=lo, upper=hi, velocity=velocity[n], effort=str(max(abs(m.actuator_ctrlrange[act])))
        )
        for eq in np.flatnonzero(m.eq_obj1id == j):
            assert m.eq_type[eq] == mj.mjtEq.mjEQ_JOINT and not np.any(m.eq_data[eq, 2:5])
            ET.SubElement(
                entry,
                "mimic",
                joint=m.joint(m.eq_obj2id[eq]).name,
                multiplier=str(m.eq_data[eq, 1]),
                offset=str(m.eq_data[eq, 0]),
            )
    cams = {
        m.camera(i).name: (m.body(m.cam_bodyid[i]).name, m.cam_pos[i], matrix(m.cam_quat[i])) for i in range(m.ncam)
    }
    if robot == DEX3:
        for side, (pos, q) in P1W.items():
            cams[f"wrist_{side}_p1w"] = (
                side + "_wrist_yaw_link",
                np.fromstring(pos, sep=" "),
                matrix(np.fromstring(q, sep=" ")),
            )
    for cam, (parent, pos, rot) in cams.items():
        link = cam + "_optical_frame"
        ET.SubElement(root, "link", name=link)
        joint(root, link + "_fixed", parent, link, pos, rot @ np.diag([1, -1, -1]))
    ET.indent(root)
    ET.ElementTree(root).write(description(robot), encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("dex3_limits", type=Path)
    parser.add_argument("revo2_limits", type=Path)
    args = parser.parse_args()
    export(DEX3, args.assets, args.dex3_limits)
    export(REVO2, args.assets, args.revo2_limits)
