#!/usr/bin/env python3
"""Import manufacturer AR5_07 left/right TCP models and a dual driver assembly.

The output has SDK-native joints, a side-local base root and the manufacturer's
97 mm TCP. Hand/workcell geometry is deliberately not used in this FK/IK model.
This script only reads/writes XML; it does not connect to a robot.
"""

from __future__ import annotations

import argparse
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def convert(source: Path, side: str = "right") -> ET.Element:
    if side not in {"left", "right"}:
        raise ValueError("side must be left or right")
    prefix = side[0]
    manufacturer = ET.parse(source).getroot()
    model = f"AR5-5_07{side[0].upper()}-W4C4A2"
    if manufacturer.get("name") != model:
        raise ValueError(f"Expected manufacturer model {model}, got {manufacturer.get('name')}")
    names = {
        f"{model}_base": f"{prefix}_base_link",
        f"{model}_tcp": f"{prefix}_tcp",
        f"{model}_tcp_joint": f"{prefix}_joint_tcp",
    }
    names.update({f"{model}_link{i}": f"{prefix}_link{i}" for i in range(1, 8)})
    names.update({f"joint{i}": f"{prefix}_joint_{i}" for i in range(1, 8)})
    root = ET.Element("robot", {"name": f"ar507_{side}_tcp"})
    for element in manufacturer:
        if element.tag not in {"link", "joint"} or element.get("name") in {"world", "fixed"}:
            continue
        item = copy.deepcopy(element)
        for node in item.iter():
            for key, value in list(node.attrib.items()):
                node.set(key, names.get(value, value))
        if item.tag == "link":
            for geom in list(item):
                if geom.tag in {"visual", "collision"}:
                    item.remove(geom)
        root.append(item)
    joints = [j for j in root.findall("joint") if j.get("type") != "fixed"]
    if [j.get("name") for j in joints] != [f"{prefix}_joint_{i}" for i in range(1, 8)]:
        raise ValueError("Unexpected manufacturer joint layout")
    tcp = root.find(f"joint[@name='{prefix}_joint_tcp']/origin")
    if tcp is None or [float(v) for v in tcp.get("xyz").split()] != [0.0, 0.0, 0.097]:
        raise ValueError("Unexpected manufacturer TCP: inspect the input before adapting")
    return root


def combine(right_source: Path, left_source: Path, mounts_source: Path) -> ET.Element:
    """Use independent manufacturer chains and explicit site base mounts, without meshes."""
    assembly = ET.parse(mounts_source).getroot()
    root = ET.Element("robot", name="ar507_dual_driver")
    ET.SubElement(root, "link", name="world")
    for side, source in (("left", left_source), ("right", right_source)):
        model = convert(source, side)
        mounts = [
            j
            for j in assembly.findall("joint")
            if j.get("type") == "fixed"
            and j.find("child") is not None
            and j.find("child").get("link") == f"{side[0]}_base_link"
        ]
        if (
            len(mounts) != 1
            or mounts[0].find("parent") is None
            or mounts[0].find("parent").get("link") != "world"
            or mounts[0].find("origin") is None
        ):
            raise ValueError(f"Expected one explicit world-to-{side}-base mount")
        root.extend(copy.deepcopy(list(model)))
        root.append(copy.deepcopy(mounts[0]))
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Manufacturer xacro (right source for --side both)")
    parser.add_argument("--side", choices=("left", "right", "both"), default="right")
    parser.add_argument("--left-source", type=Path)
    parser.add_argument("--mounts-source", type=Path, help="Plain site URDF containing both base mounts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.side == "both":
        if not args.left_source or not args.mounts_source:
            parser.error("--side both requires --left-source and --mounts-source")
        root = combine(args.source, args.left_source, args.mounts_source)
        filename = "ar507_dual_driver.urdf"
    else:
        root = convert(args.source, args.side)
        filename = f"ar507_{args.side}_tcp.urdf"
    args.output = args.output or ROOT / "src/linker_lerobot/assets" / filename
    ET.indent(root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        '<?xml version="1.0"?>\n<!-- Manufacturer-derived AR5_07, kinematics only; see ar507_SOURCE.md. -->\n'
        + ET.tostring(root, encoding="unicode")
        + "\n"
    )
    print(args.output)


if __name__ == "__main__":
    main()
