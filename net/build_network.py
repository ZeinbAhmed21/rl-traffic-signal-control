#!/usr/bin/env python3
"""Build the 2 x 2 SUMO network and write the four-phase signal programs.

Running this script regenerates both committed artefacts:

    net/grid2x2.net.xml   the network (netconvert output)
    net/grid2x2.tll.xml   one eight-state signal program per junction

The signal programs are not netconvert's default ones: this script groups every
turn movement into one of four green stages and writes the state strings itself,
so the controller in rltsc/signals.py knows exactly which stage serves which
movement.

    python net/build_network.py
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import sysconfig
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE / "nodes.nod.xml"
EDGES = HERE / "edges.edg.xml"
NET = HERE / "grid2x2.net.xml"
TLL = HERE / "grid2x2.tll.xml"

# Four green stages per junction, each followed by a yellow clearance stage:
#   0 north-south through and right    1 north-south left
#   2 east-west through and right      3 east-west left
STAGE_NAMES = (
    "NS through and right",
    "NS left",
    "EW through and right",
    "EW left",
)
# Green stages are written with the longest green the controller may use. The
# controller ends a green early by selecting the clearance stage that follows it;
# this duration is the ceiling SUMO itself falls back on if a controller never
# asks to switch.
GREEN_TIME = 60.0
YELLOW_TIME = 3.0
# The additional program cannot reuse the id netconvert already built ("0"), so it
# gets its own id and the environment selects it at start up.
PROGRAM_ID = "adaptive"


def find_binary(name: str) -> str:
    """Locate a SUMO binary, whether SUMO came from pip or from a system install."""
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(sysconfig.get_path("scripts")) / name
    if candidate.exists():
        return str(candidate)
    try:
        from sumolib import checkBinary

        return checkBinary(name)
    except Exception:  # pragma: no cover - only on a broken install
        raise SystemExit(
            f"{name} not found. Install SUMO with: pip install eclipse-sumo traci"
        )


def run_netconvert() -> None:
    cmd = [
        find_binary("netconvert"),
        "--node-files", str(NODES),
        "--edge-files", str(EDGES),
        "--output-file", str(NET),
        "--no-turnarounds", "true",
        "--tls.default-type", "static",
        "--tls.guess", "false",
        "--offset.disable-normalization", "true",
        "--junctions.corner-detail", "5",
    ]
    subprocess.run(cmd, check=True)


def read_net():
    """Return junction coordinates, plain edges and traffic-light link lists."""
    root = ET.parse(NET).getroot()
    nodes = {
        j.get("id"): (float(j.get("x")), float(j.get("y")))
        for j in root.findall("junction")
        if not j.get("id").startswith(":")
    }
    edges = {}
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        edges[edge.get("id")] = {
            "from": edge.get("from"),
            "to": edge.get("to"),
            "lanes": len(edge.findall("lane")),
        }
    links = {}
    for conn in root.findall("connection"):
        tls = conn.get("tl")
        if not tls:
            continue
        links.setdefault(tls, []).append(
            {
                "link_index": int(conn.get("linkIndex")),
                "from": conn.get("from"),
                "to": conn.get("to"),
                "from_lane": int(conn.get("fromLane")),
                "to_lane": int(conn.get("toLane")),
            }
        )
    for tls in links:
        links[tls].sort(key=lambda link: link["link_index"])
    return nodes, edges, links


def classify(nodes, edges, junction, from_edge, to_edge):
    """Name the approach side and the turn of one connection."""
    fx, fy = nodes[edges[from_edge]["from"]]
    jx, jy = nodes[junction]
    tx, ty = nodes[edges[to_edge]["to"]]
    ax, ay = jx - fx, jy - fy          # direction of travel on the approach
    bx, by = tx - jx, ty - jy          # direction of travel after the junction
    delta = math.degrees(math.atan2(ax * by - ay * bx, ax * bx + ay * by))
    if abs(delta) <= 45.0:
        turn = "straight"
    elif delta > 45.0:
        turn = "left" if delta <= 135.0 else "turnaround"
    else:
        turn = "right" if delta >= -135.0 else "turnaround"
    if abs(ax) >= abs(ay):
        approach = "west" if ax > 0 else "east"
    else:
        approach = "south" if ay > 0 else "north"
    return approach, turn


def stage_of(approach: str, turn: str) -> int:
    """Map one movement onto its green stage."""
    if turn == "turnaround":
        raise SystemExit(f"turnaround movement on approach from {approach} is not supported")
    north_south = approach in ("north", "south")
    if north_south:
        return 0 if turn in ("straight", "right") else 1
    return 2 if turn in ("straight", "right") else 3


def build_programs(nodes, edges, links):
    programs = {}
    for tls, tls_links in sorted(links.items()):
        n_links = max(link["link_index"] for link in tls_links) + 1
        stages = [""] * n_links
        movements = {stage: [] for stage in range(4)}
        for link in tls_links:
            approach, turn = classify(nodes, edges, tls, link["from"], link["to"])
            stage = stage_of(approach, turn)
            stages[link["link_index"]] = stage
            movements[stage].append((approach, turn, link["from"], link["to"], link["from_lane"]))
        if any(stage == "" for stage in stages):
            raise SystemExit(f"{tls}: link indexes are not contiguous, cannot build states")
        if any(not movements[stage] for stage in range(4)):
            raise SystemExit(f"{tls}: at least one green stage would serve no movement")

        phases = []
        for stage in range(4):
            green = "".join("G" if s == stage else "r" for s in stages)
            yellow = "".join("y" if s == stage else "r" for s in stages)
            phases.append(
                {"duration": GREEN_TIME, "state": green, "name": STAGE_NAMES[stage], "yellow": False}
            )
            phases.append(
                {
                    "duration": YELLOW_TIME,
                    "state": yellow,
                    "name": STAGE_NAMES[stage] + " clearance",
                    "yellow": True,
                }
            )
        check_program(tls, phases, movements)
        programs[tls] = {"phases": phases, "movements": movements}
    return programs


def check_program(tls, phases, movements):
    """Every movement green in exactly one stage, and stages never mix axes."""
    greens = [phase["state"] for phase in phases if not phase["yellow"]]
    for index in range(len(greens[0])):
        served = sum(1 for state in greens if state[index] == "G")
        if served != 1:
            raise SystemExit(f"{tls}: link {index} is green in {served} stages, expected 1")
    for stage, movement_list in movements.items():
        approaches = {item[0] for item in movement_list}
        turns = {item[1] for item in movement_list}
        same_axis = approaches <= {"north", "south"} or approaches <= {"east", "west"}
        if not same_axis:
            raise SystemExit(f"{tls} stage {stage} mixes approaches {approaches}")
        if "left" in turns and len(turns) > 1:
            raise SystemExit(f"{tls} stage {stage} mixes left turns with {turns}")
        if turns == {"left"} and len(approaches) == 1:
            raise SystemExit(f"{tls} stage {stage} serves a single approach only")


def write_programs(programs):
    root = ET.Element("additional")
    root.append(
        ET.Comment(
            " Signal programs for the 2 x 2 grid, written by net/build_network.py. "
            "Four green stages per junction, each followed by a 3 s yellow clearance. "
        )
    )
    for tls, data in programs.items():
        logic = ET.SubElement(root, "tlLogic", {"id": tls, "type": "static", "programID": PROGRAM_ID, "offset": "0"})
        for phase in data["phases"]:
            attrs = {"duration": f"{phase['duration']:g}", "state": phase["state"], "name": phase["name"]}
            if phase["yellow"]:
                attrs["minDur"] = f"{YELLOW_TIME:g}"
                attrs["maxDur"] = f"{YELLOW_TIME:g}"
            ET.SubElement(logic, "phase", attrs)
    ET.indent(root, space="    ")
    ET.ElementTree(root).write(TLL, encoding="UTF-8", xml_declaration=True)


def summarise(nodes, edges, links, programs):
    print(f"network   {NET.relative_to(HERE.parent)}")
    print(f"programs  {TLL.relative_to(HERE.parent)}")
    print(f"junctions {len(links)}, edges {len(edges)}, entries {sum(1 for e in edges.values() if e['from'] not in links)}")
    for tls, data in programs.items():
        counts = ", ".join(
            f"stage {stage}: {len(data['movements'][stage])} movements" for stage in range(4)
        )
        print(f"  {tls}: {counts}")
    sample = next(iter(programs.values()))["phases"]
    print("  phase order:", " -> ".join(f"{index}:{phase['name']}" for index, phase in enumerate(sample)))


def write_topology(spacing: float, suffix: str) -> None:
    """Write a node and edge file for a grid whose junctions are `spacing` metres apart.

    The default 400 m layout lives in the committed nodes.nod.xml and edges.edg.xml. A
    shorter spacing is what couples the junctions: at 150 m a queue at one junction
    reaches the junction behind it, which is the condition under which neighbouring
    agents have something to coordinate about.
    """
    external = round(0.75 * spacing, 2)
    far = round(spacing * 1.75, 2)
    nodes = ET.Element("nodes")
    nodes.append(ET.Comment(
        f" Four signalised intersections {spacing:g} m apart, written by net/build_network.py with spacing {spacing:g}. "))
    for identifier, (x, y) in {
        "J00": (0.0, 0.0), "J10": (spacing, 0.0), "J01": (0.0, spacing), "J11": (spacing, spacing),
    }.items():
        ET.SubElement(nodes, "node", {"id": identifier, "x": f"{x:.2f}", "y": f"{y:.2f}", "type": "traffic_light"})
    for identifier, (x, y) in {
        "W0": (-external, 0.0), "S0": (0.0, -external), "E1": (far, 0.0), "S1": (spacing, -external),
        "W2": (-external, spacing), "N2": (0.0, far), "E3": (far, spacing), "N3": (spacing, far),
    }.items():
        ET.SubElement(nodes, "node", {"id": identifier, "x": f"{x:.2f}", "y": f"{y:.2f}", "type": "priority"})
    ET.indent(nodes, space="    ")
    nodes_path = HERE / f"nodes{suffix}.nod.xml"
    ET.ElementTree(nodes).write(nodes_path, encoding="UTF-8", xml_declaration=True)

    edges = ET.Element("edges")
    edges.append(ET.Comment(f" Two lanes per direction at 50 km/h, junction spacing {spacing:g} m. "))
    internal = [
        ("J00", "J10"), ("J10", "J00"), ("J00", "J01"), ("J01", "J00"),
        ("J10", "J11"), ("J11", "J10"), ("J01", "J11"), ("J11", "J01"),
    ]
    legs = [
        ("W0", "J00"), ("J00", "W0"), ("S0", "J00"), ("J00", "S0"),
        ("E1", "J10"), ("J10", "E1"), ("S1", "J10"), ("J10", "S1"),
        ("W2", "J01"), ("J01", "W2"), ("N2", "J01"), ("J01", "N2"),
        ("E3", "J11"), ("J11", "E3"), ("N3", "J11"), ("J11", "N3"),
    ]
    for start, end in internal + legs:
        ET.SubElement(edges, "edge", {
            "id": f"{start}_{end}", "from": start, "to": end,
            "numLanes": "2", "speed": "13.89", "priority": "2",
        })
    ET.indent(edges, space="    ")
    ET.ElementTree(edges).write(HERE / f"edges{suffix}.edg.xml", encoding="UTF-8", xml_declaration=True)
    print(f"wrote {nodes_path.name} and edges{suffix}.edg.xml for {spacing:g} m spacing")


def main() -> None:
    global NODES, EDGES, NET, TLL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-netconvert-log", action="store_true")
    parser.add_argument("--spacing", type=float, default=400.0,
                        help="distance between junctions in metres; the committed default is 400")
    parser.add_argument("--suffix", default="", help="suffix for the generated files, e.g. -short")
    args = parser.parse_args()
    if args.spacing != 400.0 or args.suffix:
        write_topology(args.spacing, args.suffix)
        NODES = HERE / f"nodes{args.suffix}.nod.xml"
        EDGES = HERE / f"edges{args.suffix}.edg.xml"
        NET = HERE / f"grid2x2{args.suffix}.net.xml"
        TLL = HERE / f"grid2x2{args.suffix}.tll.xml"
    run_netconvert()
    nodes, edges, links = read_net()
    programs = build_programs(nodes, edges, links)
    write_programs(programs)
    summarise(nodes, edges, links, programs)


if __name__ == "__main__":
    main()
