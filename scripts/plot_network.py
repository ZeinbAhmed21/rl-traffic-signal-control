#!/usr/bin/env python3
"""Draw the network layout to docs/network.png.

    python scripts/plot_network.py
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NET = ROOT / "net" / "grid2x2.net.xml"
OUT = ROOT / "docs" / "network.png"

STAGE_COLOURS = {
    "north_south": "#1f6feb",
    "east_west": "#d1541d",
    "external": "#8a8f98",
}


def axis_of(from_node, to_node, coordinates):
    (ax, ay), (bx, by) = coordinates[from_node], coordinates[to_node]
    return "east_west" if abs(bx - ax) >= abs(by - ay) else "north_south"


def main() -> int:
    root = ET.parse(NET).getroot()
    coordinates = {
        junction.get("id"): (float(junction.get("x")), float(junction.get("y")))
        for junction in root.findall("junction")
        if not junction.get("id").startswith(":")
    }
    signals = {
        junction.get("id")
        for junction in root.findall("junction")
        if junction.get("type") == "traffic_light"
    }

    figure, axes = plt.subplots(figsize=(7.2, 7.2), dpi=200)
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        from_node, to_node = edge.get("from"), edge.get("to")
        inside = from_node in signals and to_node in signals
        colour = STAGE_COLOURS[axis_of(from_node, to_node, coordinates)] if inside else STAGE_COLOURS["external"]
        for lane in edge.findall("lane"):
            points = [tuple(float(value) for value in pair.split(",")) for pair in lane.get("shape").split()]
            axes.plot(*zip(*points), color=colour, linewidth=1.6 if inside else 1.0, alpha=0.95 if inside else 0.6,
                      zorder=2 if inside else 1)

    for identifier, (x, y) in coordinates.items():
        if identifier in signals:
            axes.plot(x, y, marker="s", markersize=11, color="#111827", zorder=3)
            axes.annotate(identifier, (x, y), textcoords="offset points", xytext=(9, 9), fontsize=9, zorder=4)
        else:
            axes.plot(x, y, marker="o", markersize=6, color="#6b7280", zorder=3)
            axes.annotate(identifier, (x, y), textcoords="offset points", xytext=(7, -12), fontsize=7,
                          color="#4b5563", zorder=4)

    axes.set_aspect("equal")
    axes.set_xlabel("x [m]")
    axes.set_ylabel("y [m]")
    axes.set_title("2 x 2 grid: four signalised four-way junctions, two lanes per direction")
    handles = [
        plt.Line2D([], [], color=STAGE_COLOURS["north_south"], linewidth=2, label="north-south corridor"),
        plt.Line2D([], [], color=STAGE_COLOURS["east_west"], linewidth=2, label="east-west corridor"),
        plt.Line2D([], [], color=STAGE_COLOURS["external"], linewidth=1, label="external entry and exit legs"),
    ]
    axes.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
    axes.grid(alpha=0.15, linewidth=0.5)
    figure.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
