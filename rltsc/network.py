"""Topology read from the SUMO network file.

Everything the environment needs to know about the grid comes from the network
itself rather than from hard-coded assumptions: which junction is next to which,
which edges enter a junction, and which compass direction each approach comes
from.
"""

from __future__ import annotations

import heapq
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

COMPASS = ("north", "east", "south", "west")


@dataclass
class Edge:
    id: str
    from_node: str
    to_node: str
    lanes: int
    length: float

    @property
    def lane_ids(self) -> list[str]:
        return [f"{self.id}_{index}" for index in range(self.lanes)]


@dataclass
class Junction:
    id: str
    x: float
    y: float
    incoming: dict[str, str] = field(default_factory=dict)   # compass -> edge id
    outgoing: dict[str, str] = field(default_factory=dict)   # compass -> edge id
    neighbours: dict[str, tuple[str, str]] = field(default_factory=dict)
    # neighbours maps neighbour junction id -> (edge from neighbour, edge to neighbour)
    # left_turns maps approach compass -> (lane that serves the left turn, edge it turns onto)
    left_turns: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def approach_order(self) -> list[str]:
        return [COMPASS[index] for index in range(len(COMPASS)) if COMPASS[index] in self.incoming]

    @property
    def approach_edges(self) -> list[str]:
        return [self.incoming[direction] for direction in self.approach_order]

    @property
    def neighbour_order(self) -> list[str]:
        return sorted(self.neighbours)


class Network:
    """The grid: junctions, edges, approaches and shortest edge routes."""

    def __init__(self, net_file: Path = None):
        if net_file is None:
            from .config import NETWORK_FILE

            net_file = NETWORK_FILE
        self.net_file = Path(net_file)
        self.edges: dict[str, Edge] = {}
        self.coordinates: dict[str, tuple[float, float]] = {}
        self.junctions: dict[str, Junction] = {}
        self._read()

    # ------------------------------------------------------------------ reading
    def _read(self) -> None:
        root = ET.parse(self.net_file).getroot()
        coordinates = {}
        for junction in root.findall("junction"):
            identifier = junction.get("id")
            if identifier.startswith(":"):
                continue
            coordinates[identifier] = (float(junction.get("x")), float(junction.get("y")))
            self.coordinates[identifier] = coordinates[identifier]
            if junction.get("type") == "traffic_light":
                self.junctions[identifier] = Junction(identifier, *coordinates[identifier])
        for edge in root.findall("edge"):
            if edge.get("function") == "internal":
                continue
            self.edges[edge.get("id")] = Edge(
                id=edge.get("id"),
                from_node=edge.get("from"),
                to_node=edge.get("to"),
                lanes=len(edge.findall("lane")),
                length=float(edge.find("lane").get("length")),
            )
        self._attach_approaches(coordinates)
        self._attach_neighbours()
        self._attach_left_turns(root)

    def _attach_approaches(self, coordinates) -> None:
        for edge in self.edges.values():
            target = self.junctions.get(edge.to_node)
            if target is not None:
                fx, fy = coordinates[edge.from_node]
                dx, dy = target.x - fx, target.y - fy
                if abs(dx) >= abs(dy):
                    direction = "east" if dx > 0 else "west"
                else:
                    direction = "north" if dy > 0 else "south"
                target.incoming[direction] = edge.id
            source = self.junctions.get(edge.from_node)
            if source is not None:
                tx, ty = coordinates[edge.to_node]
                dx, dy = tx - source.x, ty - source.y
                if abs(dx) >= abs(dy):
                    direction = "east" if dx > 0 else "west"
                else:
                    direction = "north" if dy > 0 else "south"
                source.outgoing[direction] = edge.id

    def _attach_neighbours(self) -> None:
        for edge in self.edges.values():
            here = self.junctions.get(edge.from_node)
            there = self.junctions.get(edge.to_node)
            if here is None or there is None:
                continue
            back = f"{edge.to_node}_{edge.from_node}"
            if back in self.edges:
                here.neighbours[there.id] = (back, edge.id)

    def _attach_left_turns(self, root) -> None:
        """Which lane serves each approach's left turn, and which edge it turns onto.

        Read from the connection table, so the mapping is whatever the network actually
        built rather than an assumption about lane numbering.
        """
        for connection in root.findall("connection"):
            if connection.get("dir") != "l":
                continue
            junction = self.junctions.get(connection.get("tl"))
            if junction is None:
                continue
            from_edge = connection.get("from")
            for direction, edge_id in junction.incoming.items():
                if edge_id != from_edge:
                    continue
                lane = f"{from_edge}_{connection.get('fromLane')}"
                junction.left_turns[direction] = (lane, connection.get("to"))

    # ------------------------------------------------------------------ queries
    @property
    def signal_ids(self) -> list[str]:
        return sorted(self.junctions)

    def entry_edges(self) -> list[str]:
        """Edges that bring traffic into the grid from outside."""
        return sorted(
            edge.id for edge in self.edges.values() if edge.from_node not in self.junctions
        )

    def exit_edges(self) -> list[str]:
        """Edges that take traffic out of the grid."""
        return sorted(edge.id for edge in self.edges.values() if edge.to_node not in self.junctions)

    def entry_axis(self, edge_id: str) -> str:
        """'east_west' or 'north_south' for an edge, from its direction of travel."""
        edge = self.edges[edge_id]
        ax, ay = self.coordinates[edge.from_node]
        bx, by = self.coordinates[edge.to_node]
        return "east_west" if abs(bx - ax) >= abs(by - ay) else "north_south"

    def route(self, from_edge: str, to_edge: str) -> list[str]:
        """Shortest edge route that starts on from_edge and ends on to_edge."""
        start = self.edges[from_edge].to_node
        goal = self.edges[to_edge].from_node
        if start == goal:
            return [from_edge, to_edge]
        best = {start: 0.0}
        queue = [(0.0, start, [])]
        while queue:
            cost, node, path = heapq.heappop(queue)
            if node == goal:
                return [from_edge] + path + [to_edge]
            if cost > best.get(node, float("inf")):
                continue
            for edge in self.edges.values():
                if edge.from_node != node:
                    continue
                if edge.to_node == self.edges[from_edge].from_node:
                    continue  # never turn back into the entry leg
                step = cost + edge.length
                if step < best.get(edge.to_node, float("inf")):
                    best[edge.to_node] = step
                    heapq.heappush(queue, (step, edge.to_node, path + [edge.id]))
        raise ValueError(f"no route from {from_edge} to {to_edge}")

    def approach_lanes(self, junction_id: str) -> list[str]:
        lanes = []
        for edge_id in self.junctions[junction_id].approach_edges:
            lanes.extend(self.edges[edge_id].lane_ids)
        return lanes


    def signal_lanes(self) -> list[str]:
        lanes = []
        for junction_id in self.signal_ids:
            lanes.extend(self.approach_lanes(junction_id))
        return lanes
