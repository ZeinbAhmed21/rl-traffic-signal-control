"""The TraCI environment.

One episode is one SUMO run. The environment exposes, for each of the four
junctions:

    observation   the vector described in observation_layout()
    actions       keep the current green stage, or switch to the next one
    reward        -(alpha * waiting term + beta * queue term)
    step/reset    the usual loop, with one decision every decision_interval seconds

Safety rules live in signals.SafetyLimits and are applied here, so no controller
can shorten a green below the minimum, skip a yellow clearance, or serve two
conflicting stages at once.
"""

from __future__ import annotations

import shutil
import sysconfig
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import EnvConfig, NETWORK_FILE, PROGRAM_FILE, network_files
from .demand import build_demand
from .network import Network
from .signals import (
    ACTION_NAMES,
    GREEN_PHASE_INDEX,
    KEEP,
    PROGRAM_ID,
    PROGRAM_PHASE_COUNT,
    SKIP,
    STAGE_COUNT,
    SWITCH,
    SafetyLimits,
    next_stage,
    phase_of_stage,
    skip_target,
    stage_of_phase,
)


def find_sumo_binary(gui: bool = False) -> str:
    """Locate sumo or sumo-gui, for a pip install or a system install."""
    name = "sumo-gui" if gui else "sumo"
    found = shutil.which(name)
    if found:
        return found
    found = shutil.which(name, path=sysconfig.get_path("scripts"))
    if found:
        return found
    try:
        from sumolib import checkBinary
    except ImportError:
        pass
    else:
        found = shutil.which(checkBinary(name))
        if found:
            return found
    raise RuntimeError(f"{name} was not found. Install the packages in requirements.txt.")



class TrafficSignalEnv:
    """A four-agent traffic signal environment backed by one SUMO process."""

    def __init__(self, config: EnvConfig | None = None, workdir: Path | str | None = None,
                 network: Network | None = None):
        self.config = config or EnvConfig()
        self.net_file, self.program_file = network_files(self.config.network)
        self.network = network or Network(self.net_file)
        self.agents = self.network.signal_ids
        self.workdir = (Path(workdir) if workdir is not None else Path.cwd() / "runs").resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)

        self.limits = SafetyLimits(
            min_green=self.config.min_green,
            max_green=self.config.max_green,
            yellow_time=self.config.yellow_time,
        )
        self._signal_lanes = self.network.signal_lanes()
        self._approach_lanes = {agent: self.network.approach_lanes(agent) for agent in self.agents}
        self._neighbour_slots = max(len(self.network.junctions[a].neighbours) for a in self.agents)
        self.observation_size = (
            2 * 4                      # queue and waiting time per approach
            + STAGE_COUNT              # current green stage, one-hot
            + 1                        # elapsed green
            + 2 * self._neighbour_slots  # neighbouring queues, in and out
            + (4 if self.config.turn_features else 0)  # left-turn queues per approach
        )
        self.action_size = 3 if self.config.skip_stages else 2

        self._traci = None
        self.time = 0.0
        self._phase: dict[str, int] = {}
        self._switched: dict[str, bool] = {}
        self._phase_start: dict[str, float] = {}
        # stage a switch is heading for while the yellow clearance runs; None when the
        # program's own order is already the answer
        self._target_stage: dict[str, int | None] = {}
        self._route_cache: dict[str, list[str]] = {}
        self.queue_samples: list[tuple[float, float]] = []
        self.episode_info: dict = {}

    # ------------------------------------------------------------------ helpers
    @property
    def traci(self):
        if self._traci is None:
            raise RuntimeError("call reset() before using the environment")
        return self._traci

    def observation_layout(self) -> list[str]:
        """Names of the observation entries, in order."""
        names = []
        for direction in ("north", "east", "south", "west"):
            names.append(f"queue_{direction}")
        for direction in ("north", "east", "south", "west"):
            names.append(f"waiting_{direction}")
        for stage in range(STAGE_COUNT):
            names.append(f"stage_{stage}")
        names.append("green_elapsed")
        for slot in range(self._neighbour_slots):
            names.append(f"neighbour_{slot}_incoming_queue")
            names.append(f"neighbour_{slot}_outgoing_queue")
        if self.config.turn_features:
            for direction in ("north", "east", "south", "west"):
                names.append(f"left_queue_{direction}")
        return names

    def green_elapsed(self, agent: str) -> float:
        """Seconds the current green stage has been running (0 during yellow)."""
        if stage_of_phase(self._phase[agent]) is None:
            return 0.0
        return self.time - self._phase_start[agent]

    def current_stage(self, agent: str) -> int | None:
        return stage_of_phase(self._phase[agent])

    def legal_actions(self, agent: str) -> tuple[int, ...]:
        return self.limits.legal_actions(self.green_elapsed(agent), self.config.skip_stages)

    # ------------------------------------------------------------------- episode
    def reset(self, seed: int | None = None, profile: str | None = None):
        """Start a new episode and return the first observations."""
        if seed is not None or profile is not None:
            self.config = self.config.with_overrides(seed=seed, profile=profile)
        self.close()

        cfg = self.config
        stem = f"{cfg.profile}-seed{cfg.seed}"
        routes = self.workdir / f"{stem}.rou.xml"
        tripinfo = self.workdir / f"{stem}.tripinfo.xml"
        statistics = self.workdir / f"{stem}.statistics.xml"
        sumocfg = self.workdir / f"{stem}.sumocfg"

        demand = build_demand(self.network, cfg.profile, cfg.seed, cfg.duration, routes)
        self._write_config(sumocfg, routes, tripinfo, statistics)

        import traci

        traci.start([find_sumo_binary(cfg.gui), "-c", str(sumocfg)], port=cfg.port)
        self._traci = traci
        self.time = traci.simulation.getTime()

        for agent in self.agents:
            traci.trafficlight.setProgram(agent, PROGRAM_ID)
            active = traci.trafficlight.getProgram(agent)
            logics = {logic.programID: logic for logic in traci.trafficlight.getAllProgramLogics(agent)}
            if active not in logics:
                raise RuntimeError(f"{agent}: program {active!r} is not available")
            phases = logics[active].phases
            if len(phases) != PROGRAM_PHASE_COUNT:
                raise RuntimeError(
                    f"{agent} is running a {len(phases)} phase program; "
                    f"{self.program_file.name} should have been loaded as an additional file"
                )
            longest_green = max(phases[index].duration for index in GREEN_PHASE_INDEX)
            if self.config.max_green > longest_green:
                raise RuntimeError(
                    f"max_green {self.config.max_green:g} s exceeds the {longest_green:g} s "
                    f"green written in {self.program_file.name}"
                )
            traci.trafficlight.setPhase(agent, GREEN_PHASE_INDEX[0])
            self._phase[agent] = GREEN_PHASE_INDEX[0]
            self._phase_start[agent] = self.time
            self._target_stage[agent] = None
        self._route_cache = {}

        self.queue_samples = []
        self.episode_info = {
            "demand": demand,
            "tripinfo": str(tripinfo),
            "statistics": str(statistics),
            "sumocfg": str(sumocfg),
            "seed": cfg.seed,
            "profile": cfg.profile,
            "duration": cfg.duration,
            "burn_in": cfg.burn_in,
            "decision_interval": cfg.decision_interval,
            "network": cfg.network,
            "min_green": cfg.min_green,
            "max_green": cfg.max_green,
            "yellow_time": cfg.yellow_time,
        }
        return self._observations(self._lane_stats()), self.episode_info

    def step(self, actions: dict[str, int]):
        """Apply one action per agent, advance one decision interval, observe again."""
        cfg = self.config
        if self.time >= cfg.duration:
            raise RuntimeError("episode finished; call reset()")

        self._switched = {agent: False for agent in self.agents}
        for agent in self.agents:
            self._apply_action(agent, actions.get(agent, KEEP))
        self._advance(cfg.decision_interval)

        stats = self._lane_stats()
        observations = self._observations(stats)
        rewards = {agent: self._reward(agent, stats) for agent in self.agents}
        if cfg.team_weight > 0.0:
            # cooperative variant: every junction is paid partly for the network's own
            # average, so a decision that helps a neighbour is worth something to the
            # junction that takes it
            shared = sum(rewards.values()) / len(rewards)
            weight = min(1.0, max(0.0, cfg.team_weight))
            rewards = {
                agent: (1.0 - weight) * value + weight * shared
                for agent, value in rewards.items()
            }
        self.queue_samples.append(
            (self.time, sum(stats[lane][0] for lane in self._signal_lanes) / len(self._signal_lanes))
        )
        done = self.time >= cfg.duration
        info = {"time": self.time, "phases": dict(self._phase), "done": done}
        return observations, rewards, done, info

    def close(self) -> None:
        if self._traci is not None:
            try:
                self._traci.close()
            finally:
                self._traci = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    # ------------------------------------------------------------------ internals
    def _write_config(self, path: Path, routes: Path, tripinfo: Path, statistics: Path) -> None:
        cfg = self.config
        root = ET.Element("configuration")
        ET.SubElement(root, "input").extend(
            [
                ET.Element("net-file", {"value": str(self.net_file)}),
                ET.Element("route-files", {"value": str(routes)}),
                ET.Element("additional-files", {"value": str(self.program_file)}),
            ]
        )
        ET.SubElement(root, "time").extend(
            [
                ET.Element("begin", {"value": "0"}),
                ET.Element("end", {"value": f"{cfg.duration:g}"}),
                ET.Element("step-length", {"value": "1"}),
            ]
        )
        ET.SubElement(root, "processing").extend(
            [
                ET.Element("time-to-teleport", {"value": "300"}),
                ET.Element("collision.action", {"value": "warn"}),
                ET.Element("ignore-route-errors", {"value": "false"}),
            ]
        )
        ET.SubElement(root, "output").extend(
            [
                ET.Element("tripinfo-output", {"value": str(tripinfo)}),
                ET.Element("statistic-output", {"value": str(statistics)}),
            ]
        )
        ET.SubElement(root, "random_number").extend([ET.Element("seed", {"value": str(cfg.seed)})])
        ET.SubElement(root, "report").extend(
            [
                ET.Element("no-step-log", {"value": "true"}),
                ET.Element("duration-log.statistics", {"value": "false"}),
            ]
        )
        if cfg.gui:
            gui_only = ET.SubElement(root, "gui_only")
            gui_only.append(ET.Element("start", {"value": "true"}))
            if cfg.gui_settings:
                gui_only.append(ET.Element("gui-settings-file", {"value": str(cfg.gui_settings)}))
        ET.indent(root, space="    ")
        ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)

    def _apply_action(self, agent: str, action: int) -> None:
        """Translate one action into a signal change, under the safety rules."""
        if stage_of_phase(self._phase[agent]) is None:
            return  # mid clearance, the program finishes it by itself
        elapsed = self.green_elapsed(agent)
        action = self.limits.apply(action, elapsed, self.config.skip_stages)
        phase = self._phase[agent]
        if action == KEEP:
            return  # the green simply continues
        self._switched[agent] = True
        stage = stage_of_phase(phase)
        # select this stage's clearance phase: the program then moves on by itself once
        # the yellow has run its fixed time, and _advance redirects it when the request
        # was a skip
        self._target_stage[agent] = skip_target(stage) if action == SKIP else None
        self.traci.trafficlight.setPhase(agent, phase + 1)

    def _advance(self, seconds: float) -> None:
        steps = int(round(seconds))
        for _ in range(steps):
            # a pending skip is applied at the last second of the clearance, so the target
            # stage opens exactly when the yellow would have ended and the stage that is
            # being skipped is never green
            for agent in self.agents:
                target = self._target_stage.get(agent)
                if target is None:
                    continue
                if stage_of_phase(self._phase[agent]) is not None:
                    continue
                if self.time - self._phase_start[agent] < self.limits.yellow_time - 1e-9:
                    continue
                self.traci.trafficlight.setPhase(agent, phase_of_stage(target))
                self._target_stage[agent] = None
            self.traci.simulationStep()
            self.time = self.traci.simulation.getTime()
            for agent in self.agents:
                phase = self.traci.trafficlight.getPhase(agent)
                if phase != self._phase[agent]:
                    self._phase[agent] = phase
                    self._phase_start[agent] = self.time - 1.0

    def _lane_stats(self) -> dict[str, tuple[int, int, float]]:
        """Halting vehicles, vehicles and accumulated waiting time per approach lane."""
        traci = self.traci
        return {
            lane: (
                traci.lane.getLastStepHaltingNumber(lane),
                traci.lane.getLastStepVehicleNumber(lane),
                traci.lane.getWaitingTime(lane),
            )
            for lane in self._signal_lanes
        }

    def _observations(self, stats) -> dict[str, list[float]]:
        return {agent: self._observation(agent, stats) for agent in self.agents}

    def _observation(self, agent: str, stats) -> list[float]:
        cfg = self.config
        junction = self.network.junctions[agent]
        queues, waits = [], []
        for edge_id in junction.approach_edges:
            lanes = self.network.edges[edge_id].lane_ids
            queues.append(sum(stats[lane][0] for lane in lanes))
            waits.append(sum(stats[lane][2] for lane in lanes))

        stage = self.current_stage(agent)
        one_hot = [0.0] * STAGE_COUNT
        if stage is not None:
            one_hot[stage] = 1.0
        elapsed = self.green_elapsed(agent) / cfg.max_green

        neighbour_features = []
        for neighbour in (junction.neighbour_order if cfg.neighbour_features else []):
            incoming_edge, outgoing_edge = junction.neighbours[neighbour]
            for edge_id in (incoming_edge, outgoing_edge):
                edge = self.network.edges[edge_id]
                total = sum(stats[lane][0] for lane in edge.lane_ids)
                neighbour_features.append(min(total / edge.lanes / cfg.queue_norm, 3.0))
        neighbour_features.extend([0.0] * (2 * self._neighbour_slots - len(neighbour_features)))

        return [
            min(queue / cfg.queue_norm, 3.0) for queue in queues
        ] + [
            min(wait / cfg.wait_norm, 3.0) for wait in waits
        ] + one_hot + [min(elapsed, 1.0)] + neighbour_features + (
            self._left_turn_queues(junction) if cfg.turn_features else []
        )

    def _left_turn_queues(self, junction) -> list[float]:
        """Vehicles waiting to turn left, per approach, normalised like the other queues.

        Read from the lane that serves the left turn, counting only the vehicles whose
        route actually turns there, so the entry says what the protected left-turn stage
        would serve if it were given a green.
        """
        traci = self.traci
        norm = self.config.queue_norm
        values = []
        for direction in junction.approach_order:
            lane, target = junction.left_turns.get(direction, (None, None))
            if lane is None:
                values.append(0.0)
                continue
            waiting = 0
            for vehicle in traci.lane.getLastStepVehicleIDs(lane):
                if traci.vehicle.getSpeed(vehicle) > 0.1:
                    continue
                route = self._route_cache.get(vehicle)
                if route is None:
                    route = list(traci.vehicle.getRoute(vehicle))
                    self._route_cache[vehicle] = route
                index = traci.vehicle.getRouteIndex(vehicle)
                if 0 <= index < len(route) - 1 and route[index + 1] == target:
                    waiting += 1
            values.append(min(waiting / norm, 3.0))
        return values

    def spillback_weight(self, agent: str) -> float:
        """How hard this junction is charged for the queue it pushes downstream."""
        weights = self.config.spillback
        if not weights:
            return 0.0
        return float(weights[self.agents.index(agent)])

    def _spillback(self, agent: str, stats=None) -> float:
        """Queued vehicles on the links leaving this junction, per lane.

        These lanes are not approach lanes, so they are not in the per-step lane
        statistics; they are read directly, which is eight extra queries per step.
        """
        junction = self.network.junctions[agent]
        total, lanes = 0.0, 0
        for edge_id in junction.outgoing.values():
            edge = self.network.edges[edge_id]
            total += sum(self.traci.lane.getLastStepHaltingNumber(lane) for lane in edge.lane_ids)
            lanes += edge.lanes
        return total / max(1, lanes)

    def _reward(self, agent: str, stats) -> float:
        cfg = self.config
        lanes = self._approach_lanes[agent]
        halting = sum(stats[lane][0] for lane in lanes)
        vehicles = sum(stats[lane][1] for lane in lanes)
        waiting = sum(stats[lane][2] for lane in lanes)
        queue_term = (halting / len(lanes)) / cfg.queue_norm
        wait_term = (waiting / max(1, vehicles)) / cfg.wait_norm
        spillback_term = (self._spillback(agent, stats) / cfg.queue_norm) * self.spillback_weight(agent)
        cost = cfg.switch_cost if self._switched.get(agent) else 0.0
        return -(cfg.alpha * wait_term + cfg.beta * queue_term + spillback_term + cost)
