const DATA = __DATA__;
const NAMES = Object.keys(DATA.controllers);
const nodes = DATA.network.nodes;
const svgNS = "http://www.w3.org/2000/svg";

// duotone inks for the four stages, plus the clearance tone
// four printed stage inks, checked to stay apart under protanopia and deuteranopia
const STAGE = ["#526d7a", "#617042", "#5f5591", "#60393f"];
const CLEARANCE = "#8d8579";
const PAPER = "#f4efe4";
const INK = "#2a2521";
const TERRACOTTA = "#9c5b43";
// queue load -> fill: paper, ochre, terracotta, deep madder
const RAMP = [[0, [244, 239, 228]], [0.45, [211, 168, 106]], [0.75, [156, 91, 67]], [1, [109, 51, 39]]];
const SIZES = {
  wide: {radius: 54, idSize: 24, stageSize: 24, queueSize: 31, vehicle: 9},
  phone: {radius: 62, idSize: 32, stageSize: 30, queueSize: 38, vehicle: 12},
};
const sized = () => (window.matchMedia("(max-width: 619px)").matches ? SIZES.phone : SIZES.wide);

// frame the plate on the drawing itself, so the network fills the column instead of floating in it
const VIEWBOX = (() => {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const polyline of DATA.network.edges) {
    for (const [x, y] of polyline) {
      minX = Math.min(minX, x); minY = Math.min(minY, y);
      maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
    }
  }
  const pad = 52;
  return `${(minX - pad).toFixed(0)} ${(minY - pad).toFixed(0)} ` +
         `${(maxX - minX + 2 * pad).toFixed(0)} ${(maxY - minY + 2 * pad).toFixed(0)}`;
})();

function el(name, attrs) {
  const node = document.createElementNS(svgNS, name);
  for (const key in attrs) node.setAttribute(key, attrs[key]);
  return node;
}
function label(x, y, size, fill, family, weight) {
  return el("text", {x: x, y: y, "text-anchor": "middle", "font-family": family,
                     "font-size": size, fill: fill, "font-weight": weight || 600});
}
const MONO = "DejaVu Sans Mono, ui-monospace, Menlo, Consolas, monospace";
const SANS = "Carlito, DejaVu Sans, Helvetica, Arial, sans-serif";
const SERIF = "Caladea, Century Schoolbook L, DejaVu Serif, Georgia, serif";

function queueColour(load) {
  for (let i = 1; i < RAMP.length; i++) {
    if (load <= RAMP[i][0]) {
      const [a, ca] = RAMP[i - 1], [b, cb] = RAMP[i];
      const t = (load - a) / (b - a);
      const c = ca.map((v, k) => Math.round(v + (cb[k] - v) * t));
      return `rgb(${c[0]},${c[1]},${c[2]})`;
    }
  }
  return "rgb(109,51,39)";
}

let plateNumber = 0;
function buildPanel(name, size) {
  const controller = DATA.controllers[name];
  const panel = document.createElement("div");
  panel.className = "panel";
  plateNumber += 1;
  const plate = plateNumber;
  panel.innerHTML = `<div class="panel-head"><h2>${controller.label}</h2>
    <span class="tag">${controller.frames.length} frames</span></div>`;

  const svg = el("svg", {viewBox: VIEWBOX, role: "img",
                         "aria-label": controller.label + " replay"});
  const defs = el("defs", {});
  const hatch = el("pattern", {id: "hatch-" + plate, width: 8, height: 8,
                               patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  hatch.appendChild(el("line", {x1: 0, y1: 0, x2: 0, y2: 8, stroke: INK, "stroke-width": 1.6}));
  defs.appendChild(hatch);
  svg.appendChild(defs);

  // roads as an engraving: a pale casing with a single ink centre line
  for (const polyline of DATA.network.edges) {
    const points = polyline.map(p => p.join(",")).join(" ");
    svg.appendChild(el("polyline", {points: points, fill: "none", stroke: "#e6dcc9",
                                    "stroke-width": 13, "stroke-linejoin": "round"}));
    svg.appendChild(el("polyline", {points: points, fill: "none", stroke: "#8a8073",
                                    "stroke-width": 1.2, "stroke-linejoin": "round"}));
  }

  const junctionNodes = {};
  for (const id of DATA.meta.junctions) {
    const [x, y] = nodes[id];
    const circle = el("circle", {cx: x, cy: y, r: size.radius, fill: PAPER,
                                 stroke: INK, "stroke-width": 1.5});
    const shade = el("circle", {cx: x, cy: y, r: size.radius, fill: `url(#hatch-${plate})`, opacity: 0});
    const inner = el("circle", {cx: x, cy: y, r: size.radius - 5, fill: "none",
                                stroke: "#c2b5a0", "stroke-width": 0.8});
    const arc = el("circle", {cx: x, cy: y, r: size.radius + 8, fill: "none", stroke: TERRACOTTA,
                              "stroke-width": 3.5, "stroke-dasharray": "0 999",
                              transform: `rotate(-90 ${x} ${y})`});
    const queueText = label(x, y + size.queueSize * 0.34, size.queueSize, INK, SERIF, 600);
    const stageText = label(x, y + size.radius + size.stageSize + 8, size.stageSize * 0.78, INK, SANS, 700);
    stageText.setAttribute("letter-spacing", "1.4");
    const idText = label(x, y - size.radius - 12, size.idSize, "#4b443c", MONO, 600);
    idText.textContent = id;
    svg.appendChild(circle); svg.appendChild(shade); svg.appendChild(inner);
    svg.appendChild(arc); svg.appendChild(stageText); svg.appendChild(queueText);
    junctionNodes[id] = {circle, shade, arc, queueText, stageText, idText};
  }

  const vehicles = el("g", {});
  svg.appendChild(vehicles);
  const most = Math.max(...controller.frames.map(f => f.vehicles.length));
  const pool = [];
  for (let i = 0; i < most; i++) {
    const dot = el("circle", {r: size.vehicle, fill: INK, stroke: PAPER, "stroke-width": 1.2,
                              visibility: "hidden"});
    vehicles.appendChild(dot);
    pool.push(dot);
  }
  const labels = el("g", {});
  svg.appendChild(labels);
  for (const id of DATA.meta.junctions) labels.appendChild(junctionNodes[id].idText);

  const plateBlock = document.createElement("div");
  plateBlock.className = "plate";
  plateBlock.appendChild(svg);
  const caption = document.createElement("div");
  caption.className = "plate-caption";
  caption.innerHTML = `<b>Plate ${plate}</b><span>recorded every 10 s</span>`;
  plateBlock.appendChild(caption);
  panel.appendChild(plateBlock);

  const readouts = document.createElement("div");
  readouts.className = "readouts";
  readouts.innerHTML = `<div class="readout wait"><span class="label">waiting time per vehicle</span>
      <span class="figure"><span data-wait>&ndash;</span><span class="unit">s</span></span></div>
    <div class="readout queue"><span class="label">vehicles queued per junction</span>
      <span class="figure"><span data-queue>&ndash;</span><span class="unit">veh</span></span></div>`;
  panel.appendChild(readouts);
  return {panel, pool, junctionNodes, size, wait: readouts.querySelector("[data-wait]"),
          queue: readouts.querySelector("[data-queue]")};
}

const grid = document.getElementById("grid");
const scrub = document.getElementById("scrub");
let cards = {};
let index = 0;

function build(size) {
  grid.innerHTML = "";
  cards = {};
  plateNumber = 0;
  for (const name of NAMES) {
    const built = buildPanel(name, size);
    cards[name] = built;
    grid.appendChild(built.panel);
  }
}

function draw(at) {
  index = at;
  for (const name of NAMES) {
    const frame = DATA.controllers[name].frames[at];
    const view = cards[name];
    // only attributes change per frame: no nodes are created or thrown away
    for (let i = 0; i < view.pool.length; i++) {
      const dot = view.pool[i];
      const position = frame.vehicles[i];
      if (!position) { dot.setAttribute("visibility", "hidden"); continue; }
      dot.setAttribute("visibility", "visible");
      dot.setAttribute("cx", position[0]);
      dot.setAttribute("cy", position[1]);
    }
    for (const id of DATA.meta.junctions) {
      const junction = frame.junctions[id];
      const target = view.junctionNodes[id];
      const load = Math.min(1, junction.queue / 3);
      target.circle.setAttribute("fill", queueColour(load));
      target.shade.setAttribute("opacity", load > 0.62 ? 0.3 : 0);
      const colour = junction.stage < 0 ? CLEARANCE : STAGE[junction.stage];
      target.circle.setAttribute("stroke", colour);
      target.circle.setAttribute("stroke-width", 2.4 + 3.4 * load);
      const circumference = 2 * Math.PI * (view.size.radius + 8);
      target.arc.setAttribute("stroke-dasharray", `${(load * circumference).toFixed(1)} ${circumference.toFixed(1)}`);
      target.arc.setAttribute("stroke", load > 0.62 ? TERRACOTTA : "#b9ab95");
      target.queueText.textContent = junction.queue.toFixed(1);
      target.queueText.setAttribute("fill", load > 0.55 ? "#f8f4ec" : INK);
      target.stageText.textContent = junction.stage < 0 ? "CLEARANCE" : `STAGE ${junction.stage}`;
      target.stageText.setAttribute("fill", colour);
    }
    view.wait.textContent = frame.wait.toFixed(1);
    view.queue.textContent = frame.queue.toFixed(1);
  }
  const frame = DATA.controllers[NAMES[0]].frames[at];
  document.getElementById("clock").innerHTML = frame.t + "<small>s</small>";
  document.getElementById("frame-count").textContent = `frame ${at + 1} / ${frames}`;
  scrub.value = String(at);
  scrub.setAttribute("aria-valuetext", `${frame.t} seconds, frame ${at + 1} of ${frames}`);
}

const frames = Math.min(...NAMES.map(n => DATA.controllers[n].frames.length));
scrub.max = String(frames - 1);
build(sized());

document.getElementById("meta-demand").textContent = DATA.meta.profile;
document.getElementById("meta-seed").textContent = DATA.meta.seed;
document.getElementById("meta-duration").textContent = DATA.meta.duration + " s";
document.getElementById("meta-frames").textContent = frames;

const playButton = document.getElementById("play");
let playing = false, timer = null;
const STEP_MS = 110;

function setPlaying(next) {
  playing = next;
  playButton.textContent = playing ? "Pause" : "Play";
  playButton.classList.toggle("primary", !playing);
  playButton.setAttribute("aria-pressed", String(playing));
  clearInterval(timer);
  if (playing) {
    // one step per interval, and a step only moves existing nodes: no page re-render
    timer = setInterval(() => draw((index + 1) % frames), STEP_MS);
  }
}

playButton.addEventListener("click", () => setPlaying(!playing));
playButton.setAttribute("aria-pressed", "false");
scrub.addEventListener("input", (event) => {
  if (playing) setPlaying(false);
  draw(Number(event.target.value));
});

document.addEventListener("keydown", (event) => {
  if (event.target.tagName === "INPUT") return;
  if (event.code === "Space") { event.preventDefault(); setPlaying(!playing); }
  if (event.key === "ArrowRight") { event.preventDefault(); setPlaying(false); draw(Math.min(frames - 1, index + 1)); }
  if (event.key === "ArrowLeft") { event.preventDefault(); setPlaying(false); draw(Math.max(0, index - 1)); }
});

// a real phone layout means redrawing the plates at phone scale, not scaling the wide ones
let resizeTimer = null, phone = sized() === SIZES.phone;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if ((sized() === SIZES.phone) !== phone) { phone = !phone; build(sized()); draw(index); }
  }, 180);
});

const startParam = new URLSearchParams(location.search).get("frame");
const start = startParam === null ? 0 : Math.min(frames - 1, Math.max(0, Number(startParam)));
draw(start);

const picks = document.getElementById("picks");
const decisionBox = document.getElementById("decision");
const bars = document.getElementById("bars");
const reading = document.getElementById("reading");
const specimenNo = document.getElementById("specimen-no");

function row(k, v, big) {
  return `<div class="row${big ? " big" : ""}"><span class="k">${k}</span><span class="v">${v}</span></div>`;
}

function showDecision(number) {
  const decision = DATA.decisions[number];
  [...picks.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === number)));
  specimenNo.textContent = String(number + 1).padStart(2, "0");
  decisionBox.innerHTML =
    row("junction and time", decision.label) +
    row("stage served", `${decision.stage} &middot; held ${decision.green} s`) +
    row("queues n / e / s / w", decision.queues.join(" / ")) +
    row("p(switch)", decision.probability.toFixed(2), true) +
    row("action taken", decision.action);

  const rows = decision.rows;
  const limit = Math.max(...rows.map(r => Math.abs(r[1]))) * 1.15 || 1;
  bars.innerHTML = rows.map(([name, value]) => {
    const share = Math.min(50, Math.abs(value) / limit * 50);
    const style = value >= 0 ? `left:50%;width:${share}%` : `right:50%;width:${share}%`;
    return `<div class="bar-row"><span class="bar-name">${name}</span>
      <span class="bar-track"><i class="bar-fill ${value >= 0 ? "pos" : "neg"}" style="${style}"></i></span>
      <span class="bar-val">${value >= 0 ? "+" : ""}${value.toFixed(3)}</span></div>`;
  }).join("");

  const stageTotal = rows.filter(r => r[0].startsWith("stage_")).reduce((s, r) => s + r[1], 0);
  const demandTotal = rows.filter(r => r[0].startsWith("queue") || r[0].startsWith("waiting"))
    .reduce((s, r) => s + r[1], 0);
  const neighbourTotal = rows.filter(r => r[0].startsWith("neighbour")).reduce((s, r) => s + r[1], 0);
  reading.innerHTML =
    `Across these eight entries: the stage one-hot carries <b>${stageTotal.toFixed(3)}</b>, queues and ` +
    `waiting times <b>${demandTotal.toFixed(3)}</b>, neighbour queues <b>${neighbourTotal.toFixed(3)}</b>. ` +
    `One decision is not the policy; the aggregate picture is in the explainability page.`;
}

DATA.decisions.forEach((decision, i) => {
  const button = document.createElement("button");
  button.innerHTML = `<span class="no">${String(i + 1).padStart(2, "0")}</span>${decision.label}`;
  button.addEventListener("click", () => showDecision(i));
  picks.appendChild(button);
});
showDecision(0);
