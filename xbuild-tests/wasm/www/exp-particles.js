// Particles: a robot with a wrong clock, found with and without a Kalman filter in each particle.
// Channels and summary: see `src/particles.rs`.

import { Scope, batch, color, knobs, markBest, num, onTheme, playback, readout, timeAxis } from "./lab.js";

const DOTS = 250; // dots per filter that show its belief
const CH = { truth: 0, estimate: 2, error: 6, cloud: 8, count: 8 + 4 * DOTS };
const BEACONS = [-3, 0, 3]; // x in metres, on the line y = 0
const HALF_VIEW = 7; // metres from the centre of a map to its edge
const FILTERS = [
  { id: "pt-map0", color: "--c1", name: "All five values sampled" },
  { id: "pt-map1", color: "--c2", name: "Clock in a Kalman filter" },
];

/** Draws the belief, the estimate and the truth of one filter at step `now`. */
function drawMap(canvas, { channel }, index, now) {
  const { clientWidth: width, clientHeight: height } = canvas;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const scale = Math.min(width, height) / (2 * HALF_VIEW);
  const project = (x, y) => [width / 2 + x * scale, height / 2 - y * scale];

  // A 1 m grid, with the line of the beacons.
  ctx.lineWidth = 1;
  for (let i = -HALF_VIEW; i <= HALF_VIEW; i++) {
    ctx.strokeStyle = color(i === 0 ? "--grid-strong" : "--grid");
    ctx.beginPath();
    ctx.moveTo(...project(-HALF_VIEW, i));
    ctx.lineTo(...project(HALF_VIEW, i));
    ctx.stroke();
    ctx.strokeStyle = color("--grid");
    ctx.beginPath();
    ctx.moveTo(...project(i, -HALF_VIEW));
    ctx.lineTo(...project(i, HALF_VIEW));
    ctx.stroke();
  }

  ctx.fillStyle = color("--meas");
  for (const x of BEACONS) {
    const [px, py] = project(x, 0);
    ctx.fillRect(px - 4, py - 4, 8, 8);
  }

  const { color: name } = FILTERS[index];
  ctx.fillStyle = color(name);
  ctx.globalAlpha = 0.35;
  const base = CH.cloud + 2 * DOTS * index;
  for (let dot = 0; dot < DOTS; dot++) {
    ctx.beginPath();
    ctx.arc(...project(channel(base + dot)[now], channel(base + DOTS + dot)[now]), 2, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  const [x, y] = [channel(CH.truth), channel(CH.truth + 1)];
  ctx.strokeStyle = ctx.fillStyle = color("--truth");
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 3]);
  ctx.beginPath();
  for (let i = 0; i <= now; i++) ctx.lineTo(...project(x[i], y[i]));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.arc(...project(x[now], y[now]), 5, 0, 2 * Math.PI);
  ctx.fill();

  // The estimate is a cross, so it stays visible on top of the dots and the robot.
  const [ex, ey] = project(...[0, 1].map((axis) => channel(CH.estimate + 2 * index + axis)[now]));
  ctx.strokeStyle = color("--ink");
  ctx.beginPath();
  ctx.moveTo(ex - 8, ey);
  ctx.lineTo(ex + 8, ey);
  ctx.moveTo(ex, ey - 8);
  ctx.lineTo(ex, ey + 8);
  ctx.stroke();
}

export async function start(section) {
  const lab = await batch("particles", CH.count, section);
  const maps = FILTERS.map(({ id }) => document.getElementById(id));
  const error = new Scope(document.getElementById("pt-error"), { ratio: 0.26, minHeight: 150, maxHeight: 230, xLabel: "t (s)" });
  const timeInput = document.getElementById("pt-time");
  const read = knobs(
    {
      "pt-count": (v) => String(v),
      "pt-sigma": (v) => `${v.toFixed(1)} m`,
      "pt-seed": (v) => String(v),
    },
    () => run(),
  );

  let data = null;
  let plot = null;

  function show(reveal = false) {
    if (!data) return;
    const now = Number(timeInput.value);
    document.getElementById("pt-time-value").textContent = `${now} s`;
    maps.forEach((map, i) => drawMap(map, data, i, now));
    error.draw({ ...plot, cursor: now, reveal });
  }

  function run(reveal) {
    const k = read();
    const result = lab.run(k["pt-seed"], k["pt-count"], k["pt-sigma"]);
    if (!result) return;
    data = result;
    const { n, channel, summary } = result;
    plot = {
      t: timeAxis(n, 1),
      layers: [
        { kind: "hline", value: 0.5, color: "--ink-soft", label: "found: 0.5 m" },
        { kind: "line", y: channel(CH.error), color: "--c1", width: 1.75 },
        { kind: "line", y: channel(CH.error + 1), color: "--c2", width: 2 },
      ],
    };
    show(reveal);

    FILTERS.forEach(({ name }, i) => {
      const found = Number.isNaN(summary[i]) ? ["not in 30", "s"] : [num(summary[i], 0), "s"];
      readout(`pt-f${i}`, ...found);
      readout(`pt-e${i}`, num(summary[2 + i]), "m");
      maps[i].setAttribute(
        "aria-label",
        `Map of the robot and the particles. ${name}: robot found after ${found.join(" ")}, error at the end ${num(summary[2 + i])} m.`,
      );
    });
    markBest(["pt-e0", "pt-e1"], [summary[2], summary[3]]);
  }

  const observer = new ResizeObserver(() => show());
  maps.forEach((map) => observer.observe(map));
  onTheme(() => show());
  playback(document.getElementById("pt-play"), timeInput, 4, () => show());
  run(true);
}
