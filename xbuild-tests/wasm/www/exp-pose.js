// Pose: a manifold filter vs a plain EKF for a robot that starts with a wrong heading.
// Channels and summary: see `src/pose.rs`.

import { Scope, batch, color, knobs, markBest, num, onTheme, playback, readout, timeAxis } from "./lab.js";

const CH = { truth: 0, manifold: 3, plain: 6, fix: 9, error: 11, count: 13 };
const DT = 0.1; // seconds per step
const ARROW_EVERY = 50; // steps between two heading arrows
const TRACKS = [
  { base: CH.truth, color: "--truth", width: 1.75, dash: [6, 3] },
  { base: CH.plain, color: "--c1", width: 1.75 },
  { base: CH.manifold, color: "--c2", width: 2 },
];

/** Returns a function that maps metres to pixels, at equal scales, so that the whole run fits. */
function projection(channel, width, height) {
  const extent = (axis) => {
    const values = [CH.truth, CH.manifold, CH.plain, CH.fix].flatMap((c) => Array.from(channel(c + axis))).filter(Number.isFinite);
    return [Math.min(...values), Math.max(...values)];
  };
  const [x0, x1] = extent(0), [y0, y1] = extent(1);
  const scale = Math.min((width - 60) / (x1 - x0), (height - 70) / (y1 - y0));
  const project = (x, y) => [width / 2 + (x - (x0 + x1) / 2) * scale, height / 2 + 10 - (y - (y0 + y1) / 2) * scale];
  return { project, scale };
}

/** Draws an arrowhead at a pixel position, pointing along a heading in degrees. */
function arrow(ctx, [x, y], heading, size) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate((-heading * Math.PI) / 180);
  ctx.beginPath();
  ctx.moveTo(size, 0);
  ctx.lineTo(-size * 0.7, size * 0.65);
  ctx.lineTo(-size * 0.3, 0);
  ctx.lineTo(-size * 0.7, -size * 0.65);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/** Draws the robot's paths up to step `now`, with an arrow for the heading every few seconds. */
function drawMap(canvas, { channel }, now) {
  const { clientWidth: width, clientHeight: height } = canvas;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const { project, scale } = projection(channel, width, height);

  // A 5 m grid.
  ctx.strokeStyle = color("--grid");
  ctx.lineWidth = 1;
  ctx.beginPath();
  const [ox, oy] = project(0, 0), cell = 5 * scale;
  for (let x = ox % cell; x < width; x += cell) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = oy % cell; y < height; y += cell) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();
  ctx.fillStyle = color("--ink-soft");
  ctx.font = "11px 'Recursive Variable', ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("grid: 5 m", width - 8, height - 8);

  ctx.fillStyle = color("--meas");
  const [fixX, fixY] = [channel(CH.fix), channel(CH.fix + 1)];
  for (let i = 0; i <= now; i++) {
    if (Number.isNaN(fixX[i])) continue;
    ctx.beginPath();
    ctx.arc(...project(fixX[i], fixY[i]), 2, 0, 2 * Math.PI);
    ctx.fill();
  }

  for (const track of TRACKS) {
    const [x, y, heading] = [0, 1, 2].map((i) => channel(track.base + i));
    ctx.strokeStyle = ctx.fillStyle = color(track.color);
    ctx.lineWidth = track.width;
    ctx.setLineDash(track.dash ?? []);
    ctx.beginPath();
    for (let i = 0; i <= now; i++) ctx.lineTo(...project(x[i], y[i]));
    ctx.stroke();
    ctx.setLineDash([]);
    for (let i = 0; i < now; i += ARROW_EVERY) arrow(ctx, project(x[i], y[i]), heading[i], 6);
    arrow(ctx, project(x[now], y[now]), heading[now], 12);
  }
}

export async function start(section) {
  const lab = await batch("pose", CH.count, section);
  const map = document.getElementById("po-map");
  const error = new Scope(document.getElementById("po-error"), { ratio: 0.26, minHeight: 150, maxHeight: 230, xLabel: "t (s)" });
  const timeInput = document.getElementById("po-time");
  const read = knobs(
    {
      "po-offset": (v) => `${v}°`,
      "po-sigma": (v) => `${v.toFixed(1)} m`,
      "po-seed": (v) => String(v),
    },
    () => run(),
  );

  let data = null;
  let plot = null;

  function show(reveal = false) {
    if (!data) return;
    const now = Number(timeInput.value);
    document.getElementById("po-time-value").textContent = `${num(now * DT, 1)} s`;
    drawMap(map, data, now);
    error.draw({ ...plot, cursor: now, reveal });
  }

  function run(reveal) {
    const k = read();
    const result = lab.run(k["po-seed"], k["po-offset"], k["po-sigma"]);
    if (!result) return;
    data = result;
    const { n, channel, summary } = result;
    plot = {
      t: timeAxis(n, DT),
      y: [0, 180],
      layers: [
        { kind: "line", y: channel(CH.error + 1), color: "--c1", width: 1.75 },
        { kind: "line", y: channel(CH.error), color: "--c2", width: 2 },
      ],
    };
    show(reveal);

    const found = [0, 1].map((i) => (Number.isNaN(summary[i]) ? ["not in 60", "s"] : [num(summary[i], 0), "s"]));
    found.forEach((text, i) => readout(`po-f${i}`, ...text));
    markBest(["po-f0", "po-f1"], summary[0] === summary[1] ? [] : [summary[0], summary[1]]);
    [0, 1].forEach((i) => readout(`po-p${i}`, num(summary[2 + i]), "m"));
    const [manifold, plain] = found.map((text) => text.join(" "));
    map.setAttribute(
      "aria-label",
      `Map of the robot's path. Time until the heading is right: manifold filter ${manifold}, plain EKF ${plain}.`,
    );
  }

  new ResizeObserver(() => show()).observe(map);
  onTheme(() => show());
  playback(document.getElementById("po-play"), timeInput, 4 / DT, () => show());
  run(true);
}
