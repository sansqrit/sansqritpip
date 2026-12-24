"use strict";
// Line charts for the training page. Every number comes from the page's data block, which holds the events of the log.
function ticks(lo, hi, want = 5) {
  if (!(hi > lo)) { const pad = Math.abs(lo) * 0.1 || 1; lo -= pad; hi += pad; }
  const raw = (hi - lo) / want, base = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(k => k * base).find(s => s >= raw);
  const from = Math.floor(lo / step), to = Math.ceil(hi / step);
  return Array.from({length: to - from + 1}, (_, k) => (from + k) * step);
}
const text = v => v === 0 ? "0" : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(2) : String(+v.toPrecision(5));
if (typeof module !== "undefined") module.exports = {ticks, text};

if (typeof document !== "undefined") {
  const NS = "http://www.w3.org/2000/svg", W = 560, H = 230, L = 64, R = 16, T = 12, B = 34;
  const el = (name, attributes, words) => { const e = document.createElementNS(NS, name); for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v); if (words !== undefined) e.textContent = words; return e; };
  const html = (name, cls, words) => { const e = document.createElement(name); if (cls) e.className = cls; if (words !== undefined) e.textContent = words; return e; };
  const data = JSON.parse(document.getElementById("runs").textContent);
  for (const box of document.querySelectorAll("[data-chart]")) {
    const [job, k] = box.dataset.chart.split("/").map(Number), chart = data[job].charts[k], all = chart.series.flatMap(s => s.points);
    const xs = [...new Set(all.map(p => p[0]))].sort((a, b) => a - b), yt = ticks(Math.min(...all.map(p => p[1])), Math.max(...all.map(p => p[1]))), xt = ticks(xs[0], xs.at(-1)).filter(Number.isInteger);
    const x0 = xs[0], x1 = xs.at(-1) > x0 ? xs.at(-1) : x0 + 1, X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => H - B - (v - yt[0]) / (yt.at(-1) - yt[0]) * (H - T - B);
    const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0", "aria-label": `${chart.title} by ${chart.axis}; use the arrow keys to read values`});
    for (const v of yt) svg.append(el("line", {x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid"}), el("text", {x: L - 8, y: Y(v) + 4, class: "y"}, text(v)));
    for (const v of xt.filter(v => v >= x0 && v <= x1)) svg.append(el("text", {x: X(v), y: H - B + 18, class: "x"}, String(v)));
    svg.append(el("text", {x: W - R, y: H - 2, class: "axis"}, chart.axis));
    chart.series.forEach((s, n) => {
      svg.append(el("path", {class: "line s" + (n + 1), d: s.points.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join("")}));
      const last = s.points.at(-1);
      svg.append(el("circle", {class: "dot s" + (n + 1), cx: X(last[0]), cy: Y(last[1]), r: 4}));
    });
    const hair = el("line", {class: "hair", y1: T, y2: H - B, visibility: "hidden"}), tip = html("div", "tip");
    tip.hidden = true;
    svg.append(hair);
    box.append(svg, tip);
    let at = xs.length - 1;
    const point = i => {
      at = Math.max(0, Math.min(xs.length - 1, i));
      const x = xs[at];
      hair.setAttribute("x1", X(x)); hair.setAttribute("x2", X(x)); hair.setAttribute("visibility", "visible");
      tip.replaceChildren(html("div", "soft", `${chart.axis} ${x}`), ...chart.series.map((s, n) => {
        const row = html("div"), p = s.points.find(p => p[0] === x);
        row.append(html("i", "key s" + (n + 1)), html("b", "", p ? text(p[1]) : "no reading"), html("span", "soft", " " + s.name));
        return row;
      }));
      tip.hidden = false;
      const share = X(x) / W;
      tip.style.left = share < 0.6 ? `calc(${share * 100}% + 10px)` : "auto"; tip.style.right = share < 0.6 ? "auto" : `calc(${(1 - share) * 100}% + 10px)`;
    };
    const hide = () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); };
    svg.addEventListener("pointermove", e => {
      const r = svg.getBoundingClientRect(), v = x0 + ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (x1 - x0);
      let lo = 0, hi = xs.length - 1;
      while (hi - lo > 1) { const mid = lo + hi >> 1; xs[mid] <= v ? lo = mid : hi = mid; }
      point(v - xs[lo] < xs[hi] - v ? lo : hi);
    });
    svg.addEventListener("pointerleave", hide); svg.addEventListener("blur", hide); svg.addEventListener("focus", () => point(at));
    svg.addEventListener("keydown", e => {
      const go = {ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: xs.length - 1}[e.key];
      if (go !== undefined) { e.preventDefault(); point(go); }
    });
  }
}
