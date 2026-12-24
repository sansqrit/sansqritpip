"use strict";
// The circuit designer. The part up to "page" has no access to the document and is tested with Node against the Python simulator.
const PARAMS = {Rx: 1, Ry: 1, Rz: 1, Phase: 1, U3: 3, CRx: 1, CRy: 1, CRz: 1, CP: 1, RXX: 1, RYY: 1, RZZ: 1};
const WIRES = {CNOT: 2, CZ: 2, CY: 2, CH: 2, SWAP: 2, CRx: 2, CRy: 2, CRz: 2, CP: 2, RXX: 2, RYY: 2, RZZ: 2, Toffoli: 3};
const CONTROLS = {CNOT: [1, "X"], CZ: [1, "Z"], CY: [1, "Y"], CH: [1, "H"], CRx: [1, "Rx"], CRy: [1, "Ry"], CRz: [1, "Rz"], CP: [1, "Phase"], Toffoli: [2, "X"]};
const NAME = /^[A-Za-z][A-Za-z0-9_]*$/;

// ---- expressions: the same trees that Python writes, {op: "sym"|"const"|"+"|"-"|"*"|"/"|"**"|function, ...}
const FUNCTIONS = {sin: Math.sin, cos: Math.cos, tan: Math.tan, exp: Math.exp, log: Math.log, sqrt: Math.sqrt};

function parse(text, symbol) {
  const words = String(text).match(/\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])?|\*\*|\S/g) || [];
  let k = 0;
  const next = () => words[k++], see = () => words[k];
  const both = (op, a, b) => ({op, args: [a, b]});
  function atom() {
    const w = next();
    if (w === undefined) throw Error("the angle ends too early");
    if (w === "-") return both("*", {op: "const", value: -1}, power());
    if (w === "+") return power();
    if (w === "(") {
      const e = sum();
      if (next() !== ")") throw Error("a bracket is not closed");
      return e;
    }
    if (/^[\d.]/.test(w) && Number.isFinite(Number(w))) return {op: "const", value: Number(w)};
    if (w === "pi") return {op: "const", value: Math.PI};
    if (Object.hasOwn(FUNCTIONS, w)) {
      if (next() !== "(") throw Error(w + " needs brackets");
      const e = sum();
      if (next() !== ")") throw Error("a bracket is not closed");
      return {op: w, args: [e]};
    }
    if (/^[A-Za-z]/.test(w)) return symbol(w);
    throw Error("cannot read " + w);
  }
  function power() { const a = atom(); if (see() !== "**") return a; next(); return both("**", a, power()); }
  function product() { let a = power(); while (see() === "*" || see() === "/") { const op = next(); a = both(op, a, power()); } return a; }
  function sum() { let a = product(); while (see() === "+" || see() === "-") { const op = next(); a = both(op, a, product()); } return a; }
  const e = sum();
  if (k < words.length) throw Error("cannot read " + words[k]);
  return e;
}

function value(e, values) {
  if (typeof e === "number") return e;
  if (e.op === "const") return e.value;
  if (e.op === "sym") {
    if (!Object.hasOwn(values, e.name)) throw Error(e.name + " has no value");
    return values[e.name];
  }
  const a = e.args.map(v => value(v, values));
  if (Object.hasOwn(FUNCTIONS, e.op)) return FUNCTIONS[e.op](a[0]);
  return e.op === "+" ? a[0] + a[1] : e.op === "-" ? a[0] - a[1] : e.op === "*" ? a[0] * a[1] : e.op === "/" ? a[0] / a[1] : a[0] ** a[1];
}

function symbols(e, out = new Map()) {
  if (typeof e === "object") e.op === "sym" ? out.set(e.name, e) : (e.args || []).forEach(a => symbols(a, out));
  return out;
}

const RANK = {"+": 1, "-": 1, "*": 2, "/": 2, "**": 3};
function show(e, outer = 0) {
  if (typeof e === "number") return String(e);
  if (e.op === "const") return e.value < 0 && outer ? "(" + e.value + ")" : String(e.value);
  if (e.op === "sym") return e.name;
  if (!RANK[e.op]) return e.op + "(" + show(e.args[0]) + ")";
  const r = RANK[e.op], right = e.op === "**" ? r : r + 1, left = e.op === "**" ? r + 1 : r;
  if (e.op === "*" && e.args[0].op === "const" && e.args[0].value === -1) { const t = "-" + show(e.args[1], 3); return outer > 1 ? "(" + t + ")" : t; }
  const t = show(e.args[0], left) + " " + e.op + " " + show(e.args[1], right);
  return r < outer ? "(" + t + ")" : t;
}

// ---- simulation; qubit 0 is the lowest bit
function matrix(name, p) {
  const c = Math.cos(p[0] / 2), s = Math.sin(p[0] / 2), r = Math.SQRT1_2, e = a => [Math.cos(a), Math.sin(a)];
  const table = {
    I: () => [[1, 0], [0, 0], [0, 0], [1, 0]], X: () => [[0, 0], [1, 0], [1, 0], [0, 0]], Y: () => [[0, 0], [0, -1], [0, 1], [0, 0]], Z: () => [[1, 0], [0, 0], [0, 0], [-1, 0]],
    H: () => [[r, 0], [r, 0], [r, 0], [-r, 0]], S: () => [[1, 0], [0, 0], [0, 0], [0, 1]], Sdg: () => [[1, 0], [0, 0], [0, 0], [0, -1]],
    T: () => [[1, 0], [0, 0], [0, 0], [r, r]], Tdg: () => [[1, 0], [0, 0], [0, 0], [r, -r]], SX: () => [[.5, .5], [.5, -.5], [.5, -.5], [.5, .5]],
    Rx: () => [[c, 0], [0, -s], [0, -s], [c, 0]], Ry: () => [[c, 0], [-s, 0], [s, 0], [c, 0]], Rz: () => [[c, -s], [0, 0], [0, 0], [c, s]], Phase: () => [[1, 0], [0, 0], [0, 0], e(p[0])],
    U3: () => { const [a, b] = e(p[2]), [f, g] = e(p[1]), [u, v] = e(p[1] + p[2]); return [[c, 0], [-a * s, -b * s], [f * s, g * s], [u * c, v * c]]; },
  };
  return Object.hasOwn(table, name) ? table[name]() : null;
}

function simulate(circuit, values) {
  const size = 2 ** circuit.n_qubits;
  let re = new Float64Array(size), im = new Float64Array(size);
  re[0] = 1;
  for (const g of circuit.instructions) {
    const p = (g.params || []).map(v => value(v, values)), q = g.qubits;
    if (!p.every(Number.isFinite)) throw Error("an angle of " + g.name + " is not a finite number");
    const [n, base] = CONTROLS[g.name] || [0, g.name], m = matrix(base, p);
    if (m) {
      const on = q.slice(0, n).reduce((a, k) => a | 1 << k, 0), bit = 1 << q[n];
      for (let i = 0; i < size; i++) {
        if (i & bit || (i & on) !== on) continue;
        const j = i | bit, a = re[i], b = im[i], c = re[j], d = im[j];
        re[i] = m[0][0] * a - m[0][1] * b + m[1][0] * c - m[1][1] * d; im[i] = m[0][0] * b + m[0][1] * a + m[1][0] * d + m[1][1] * c;
        re[j] = m[2][0] * a - m[2][1] * b + m[3][0] * c - m[3][1] * d; im[j] = m[2][0] * b + m[2][1] * a + m[3][0] * d + m[3][1] * c;
      }
    } else {
      const u = 1 << q[0], v = 1 << q[1], x = new Float64Array(size), y = new Float64Array(size), c = Math.cos(p[0] / 2), s = Math.sin(p[0] / 2);
      if (!["SWAP", "RXX", "RYY", "RZZ"].includes(g.name)) throw Error("the designer does not know " + g.name);
      for (let i = 0; i < size; i++) {
        const same = !(i & u) === !(i & v);
        if (g.name === "SWAP") { const j = same ? i : i ^ u ^ v; x[i] = re[j]; y[i] = im[j]; continue; }
        const j = g.name === "RZZ" ? i : i ^ u ^ v, k = g.name === "RXX" ? 1 : g.name === "RYY" ? (same ? -1 : 1) : (same ? 1 : -1);
        x[i] = c * re[i] + s * k * im[j]; y[i] = c * im[i] - s * k * re[j];
      }
      re = x; im = y;
    }
  }
  return {re, im};
}

function outcome(circuit, values) {
  const {re, im} = simulate(circuit, values), z = Array(circuit.n_qubits).fill(0), p = Array.from(re, (a, i) => a * a + im[i] * im[i]);
  p.forEach((v, i) => { for (let q = 0; q < z.length; q++) z[q] += i >> q & 1 ? -v : v; });
  return {z, probabilities: p};
}

// ---- drawing order
function columns(circuit) {
  const free = Array(circuit.n_qubits).fill(0);
  return circuit.instructions.map(g => {
    const lo = Math.min(...g.qubits), hi = Math.max(...g.qubits), at = Math.max(...free.slice(lo, hi + 1));
    free.fill(at + 1, lo, hi + 1);
    return at;
  });
}

// A new gate goes before everything that is drawn in its column or later.
function insert(circuit, gate, column) {
  const at = columns(circuit), order = circuit.instructions.map((g, i) => i).sort((a, b) => at[a] - at[b] || a - b);
  const list = order.map(i => circuit.instructions[i]), k = order.filter(i => at[i] < column).length;
  list.splice(k, 0, gate);
  return {...circuit, instructions: list};
}

const core = {parse, value, symbols, show, simulate, outcome, columns, insert, PARAMS, WIRES};
if (typeof module !== "undefined") module.exports = core;

// ------------------------------------------------------------------ page
if (typeof document !== "undefined") {
  const $ = id => document.getElementById(id), make = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  let {circuit, values, readout} = JSON.parse($("design").textContent), picked = "Rx", first = [], column = 0, chosen = null, past = [];
  let serial = Math.max(0, ...circuit.instructions.flatMap(g => (g.params || []).flatMap(p => [...symbols(p).values()].map(s => s.uid))));
  const known = () => { const m = new Map(); circuit.instructions.forEach(g => (g.params || []).forEach(p => symbols(p, m))); return m; };
  const symbol = extra => name => {
    if (!/^[A-Za-z][A-Za-z0-9_]*(\[\d+\])?$/.test(name)) throw Error("names have letters, digits and _");
    const m = known();
    if (m.has(name)) return m.get(name);
    if (!extra.has(name)) extra.set(name, {op: "sym", name, uid: ++serial});
    return extra.get(name);
  };
  const angle = (text, extra = new Map()) => { const e = parse(text, symbol(extra)); return symbols(e).size ? e : value(e, {}); };
  const keep = () => { past.push(JSON.stringify({circuit, values})); if (past.length > 200) past.shift(); };
  const say = (text, bad) => { $("status").textContent = text; $("status").className = bad ? "bad" : ""; };
  const fresh = () => { const used = known(); let k = 0; while (used.has("w" + k)) k++; return "w" + k; };

  function place(q, col) {
    if (!first.length) column = col;
    if (first.includes(q)) { first = first.filter(v => v !== q); return draw(); }
    first.push(q);
    const need = WIRES[picked] || 1;
    if (first.length < need) { say(`${picked}: now choose qubit ${first.length + 1} of ${need}` + (CONTROLS[picked] ? " (controls first)" : "")); return draw(); }
    try {
      const gate = {name: picked, qubits: first}, names = new Map();
      if (PARAMS[picked]) gate.params = Array.from({length: PARAMS[picked]}, () => angle($("angle").value.trim() || fresh(), names));
      keep();
      circuit = insert(circuit, gate, column);
      chosen = circuit.instructions.indexOf(gate);
      say(`${picked} added`);
    } catch (e) { say(e.message, true); }
    first = [];
    draw();
  }

  function cells() {
    const at = columns(circuit), wide = Math.max(-1, ...at) + 2, grid = $("grid");
    grid.replaceChildren();
    grid.style.gridTemplateColumns = `auto repeat(${wide}, minmax(4.2rem, auto))`;
    const used = Array.from({length: circuit.n_qubits}, () => Array(wide).fill(null));
    circuit.instructions.forEach((g, i) => { for (let q = Math.min(...g.qubits); q <= Math.max(...g.qubits); q++) used[q][at[i]] = i; });
    for (let q = 0; q < circuit.n_qubits; q++) {
      grid.append(make("div", "q" + q, "wire"));
      for (let c = 0; c < wide; c++) {
        const b = make("button", undefined, "cell"), i = used[q][c], g = i === null ? null : circuit.instructions[i], k = g ? g.qubits.indexOf(q) : -1;
        b.type = "button";
        if (g) {
          if (q > Math.min(...g.qubits)) b.classList.add("up");
          if (q < Math.max(...g.qubits)) b.classList.add("down");
          if (k >= 0) {
            const n = (CONTROLS[g.name] || [0])[0];
            b.append(k < n ? make("span", "●", "dot") : make("span", n ? CONTROLS[g.name][1] : g.name, "gate"));
            if (k === g.qubits.length - 1 && g.params) b.append(make("small", g.params.map(p => typeof p === "number" ? String(+p.toPrecision(4)) : show(p)).join(", ")));
          }
          if (i === chosen) b.classList.add("picked");
          b.setAttribute("aria-label", k < 0 ? `qubit ${q}, column ${c + 1}: ${g.name} passes by` : `qubit ${q}, column ${c + 1}: ${g.name} on ${g.qubits.map(v => "q" + v).join(", ")}`);
          b.onclick = () => { if (first.length) return place(q, column); chosen = chosen === i ? null : i; draw(); };
        } else {
          if (first.includes(q) && c === column) b.classList.add("picked");
          b.setAttribute("aria-label", `qubit ${q}, column ${c + 1}: empty, put ${picked} here`);
          b.onclick = () => place(q, c);
        }
        grid.append(b);
      }
    }
  }

  function inspector() {
    const g = chosen === null ? null : circuit.instructions[chosen];
    $("inspector").hidden = !g;
    if (!g) return;
    $("which").textContent = `${g.name} on ${g.qubits.map(v => "q" + v).join(", ")}`;
    $("edit").hidden = !g.params;
    $("edit").value = (g.params || []).map(p => show(p)).join(", ");
    $("setAngle").hidden = !g.params;
  }

  function sliders() {
    const names = [...known().keys()].sort((a, b) => a.localeCompare(b, "en", {numeric: true})), box = $("values");
    names.forEach(n => { if (!Object.hasOwn(values, n)) values[n] = 0.5; });
    values = Object.fromEntries(Object.entries(values).filter(([n]) => names.includes(n)));
    if (box.dataset.names !== names.join()) {
      box.dataset.names = names.join();
      box.replaceChildren(...names.map(n => {
        const row = make("label", n, "slider"), a = make("input"), b = make("input");
        Object.assign(a, {type: "range", min: -Math.PI, max: Math.PI, step: "any"}); Object.assign(b, {type: "number", step: "any"});
        b.setAttribute("aria-label", "value of " + n); a.setAttribute("aria-label", "slider of " + n);
        const set = v => { if (!Number.isFinite(v)) return; values[n] = v; result(); };
        a.oninput = () => { b.value = +Number(a.value).toFixed(4); set(Number(b.value)); };
        b.oninput = () => { if (b.value === "") return; a.value = b.value; set(Number(b.value)); };
        row.append(a, b); row.dataset.name = n;
        return row;
      }));
    }
    for (const row of box.children) for (const f of row.querySelectorAll("input")) if (f !== document.activeElement) f.value = values[row.dataset.name];
    $("noValues").hidden = names.length > 0;
  }

  function result() {
    try {
      const r = outcome(circuit, values), mean = readout.reduce((a, q) => a + r.z[q], 0) / readout.length;
      $("bars").replaceChildren(...r.z.map((z, q) => {
        const row = make("div", undefined, "bar"), track = make("div", undefined, "track"), fill = make("div", undefined, "fill" + (z < 0 ? " left" : ""));
        fill.style.width = Math.abs(z) * 50 + "%"; track.append(fill);
        row.append(make("span", "q" + q + (readout.includes(q) ? " (output)" : "")), track, make("b", z.toFixed(4)));
        return row;
      }));
      $("mean").textContent = mean.toFixed(6);
      const top = r.probabilities.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, 8).filter(v => v[0] > 1e-12);
      $("states").replaceChildren(...top.map(([p, i]) => { const row = make("tr"); row.append(make("td", i.toString(2).padStart(circuit.n_qubits, "0"), "code"), make("td", p.toFixed(6), "n")); return row; }));
      $("file").value = JSON.stringify({schema: "sansqrit.design/1", circuit, values, readout, result: {z: r.z}}, null, 1);
    } catch (e) { say(e.message, true); $("file").value = ""; }
  }

  function draw() {
    for (const b of $("palette").children) b.setAttribute("aria-pressed", b.textContent === picked);
    $("angleBox").hidden = !PARAMS[picked];
    $("undo").disabled = !past.length; $("less").disabled = circuit.n_qubits < 2; $("more").disabled = circuit.n_qubits > 9;
    cells(); inspector(); sliders(); result();
  }

  for (const g of ["Rx", "Ry", "Rz", "Phase", "H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg", "SX", "CNOT", "CZ", "CY", "SWAP", "CRx", "CRy", "CRz", "CP", "RXX", "RYY", "RZZ", "Toffoli"]) {
    const b = make("button", g);
    b.type = "button";
    b.onclick = () => { picked = g; first = []; say(`${g}: choose ${WIRES[g] ? WIRES[g] + " qubits, one after the other" : "a place on a wire"}`); draw(); };
    $("palette").append(b);
  }
  $("remove").onclick = () => { keep(); circuit = {...circuit, instructions: circuit.instructions.filter((g, i) => i !== chosen)}; chosen = null; say("removed"); draw(); };
  $("setAngle").onclick = () => {
    try {
      const g = circuit.instructions[chosen], parts = $("edit").value.split(","), names = new Map();
      if (parts.length !== g.params.length) throw Error(`${g.name} has ${g.params.length} angle(s), separated by commas`);
      const params = parts.map(t => angle(t, names));
      keep();
      circuit = {...circuit, instructions: circuit.instructions.map((v, i) => i === chosen ? {...v, params} : v)};
      say("angle changed"); draw();
    } catch (e) { say(e.message, true); }
  };
  $("undo").onclick = () => { ({circuit, values} = JSON.parse(past.pop())); chosen = null; first = []; say("undone"); draw(); };
  $("more").onclick = () => { keep(); circuit = {...circuit, n_qubits: circuit.n_qubits + 1}; draw(); };
  $("less").onclick = () => {
    const q = circuit.n_qubits - 1;
    if (circuit.instructions.some(g => g.qubits.includes(q)) || readout.includes(q)) return say(`q${q} is in use`, true);
    keep(); circuit = {...circuit, n_qubits: q}; first = []; draw();
  };
  $("save").onclick = () => { const a = make("a"); a.href = URL.createObjectURL(new Blob([$("file").value], {type: "application/json"})); a.download = "design.json"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); };
  draw();
}
