// The circuit editor. The first part is plain data handling and runs without a page, so it can be tested on its own.
"use strict";

const GATES = {
  H: [1, 0], X: [1, 0], Y: [1, 0], Z: [1, 0], S: [1, 0], Sdg: [1, 0], T: [1, 0], Tdg: [1, 0], SX: [1, 0],
  Rx: [1, 1], Ry: [1, 1], Rz: [1, 1], Phase: [1, 1],
  CNOT: [2, 0], CZ: [2, 0], SWAP: [2, 0], CP: [2, 1], RZZ: [2, 1], Toffoli: [3, 0], measure: [1, 0],
};
const ROLES = { CNOT: ["control", "target"], CP: ["control", "target"], Toffoli: ["first control", "second control", "target"] };
const COLUMNS = 2048;

const Studio = {
  GATES,
  empty: (qubits = 3, clbits = 3) => ({ qubits, clbits, operations: [] }),

  angle(text) {
    const t = String(text).trim().toLowerCase().replace(/\s+/g, "");
    const m = /^(-?)(\d+(?:\.\d+)?)?\*?pi(?:\/(\d+(?:\.\d+)?))?$/.exec(t);
    const value = m ? (m[1] ? -1 : 1) * (m[2] === undefined ? 1 : Number(m[2])) * Math.PI / (m[3] === undefined ? 1 : Number(m[3])) : t === "" ? NaN : Number(t);
    if (!Number.isFinite(value)) throw new Error("Write the angle as a number or as a part of pi, such as 0.3 or -pi/4.");
    return value;
  },

  at: (c, wire, column) => c.operations.find(o => o.column === column && o.wires.includes(wire)),

  place(c, gate, column, wires, { params = [], bit = null, condition = null } = {}) {
    const shape = GATES[gate];
    if (!shape) throw new Error(`There is no gate ${gate}.`);
    if (wires.length !== shape[0] || new Set(wires).size !== wires.length) throw new Error(`${gate} needs ${shape[0]} different qubits.`);
    if (params.length !== shape[1] || !params.every(Number.isFinite)) throw new Error(`${gate} needs ${shape[1]} angle(s).`);
    if (wires.some(w => !Number.isInteger(w) || w < 0 || w >= c.qubits) || !Number.isInteger(column) || column < 0 || column >= COLUMNS) throw new Error("That place is outside the circuit.");
    const bits = [...(gate === "measure" ? [bit] : []), ...(condition ? [condition[0]] : [])];
    if (bits.some(b => !Number.isInteger(b) || b < 0 || b >= c.clbits)) throw new Error("Choose one of the classical bits.");
    for (const o of c.operations.filter(o => o.column === column)) {
      if (o.wires.some(w => wires.includes(w))) throw new Error("A qubit can take part in one operation per column.");
      if ([...(o.clbits || []), ...(o.condition ? [o.condition[0]] : [])].some(b => bits.includes(b))) throw new Error("A classical bit can be used once per column.");
    }
    const o = { id: `op${1 + Math.max(0, ...c.operations.map(o => Number(o.id.slice(2)) || 0))}`, column, gate, wires: [...wires] };
    if (params.length) o.params = [...params];
    if (gate === "measure") o.clbits = [bit];
    if (condition) o.condition = [...condition];
    return { ...c, operations: [...c.operations, o] };
  },

  remove: (c, id) => ({ ...c, operations: c.operations.filter(o => o.id !== id) }),

  resize(c, qubits, clbits) {
    if (![qubits, clbits].every(Number.isInteger) || qubits < 1 || clbits < 0 || qubits > 500 || clbits > 500) throw new Error("A circuit has 1 to 500 qubits and up to 500 classical bits.");
    if (c.operations.some(o => o.wires.some(w => w >= qubits) || [...(o.clbits || []), ...(o.condition ? [o.condition[0]] : [])].some(b => b >= clbits))) throw new Error("Remove the operations on that line first.");
    return { ...c, qubits, clbits };
  },

  save: c => ({ schema: "sansqrit.canvas/1", qubits: c.qubits, clbits: c.clbits, operations: [...c.operations].sort((a, b) => a.column - b.column || Math.min(...a.wires) - Math.min(...b.wires)) }),

  load(doc) {
    if (!doc || doc.schema !== "sansqrit.canvas/1" || !Array.isArray(doc.operations)) throw new Error("This file is not a circuit canvas.");
    let c = Studio.resize(Studio.empty(1, 0), doc.qubits, doc.clbits);
    for (const o of doc.operations) c = Studio.place(c, o.gate, o.column, o.wires, { params: o.params || [], bit: o.clbits ? o.clbits[0] : null, condition: o.condition || null });
    return c;
  },
};

if (typeof module !== "undefined") module.exports = Studio;

// ---- the page
if (typeof document !== "undefined") {
  const $ = id => document.getElementById(id);
  const node = (tag, props = {}, ...children) => { const n = Object.assign(document.createElement(tag), props); n.append(...children); return n; };
  const token = decodeURIComponent(location.hash.slice(1)) || sessionStorage.getItem("token") || "";
  sessionStorage.setItem("token", token);
  history.replaceState(null, "", location.pathname);  // the token does not stay in the address bar
  let circuit = Studio.empty(), history_ = [], gate = "H", picked = null, focus = [0, 0], job = null, texts = 0, compiled = null, account = false, ibmJob = null;

  const say = (text, bad = false) => { $("status").textContent = text; $("status").className = bad ? "bad" : ""; };
  async function call(method, path, body) {
    const r = await fetch(path, { method, headers: { Authorization: `Bearer ${token}`, ...(body ? { "Content-Type": "application/json" } : {}) }, body: body && JSON.stringify(body) });
    const kind = r.headers.get("Content-Type") || "";
    const data = kind.startsWith("application/json") ? await r.json() : await r.text();
    if (!r.ok) throw new Error(r.status === 401 ? "The access token is missing or wrong. Open the address that the service printed." : data.error?.message || `Error ${r.status}`);
    return data;
  }
  function change(next) { history_.push(circuit); circuit = next; picked = null; compiled = null; ibmReady(); draw(); showText(); }
  function attempt(f) { try { f(); } catch (e) { say(e.message, true); } }

  async function showText() {
    const mine = ++texts;
    try {
      const { source } = await call("POST", "/v1/canvas", Studio.save(circuit));
      if (mine === texts) $("text").textContent = source;
    } catch (e) { if (mine === texts) { $("text").textContent = ""; say(e.message, true); } }
  }

  function draw() {
    const columns = Math.max(10, 3 + Math.max(-1, ...circuit.operations.map(o => o.column)));
    const grid = $("grid"); grid.textContent = "";
    grid.style.gridTemplateColumns = `3rem repeat(${columns}, 3.5rem)`;
    for (let w = 0; w < circuit.qubits; w++) {
      grid.append(node("span", { className: "wire", textContent: `q${w}` }));
      for (let k = 0; k < columns; k++) {
        const o = Studio.at(circuit, w, k);
        const crossing = circuit.operations.find(o => o.column === k && Math.min(...o.wires) < w && w < Math.max(...o.wires));
        const b = node("button", { type: "button", className: "cell" });
        b.dataset.w = w; b.dataset.k = k; b.tabIndex = w === focus[0] && k === focus[1] ? 0 : -1;
        let label = "empty";
        if (o) {
          const place = o.wires.indexOf(w), control = ["CNOT", "CP", "Toffoli"].includes(o.gate) && place < o.wires.length - 1 || o.gate === "CZ";
          const mark = control ? "●" : o.gate === "CNOT" || o.gate === "Toffoli" ? "⊕" : o.gate === "SWAP" ? "×" : o.gate === "measure" ? `M→c${o.clbits[0]}` : o.gate === "CP" ? "P" : o.gate;
          b.append(node("span", { className: control || ["CNOT", "Toffoli", "SWAP"].includes(o.gate) ? "dot" : "gate", textContent: mark }));
          if (o.params && (!control || o.gate === "CP" && false)) b.append(node("small", { textContent: Number(o.params[0].toPrecision(4)) }));
          if (o.condition) b.append(node("small", { textContent: `if c${o.condition[0]}=${o.condition[1]}` }));
          label = `${o.gate}${o.params ? ` with angle ${o.params[0]}` : ""} on ${o.wires.map(x => `q${x}`).join(", ")}${o.condition ? ` if c${o.condition[0]} is ${o.condition[1]}` : ""}`;
          if (w > Math.min(...o.wires)) b.classList.add("up");
          if (w < Math.max(...o.wires)) b.classList.add("down");
        } else if (crossing) b.classList.add("up", "down");
        if (picked && picked.column === k && picked.wires.includes(w)) { b.classList.add("picked"); label = `chosen for ${gate}`; }
        b.setAttribute("aria-label", `q${w}, column ${k + 1}: ${label}`);
        grid.append(b);
      }
    }
    $("size").textContent = `${circuit.qubits} qubits, ${circuit.clbits} classical bits`;
    $("undo").disabled = !history_.length;
    for (const [id, all] of [["bit", false], ["when", true]]) {
      const old = $(id).value;
      $(id).textContent = "";
      if (all) $(id).append(new Option("always", ""));
      for (let b = 0; b < circuit.clbits; b++) all ? $(id).append(new Option(`if c${b} is 1`, `${b},1`), new Option(`if c${b} is 0`, `${b},0`)) : $(id).append(new Option(`c${b}`, b));
      if ([...$(id).options].some(o => o.value === old)) $(id).value = old;
    }
    $("angleBox").hidden = !GATES[gate][1]; $("bitBox").hidden = gate !== "measure";
    for (const b of $("palette").children) b.setAttribute("aria-pressed", b.dataset.gate === gate);
  }

  function refocus() { $("grid").querySelector(`[data-w="${focus[0]}"][data-k="${focus[1]}"]`)?.focus(); }

  function click(w, k) {
    focus = [w, k];
    const there = Studio.at(circuit, w, k);
    if (there) { draw(); refocus(); return say(`${there.gate} is here. Press Delete to remove it.`); }
    if (picked && picked.column !== k) picked = null;
    const wires = [...(picked?.wires || []), w], need = GATES[gate][0], roles = ROLES[gate];
    if (new Set(wires).size !== wires.length) { picked = null; draw(); refocus(); return say("Choice cleared."); }
    if (wires.length < need) { picked = { column: k, wires }; draw(); refocus(); return say(`${gate}: choose the ${roles ? roles[wires.length] : "next qubit"} in the same column.`); }
    attempt(() => {
      const condition = $("when").value ? $("when").value.split(",").map(Number) : null;
      change(Studio.place(circuit, gate, k, wires, { params: GATES[gate][1] ? [Studio.angle($("angle").value)] : [], bit: gate === "measure" ? Number($("bit").value || NaN) : null, condition }));
      say(`${gate} added.`);
    });
    picked = null; draw(); refocus();
  }

  $("grid").addEventListener("click", e => { const b = e.target.closest(".cell"); if (b) click(Number(b.dataset.w), Number(b.dataset.k)); });
  $("grid").addEventListener("keydown", e => {
    const move = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
    if (move) {
      const next = [focus[0] + move[0], focus[1] + move[1]];
      if ($("grid").querySelector(`[data-w="${next[0]}"][data-k="${next[1]}"]`)) { focus = next; draw(); refocus(); }
      e.preventDefault();
    } else if (e.key === "Delete" || e.key === "Backspace") {
      const o = Studio.at(circuit, ...focus);
      if (o) { change(Studio.remove(circuit, o.id)); refocus(); say(`${o.gate} removed.`); }
      e.preventDefault();
    }
  });
  for (const g of Object.keys(GATES)) {
    const b = node("button", { type: "button", textContent: g === "measure" ? "Measure" : g });
    b.dataset.gate = g;
    b.addEventListener("click", () => { gate = g; picked = null; draw(); say(GATES[g][0] > 1 ? `${g}: choose the ${ROLES[g] ? ROLES[g][0] : "first qubit"}.` : `${g}: choose a place.`); });
    $("palette").append(b);
  }
  $("undo").addEventListener("click", () => { circuit = history_.pop(); picked = null; compiled = null; ibmReady(); draw(); showText(); say("Undone."); });
  for (const [id, q, c] of [["moreQ", 1, 0], ["lessQ", -1, 0], ["moreC", 0, 1], ["lessC", 0, -1]])
    $(id).addEventListener("click", () => attempt(() => { change(Studio.resize(circuit, circuit.qubits + q, circuit.clbits + c)); focus = [Math.min(focus[0], circuit.qubits - 1), focus[1]]; draw(); }));
  $("save").addEventListener("click", () => {
    const a = node("a", { href: URL.createObjectURL(new Blob([JSON.stringify(Studio.save(circuit), null, 1)], { type: "application/json" })), download: `${$("name").value || "circuit"}.json` });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("open").addEventListener("change", async () => {
    const file = $("open").files[0]; $("open").value = "";
    if (file) { const text = await file.text(); attempt(() => { change(Studio.load(JSON.parse(text))); say(`${file.name} opened.`); }); }
  });
  $("cancel").addEventListener("click", async () => { if (job) try { await call("DELETE", `/v1/jobs/${job}`); } catch (e) { say(e.message, true); } });
  $("compile").addEventListener("click", async () => {
    $("compile").disabled = true; $("cancel").disabled = false;
    try {
      const { source } = await call("POST", "/v1/canvas", Studio.save(circuit));
      const device = $("device").value.trim() ? JSON.parse($("device").value) : null;
      let state = await call("POST", "/v1/compile", { file: `${$("name").value}`, source, device });
      job = state.job; say("Compiling…");
      while (["waiting", "running"].includes(state.state)) { await new Promise(r => setTimeout(r, 200)); state = await call("GET", `/v1/jobs/${job}`); }
      if (state.state !== "done") throw new Error(state.state === "cancelled" ? "Cancelled." : state.error?.message || "The compilation failed.");
      $("report").srcdoc = await call("GET", `/v1/programs/${encodeURIComponent(state.file)}/versions/${state.version}/report`);
      $("result").hidden = false; say(`${state.file}, version ${state.version}, is ready.`);
      compiled = { file: state.file, version: state.version }; ibmReady();
    } catch (e) { say(e.message, true); }
    job = null; $("compile").disabled = false; $("cancel").disabled = true;
  });

  // ---- IBM Quantum
  const tell = (text, bad = false) => { $("ibmStatus").textContent = text; $("ibmStatus").className = bad ? "bad" : ""; };
  function ibmReady() {
    $("run").disabled = !account || !compiled || ibmJob !== null;
    $("stop").disabled = !ibmJob;
    if (account && ibmJob === null) tell(compiled ? `Ready to send ${compiled.file}, version ${compiled.version}. The job uses quantum time of the saved account.` : "Compile the circuit first.");
  }
  function table(head, rows) {
    return node("table", {}, node("thead", {}, node("tr", {}, ...head.map(h => node("th", { scope: "col", textContent: h })))), node("tbody", {}, ...rows));
  }
  function showCounts(r) {
    const p = r.programs[0], all = Object.entries(p.counts).sort((a, b) => b[1] - a[1]), top = all.slice(0, 32);
    const save = node("a", { href: URL.createObjectURL(new Blob([JSON.stringify(r, null, 1)], { type: "application/json" })), download: `${r.job}.json`, textContent: "Save as JSON" });
    $("counts").replaceChildren(node("p", { textContent: `${r.name} on ${r.backend}, ${p.shots} shots. The highest bit is on the left.` }),
      table(["Bits", "Count", "Share"], top.map(([bits, n]) => node("tr", {}, node("td", {}, node("code", { textContent: bits })), node("td", { className: "n", textContent: n }), node("td", { className: "n", textContent: `${(100 * n / p.shots).toFixed(1)} %` })))),
      node("p", {}, all.length > top.length ? `${all.length - top.length} rarer results are in the file. ` : "", save));
  }
  async function follow(id) {
    ibmJob = id; ibmReady(); $("counts").textContent = "";
    const words = { queued: "is waiting at IBM", running: "is running" };
    let pause = 2000;
    try {
      for (;;) {
        const s = await call("GET", `/v1/ibm/jobs/${encodeURIComponent(id)}`);
        if (s.state === "done") { showCounts(await call("GET", `/v1/ibm/jobs/${encodeURIComponent(id)}/result`)); tell(`Job ${id} is done.`); break; }
        if (!words[s.state]) throw new Error(s.state === "cancelled" ? `Job ${id} was cancelled.` : s.error?.message || `Job ${id} failed.`);
        tell(`Job ${id} ${words[s.state]} on ${s.backend}. You can close this page; the job stays in the list of earlier jobs.`);
        await new Promise(r => setTimeout(r, pause)); pause = Math.min(30000, pause * 1.5);
      }
    } catch (e) { tell(e.message, true); }
    ibmJob = null; $("run").disabled = !account || !compiled; $("stop").disabled = true;
  }
  $("run").addEventListener("click", async () => {
    ibmJob = ""; ibmReady(); $("counts").textContent = ""; tell("Preparing the circuit for the device and sending it…");
    let id = null;
    try { id = (await call("POST", "/v1/ibm/jobs", { file: compiled.file, version: compiled.version, backend: $("device_ibm").value || null, shots: Number($("shots").value) })).job; }
    catch (e) { ibmJob = null; $("run").disabled = !compiled; tell(e.message, true); }
    if (id) follow(id);
  });
  $("stop").addEventListener("click", async () => { if (ibmJob) try { await call("DELETE", `/v1/ibm/jobs/${encodeURIComponent(ibmJob)}`); } catch (e) { tell(e.message, true); } });
  $("earlier").addEventListener("toggle", async () => {
    if (!$("earlier").open) return;
    try {
      const { jobs } = await call("GET", "/v1/ibm/jobs");
      $("jobs").replaceChildren(jobs.length ? table(["Job", "Program", "Device", "State", ""], jobs.map(j => {
        const b = node("button", { type: "button", textContent: "Show" });
        b.addEventListener("click", () => { if (ibmJob === null) follow(j.job); });
        return node("tr", {}, node("td", {}, node("code", { textContent: j.job })), node("td", { textContent: j.name }), node("td", { textContent: j.backend }), node("td", { textContent: j.state }), node("td", {}, b));
      })) : node("p", { textContent: "No jobs yet." }));
    } catch (e) { $("jobs").textContent = e.message; }
  });
  (async () => {
    try {
      const s = await call("GET", "/v1/ibm");
      if (!s.ready) return tell("No IBM Quantum account is set up. Open the admin address that the service printed at its start and save one.");
      account = true; ibmReady();
      const { backends } = await call("GET", "/v1/ibm/backends");
      for (const b of backends.filter(b => !b.simulator && b.status === "online")) $("device_ibm").append(new Option(`${b.name} (${b.qubits} qubits, ${b.queue ?? "?"} waiting)`, b.name));
    } catch (e) { tell(e.message, true); }
  })();
  draw(); showText(); say("H: choose a place.");
}
