"use strict";
{
  const $ = id => document.getElementById(id);
  const token = decodeURIComponent(location.hash.slice(1)) || sessionStorage.getItem("token") || "";
  sessionStorage.setItem("token", token);
  history.replaceState(null, "", location.pathname);  // the token does not stay in the address bar
  const DEVICE = ["t1_us", "t2_us", "one_qubit_error", "two_qubit_error", "reads_1_for_0", "reads_0_for_1"];
  const PRESETS = ["ghz", "fourier", "wait"];
  let job = null;

  const say = (text, bad = false) => { $("status").textContent = text; $("status").className = bad ? "bad" : ""; };
  const node = (tag, props = {}, ...children) => { const n = Object.assign(document.createElement(tag), props); n.append(...children); return n; };
  async function call(method, path, body) {
    const r = await fetch(path, { method, headers: { Authorization: `Bearer ${token}`, ...(body ? { "Content-Type": "application/json" } : {}) }, body: body && JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) throw new Error(r.status === 401 ? "The access token is missing or wrong. Open the address that the service printed." : data.error?.message || `Error ${r.status}`);
    return data;
  }
  const percent = x => `${(100 * x).toFixed(2)} %`;
  function table(head, rows) {
    return node("table", {}, node("thead", {}, node("tr", {}, ...head.map(([text, number]) => node("th", { scope: "col", textContent: text, className: number ? "n" : "" })))), node("tbody", {}, ...rows));
  }

  function show(run) {
    const r = run.result, rows = [...r.results].sort((a, b) => b.count - a.count).slice(0, 32);
    $("about").textContent = `${run.circuit}, ${r.shots} shots, seed ${r.seed}, ${r.operations} gates in ${(r.duration_seconds * 1e6).toFixed(2)} µs on ${r.device.profile.qubits} qubits. The highest bit is on the left.`;
    $("table").replaceChildren(table([["Bits"], ["Count", 1], ["Share", 1], ["95% interval", 1], ["Exact value of the model", 1], ["Perfect device", 1]], rows.map(x => node("tr", {},
      node("td", {}, node("code", { textContent: x.bits })), ...[x.count, percent(x.share), `${percent(x.interval[0])} to ${percent(x.interval[1])}`, percent(x.model), percent(x.perfect)].map(t => node("td", { className: "n", textContent: t }))))));
    const more = r.results.length - rows.length;
    $("file").replaceChildren(more > 0 ? `${more} rarer results are in the file. ` : "", node("a", { href: URL.createObjectURL(new Blob([JSON.stringify(r, null, 1)], { type: "application/json" })), download: `${run.job}.json`, textContent: "Save this run as JSON" }));
    $("result").hidden = false;
  }

  async function list() {
    const { runs } = await call("GET", "/v1/lab/runs");
    $("runs").replaceChildren(runs.length ? table([["Started"], ["Circuit"], ["Qubits", 1], ["Shots", 1], ["State"], [""]], runs.map(r => {
      const b = node("button", { type: "button", textContent: "Show", disabled: r.state !== "done" });
      b.setAttribute("aria-label", `Show ${r.circuit} from ${new Date(r.at * 1000).toLocaleTimeString()}`);
      b.addEventListener("click", async () => { try { show(await call("GET", `/v1/lab/runs/${encodeURIComponent(r.job)}`)); say(""); } catch (e) { say(e.message, true); } });
      return node("tr", {}, node("td", { textContent: new Date(r.at * 1000).toLocaleString() }), node("td", { textContent: r.circuit }), node("td", { className: "n", textContent: r.qubits }), node("td", { className: "n", textContent: r.shots }), node("td", { textContent: r.state }), node("td", {}, b));
    })) : node("p", { className: "soft", textContent: "No runs yet." }));
  }

  async function follow(id) {
    job = id; $("run").disabled = true; $("cancel").disabled = false;
    try {
      for (;;) {
        const r = await call("GET", `/v1/lab/runs/${encodeURIComponent(id)}`);
        if (r.state === "done") { show(r); say("Done."); break; }
        if (r.state === "cancelled") { say("Cancelled."); break; }
        if (r.state === "failed") throw new Error(r.error?.message || "The run failed.");
        say(r.state === "running" ? "Running…" : `Waiting, place ${r.place} in the queue.`);
        await new Promise(done => setTimeout(done, 250));
      }
    } catch (e) { say(e.message, true); }
    job = null; $("run").disabled = false; $("cancel").disabled = true;
    list().catch(() => {});
  }

  $("circuit").addEventListener("change", () => { $("waitBox").hidden = $("circuit").value !== "wait"; });
  $("form").addEventListener("submit", async e => {
    e.preventDefault();
    if (job) return;
    const device = { qubits: Number($("qubits").value), links: $("links").value, ...Object.fromEntries(DEVICE.map(k => [k, Number($(k).value)])) }, choice = $("circuit").value;
    const circuit = PRESETS.includes(choice) ? { preset: choice, ...(choice === "wait" ? { wait_us: Number($("wait_us").value) } : {}) } : JSON.parse(choice);
    $("run").disabled = true; say("Sending…");
    try { follow((await call("POST", "/v1/lab/runs", { device, circuit, shots: Number($("shots").value), seed: Number($("seed").value) })).job); }
    catch (x) { $("run").disabled = false; say(x.message, true); }
  });
  $("cancel").addEventListener("click", async () => { if (job) try { await call("DELETE", `/v1/lab/runs/${encodeURIComponent(job)}`); } catch (e) { say(e.message, true); } });
  (async () => {
    try {
      await list();
      const { programs } = await call("GET", "/v1/programs");
      for (const p of programs) $("circuit").append(new Option(`${p.file}, version ${p.version}`, JSON.stringify({ file: p.file, version: p.version })));
    } catch (e) { say(e.message, true); }
  })();
}
