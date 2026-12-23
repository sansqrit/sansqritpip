"use strict";
{
  const $ = id => document.getElementById(id);
  const token = decodeURIComponent(location.hash.slice(1)) || sessionStorage.getItem("admin") || "";
  sessionStorage.setItem("admin", token);
  history.replaceState(null, "", location.pathname);  // the token does not stay in the address bar
  const say = (text, bad = false) => { $("status").textContent = text; $("status").className = bad ? "bad" : ""; };
  let sure = false;

  async function call(method, path = "", body) {
    const r = await fetch(`/v1/admin/ibm${path}`, { method, headers: { Authorization: `Bearer ${token}`, ...(body ? { "Content-Type": "application/json" } : {}) }, body: body && JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) throw new Error(r.status === 401 ? "The admin token is missing or wrong. Open the admin address that the service printed." : [data.error?.message, data.error?.remediation].filter(Boolean).join(". ") || `Error ${r.status}`);
    return data;
  }

  function show({ account, in_use, variables }) {
    const rows = in_use.source
      ? [["In use", in_use.source === "environment" ? `environment variables ${variables.join(" and ")}` : "saved account"], ["API key", `ends in ${in_use.ends_in}`], ["Instance", in_use.instance]]
      : [["In use", in_use.problem || "none"]];
    if (account.saved) rows.push(["Saved", new Date(account.saved_at).toLocaleString()], ["Protection", account.protection === "windows user encryption" ? "encrypted for your Windows user" : "file that only your user can read; not encrypted"]);
    if (account.saved && in_use.source === "environment") rows.push(["Note", "The environment variables win over the saved account while they are set."]);
    $("now").replaceChildren(...rows.flatMap(([a, b]) => [Object.assign(document.createElement("dt"), { textContent: a }), Object.assign(document.createElement("dd"), { textContent: b })]));
    $("test").disabled = !in_use.source;
    $("remove").disabled = !account.saved && !account.problem;
    $("save").textContent = account.saved ? "Replace" : "Save";
    if (account.saved) $("instance").value = account.instance;  // so that a new key alone needs one entry
    sure = false; $("remove").textContent = "Delete saved account";
  }

  async function work(text, f) {
    const old = ["save", "test", "remove"].map(id => [id, $(id).disabled]);
    for (const [id] of old) $(id).disabled = true;
    say(text);
    try { await f(() => { for (const [id, was] of old) $(id).disabled = was; }); }
    catch (e) { for (const [id, was] of old) $(id).disabled = was; say(e.message, true); }
  }
  const test = async before => { const r = await call("POST", "/test"); say(`${before}Connected to ${r.region}: ${r.online} of ${r.devices} devices are online.`); };

  $("form").addEventListener("submit", e => {
    e.preventDefault();
    work("Saving…", async release => {
      const d = await call("PUT", "", { api_key: $("key").value, instance: $("instance").value });
      $("form").reset(); release(); show(d); say("Saved. Testing the connection…");
      try { await test("Saved. "); } catch (x) { say(`Saved, but the test failed: ${x.message}`, true); }
    });
  });
  $("test").addEventListener("click", () => work("Testing the connection…", async release => { await test(""); release(); }));
  $("remove").addEventListener("click", () => {
    if (!sure) { sure = true; $("remove").textContent = "Delete now"; return say("Delete the saved key and instance from this computer? Press Delete now to confirm."); }
    work("Deleting…", async release => { const d = await call("DELETE"); release(); show(d); say("Deleted from this computer. The key itself stays valid until you delete it at IBM Cloud."); });
  });
  call("GET").then(show, e => say(e.message, true));
}
