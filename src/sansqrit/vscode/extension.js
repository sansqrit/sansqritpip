"use strict";
// Sends the text of open .sq files to "python -m sansqrit.editor_a44 serve" and shows what it answers. The program is never run.
const vscode = require("vscode");
const cp = require("child_process");
const readline = require("readline");
const os = require("os");

let server = null;
let nextId = 1;
const waiting = new Map();
let output;

function start() {
  if (server) return server;
  // only a setting of the user or machine chooses the program, never a file of the folder that is open
  const inspected = vscode.workspace.getConfiguration("sansqrit").inspect("pythonPath");
  const python = (inspected && inspected.globalValue) || "python";
  // the temporary folder as working directory: files of the open folder cannot stand in for Python modules
  const child = cp.spawn(python, ["-m", "sansqrit.editor_a44", "serve"], { cwd: os.tmpdir(), windowsHide: true });
  const drop = (why) => {
    if (server === child) server = null;
    for (const [, done] of waiting) done(null);
    waiting.clear();
    output.appendLine(why);
  };
  child.on("error", (e) => drop("The checker could not be started: " + e.message));
  child.on("exit", (code) => drop("The checker stopped with code " + code));
  child.stdin.on("error", () => {});
  child.stderr.on("data", (d) => output.append(d.toString()));
  readline.createInterface({ input: child.stdout }).on("line", (line) => {
    let message;
    try { message = JSON.parse(line); } catch { return; }
    const done = waiting.get(message.id);
    if (!done) return;
    waiting.delete(message.id);
    if (message.error) output.appendLine(message.error);
    done(message.error ? null : message.result);
  });
  server = child;
  return child;
}

function ask(request) {
  return new Promise((resolve) => {
    const id = nextId++;
    waiting.set(id, resolve);
    start().stdin.write(JSON.stringify({ id, ...request }) + "\n");
    setTimeout(() => { if (waiting.delete(id)) resolve(null); }, 20000);
  });
}

function activate(context) {
  output = vscode.window.createOutputChannel("Sansqrit");
  const problems = vscode.languages.createDiagnosticCollection("sansqrit");
  const timers = new Map();

  async function check(document) {
    if (document.languageId !== "sansqrit") return;
    const version = document.version;
    const result = await ask({ method: "check", source: document.getText() });
    if (!result || document.version !== version || document.isClosed) return;
    problems.set(document.uri, result.map((p) => {
      const d = new vscode.Diagnostic(new vscode.Range(p.line, p.start, p.line, p.end), p.message,
        p.severity === "warning" ? vscode.DiagnosticSeverity.Warning : vscode.DiagnosticSeverity.Error);
      d.code = p.code;
      d.source = "sansqrit";
      return d;
    }));
  }

  function later(document) {
    const key = document.uri.toString();
    clearTimeout(timers.get(key));
    timers.set(key, setTimeout(() => check(document), 300));
  }

  context.subscriptions.push(
    output, problems,
    vscode.workspace.onDidOpenTextDocument(check),
    vscode.workspace.onDidChangeTextDocument((e) => later(e.document)),
    vscode.workspace.onDidCloseTextDocument((d) => problems.delete(d.uri)),
    vscode.languages.registerDefinitionProvider({ language: "sansqrit" }, {
      async provideDefinition(document, position) {
        const found = await ask({ method: "definition", source: document.getText(), line: position.line, character: position.character });
        return found ? new vscode.Location(document.uri, new vscode.Range(found.line, found.start, found.line, found.end)) : null;
      },
    }),
    { dispose() { if (server) server.kill(); } });
  vscode.workspace.textDocuments.forEach(check);
}

function deactivate() {
  if (server) server.kill();
}

module.exports = { activate, deactivate };
