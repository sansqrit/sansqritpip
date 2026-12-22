// Build the Sansqrit Function Reference (.docx) from the JSON written by function_reference_data.py.
// usage: NODE_PATH=<node_modules with docx> node tools/make_function_reference.js function_reference.json out.docx
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, LevelFormat, PageBreak, Footer, PageNumber, TableOfContents, BorderStyle,
} = require("docx");

const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = process.argv[3] || "Sansqrit_Function_Reference.docx";
const TW = 9638; // A4 text width with 2 cm margins (DXA)
const FONT = "Arial", MONO = "Consolas";
const GREY = "F2F2F2", HEAD = "1F3864", LIGHT = "D9E2F3";
const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };

const t = (text, o = {}) => new TextRun({ text: String(text ?? ""), font: o.mono ? MONO : FONT, size: o.size || (o.mono ? 17 : 19), bold: o.bold, italics: o.italics, color: o.color });
const p = (runs, o = {}) => new Paragraph({ children: Array.isArray(runs) ? runs : [typeof runs === "string" ? t(runs) : runs], spacing: { before: o.before ?? 40, after: o.after ?? 80 }, keepNext: o.keepNext, alignment: o.align, shading: o.shade ? { type: ShadingType.CLEAR, color: "auto", fill: o.shade } : undefined, indent: o.indent ? { left: o.indent } : undefined });
const code = (text) => new Paragraph({ children: [t(text, { mono: true })], spacing: { before: 20, after: 60 }, shading: { type: ShadingType.CLEAR, color: "auto", fill: GREY }, indent: { left: 120 } });
const h = (lvl, text) => new Paragraph({ heading: lvl, children: [new TextRun({ text, font: FONT })] });
const bullet = (runs) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: Array.isArray(runs) ? runs : [t(runs)], spacing: { before: 0, after: 40 } });

function table(headers, rows, widths, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const scale = TW / total;
  const w = widths.map((x) => Math.floor(x * scale));
  w[w.length - 1] += TW - w.reduce((a, b) => a + b, 0);
  const cell = (text, i, head) => new TableCell({
    width: { size: w[i], type: WidthType.DXA }, borders,
    shading: head ? { type: ShadingType.CLEAR, color: "auto", fill: LIGHT } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ children: [t(text, { bold: head, mono: !head && o.monoCols && o.monoCols.includes(i), size: o.size || 17 })], spacing: { before: 0, after: 0 } })],
  });
  return new Table({
    width: { size: TW, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: headers.map((x, i) => cell(x, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((x, i) => cell(x, i, false)) }))],
  });
}

const kids = [];
const today = new Date().toISOString().slice(0, 10);
// ------------------------------------------------------------------ title
kids.push(new Paragraph({ spacing: { before: 2400, after: 200 }, children: [new TextRun({ text: "Sansqrit", font: FONT, size: 64, bold: true, color: HEAD })] }));
kids.push(new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: `Function Reference, version ${data.version}`, font: FONT, size: 36, color: HEAD })] }));
kids.push(p([t(`Generated ${today} from the installed package by tools/function_reference_data.py, so every signature, description and status here matches the code.`, { italics: true })]));
const c = data.counts;
kids.push(p(`${data.modules.length} modules, ${data.modules.reduce((a, m) => a + m.items.length, 0)} public functions and classes, ${data.modules.reduce((a, m) => a + m.items.reduce((b, i) => b + i.methods.length, 0), 0)} methods, ${data.cli.length} CLI commands, ${c.available_functions} available decision functions and ${c.catalogued_unavailable_functions} catalogued industry functions that are not available yet.`));
kids.push(new Paragraph({ children: [new PageBreak()] }));
kids.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
kids.push(new Paragraph({ children: [new PageBreak()] }));

// ------------------------------------------------------------------ 1 reading guide
kids.push(h(HeadingLevel.HEADING_1, "1. How to read this reference"));
kids.push(p("Each entry gives the name, signature, a one-paragraph description from its docstring, its status and an example. Status values:"));
[["new in 2.0", "added in 2.0.0a1 for the V2 architecture; tested in the package test suite."],
 ["available (maturity)", "a registered decision function; the maturity says how far to trust it (production, beta, educational)."],
 ["0.3 kept", "a 0.3.6 public name kept with the same behaviour so existing code keeps working."],
 ["0.3 kept, toy / formula / classical_shortcut; warns", "a 0.3.6 helper whose answer is not computed by the algorithm its name suggests. Calling it emits SansqritMaturityWarning naming the circuit-level replacement."],
 ["not available", "listed in the roadmap; calling it raises FeatureNotAvailableError (code SQ-300). No fabricated results."]]
  .forEach(([a, b]) => kids.push(bullet([t(a + ": ", { bold: true }), t(b)])));
kids.push(p("Conventions: qubit 0 is the least significant bit; bitstrings print the highest qubit first. Every decision function returns a Result with an evidence passport (mode actually used, solver, baseline, verdict, checks, seed, input hash, versions)."));
kids.push(code("import sansqrit as sq"));
kids.push(code('r = sq.run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4); print(r.summary())'));

// ------------------------------------------------------------------ 2 summary
kids.push(h(HeadingLevel.HEADING_1, "2. What the package contains"));
kids.push(table(["Measure", "Value"], [
  ["Version", data.version], ["Registered function names", String(c.registered_functions)],
  ["Available decision functions", String(c.available_functions)], ["Catalogued, not available", String(c.catalogued_unavailable_functions)],
  ["Solver adapters", String(c.solvers)], ["Unified register rows in the catalog", String(c.register_rows)],
  ["Architecture gaps in the catalog", String(data.catalog.gaps)],
], [4, 3]));
kids.push(p(""));
kids.push(p([t("Register rows by package status and unified priority", { bold: true })], { keepNext: true }));
const statuses = ["available", "partial", "available_0_3", "partial_0_3", "out_of_package", "not_available"];
const pr = data.catalog.by_priority;
kids.push(table(["Priority", ...statuses, "total"], Object.keys(pr).map((k) => [k, ...statuses.map((s) => String(pr[k][s] || 0)), String(Object.values(pr[k]).reduce((a, b) => a + b, 0))]),
  [1.2, 1.1, 1, 1.1, 1, 1.1, 1.2, 0.8], { size: 16 }));
kids.push(p("P0 = 2.0-A credibility, P1 = 2.0-B beachhead, P2 = 2.1 after the first pilot, P3 = research backlog. Rows marked out_of_package belong to the visual builder, the website or business work."));

// ------------------------------------------------------------------ 3 decision functions
kids.push(h(HeadingLevel.HEADING_1, "3. Decision functions (sq.run)"));
kids.push(p("Run any of these with sq.run(name, inputs, mode=..., solver=..., seed=..., time_limit=..., max_cost=..., compare_quantum=..., allow_fallback=..., store=...). sq.plan takes the same arguments and only plans."));
const avail = data.manifests.filter((m) => m.available).sort((a, b) => a.name.localeCompare(b.name));
for (const m of avail) {
  kids.push(h(HeadingLevel.HEADING_2, `${m.name}: ${m.title}`));
  kids.push(p(m.description));
  kids.push(table(["Field", "Value"], [
    ["Status", `available, maturity ${m.maturity}, version ${m.version}`], ["Modes", m.modes.join(", ")],
    ["Solvers", m.solvers.join(", ")], ["Optional extras", m.extras.join(", ") || "none"],
    ["Outputs", m.outputs.join(", ")], ["Register rows", m.register_ids.join(", ")], ["Limitations", m.limitations || "none stated"],
  ], [1.3, 5]));
  kids.push(p([t("Inputs", { bold: true })], { keepNext: true }));
  kids.push(table(["Input", "Type", "Required", "Default", "Description"], m.inputs.map((i) => [i.name, i.type, i.required ? "yes" : "no", i.default == null ? "" : JSON.stringify(i.default), i.description]), [1.3, 1.5, 0.7, 0.8, 3], { monoCols: [0] }));
  kids.push(p([t("Example", { bold: true })], { keepNext: true }));
  kids.push(code(m.example));
}

// ------------------------------------------------------------------ 4 unavailable
kids.push(h(HeadingLevel.HEADING_1, "4. Catalogued functions that are not available"));
kids.push(p("These names come from the Industry Use Cases rows of the unified register. sq.search and sq.describe find them; sq.run raises FeatureNotAvailableError (SQ-300) and names the closest available function."));
const un = data.manifests.filter((m) => !m.available).sort((a, b) => a.name.localeCompare(b.name));
kids.push(table(["Function name", "Register row", "Use case"], un.map((m) => [m.name, m.register_ids.join(", "), m.title]), [3, 1, 4], { monoCols: [0], size: 15 }));

// ------------------------------------------------------------------ 5 python API
kids.push(h(HeadingLevel.HEADING_1, "5. Python API by module"));
kids.push(p("Modules are grouped by the layer of the V2 target architecture they implement. Modules marked (0.3) are carried over from 0.3.6 with their public API unchanged."));
for (const mod of data.modules) {
  if (!mod.items.length) continue;
  kids.push(h(HeadingLevel.HEADING_2, `${mod.title} (${mod.module})`));
  kids.push(p([t(`Layer: ${mod.layer}. `, { bold: true }), t(mod.doc || "")]));
  for (const it of mod.items) {
    kids.push(p([t(it.name, { bold: true, mono: true, size: 19 }), t(`  ${it.kind}  `, { italics: true, color: "595959" }), t(`status: ${it.status}`, { color: "2F5496" })], { keepNext: true, before: 120, after: 20 }));
    kids.push(code(`${it.name}${it.signature}`));
    if (it.description) kids.push(p(it.description));
    kids.push(p([t("Example: ", { bold: true, size: 17 }), t(it.example, { mono: true })], { after: 60 }));
    if (it.methods.length) {
      kids.push(table(["Method", "Signature", "Description"], it.methods.map((mm) => [mm.name, mm.signature.length > 90 ? mm.signature.slice(0, 87) + "..." : mm.signature, mm.description]), [1.3, 2.7, 3], { monoCols: [0, 1], size: 15 }));
      kids.push(p("", { after: 40 }));
    }
  }
}

// ------------------------------------------------------------------ 6 CLI
kids.push(h(HeadingLevel.HEADING_1, "6. Command-line interface (sansqrit ...)"));
kids.push(p("Installed as the sansqrit command (also python -m sansqrit). Errors print their stable code and a hint."));
for (const cmd of data.cli) {
  kids.push(h(HeadingLevel.HEADING_2, `sansqrit ${cmd.name}`));
  kids.push(p([t(cmd.help || "", {}), t(`  (status: ${cmd.status})`, { color: "2F5496" })]));
  kids.push(code(cmd.usage.replace(/\s+/g, " ")));
  if (cmd.options.length) kids.push(table(["Argument", "Help"], cmd.options.map((o) => [o.flags, o.help]), [2, 5], { monoCols: [0], size: 15 }));
}
kids.push(p([t("Examples", { bold: true })], { keepNext: true }));
["sansqrit search routing --catalog", "sansqrit fplan logistics.vehicle_routing --input orders.xlsx",
 "sansqrit solve finance.portfolio_allocation --input portfolio.json --compare-quantum --evidence pack.html",
 "sansqrit catalog --status available --priority P1", "sansqrit convert circuit.qasm circuit.sqir",
 "sansqrit tariffs --provider ibm --device pay_as_you_go --minutes 2", "sansqrit worker --host 0.0.0.0 --token $SANSQRIT_WORKER_TOKEN"].forEach((x) => kids.push(code(x)));

// ------------------------------------------------------------------ 7 errors
kids.push(h(HeadingLevel.HEADING_1, "7. Error codes"));
kids.push(table(["Code", "Exception", "Meaning", "Remediation"], data.errors.map((e) => [e.code, e.name, e.description, e.remediation]), [0.8, 1.8, 3, 3], { monoCols: [0, 1], size: 15 }));

// ------------------------------------------------------------------ 8 solvers
kids.push(h(HeadingLevel.HEADING_1, "8. Solver adapters"));
kids.push(table(["Solver", "Kind", "Exact", "Extra", "Description"], data.solvers.map((s) => [s.name, s.kind, s.exact ? "yes" : "no", s.extra || "base", s.description]), [1.8, 0.8, 0.6, 0.8, 4], { monoCols: [0], size: 15 }));

// ------------------------------------------------------------------ 9 catalog implemented rows
kids.push(h(HeadingLevel.HEADING_1, "9. Register rows implemented or partly implemented"));
kids.push(p("Every register row and gap whose package status is available, partial, available_0_3 or partial_0_3, with the API that covers it. The other rows are listed by sansqrit catalog --status not_available, and the full table is exported by sansqrit catalog --export catalog.xlsx."));
const rowsImpl = data.catalog_rows.filter((r) => ["available", "partial", "available_0_3", "partial_0_3"].includes(r.status));
kids.push(table(["Row", "Status", "Pri.", "Feature", "API / note"], rowsImpl.map((r) => [r.id, r.status, r.priority || "-", r.feature, [r.apis.join("; "), r.note].filter(Boolean).join(" | ")]), [0.9, 1, 0.45, 3, 3.4], { size: 14 }));

const doc = new Document({
  features: { updateFields: true },
  creator: "Sansqrit", title: `Sansqrit ${data.version} Function Reference`,
  styles: {
    default: { document: { run: { font: FONT, size: 19 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: HEAD }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 25, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 260, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 240 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: `Sansqrit ${data.version} Function Reference   page `, font: FONT, size: 16, color: "808080" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "808080" })] })] }) },
    children: kids,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
