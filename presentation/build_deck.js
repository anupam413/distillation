"use strict";
/*
Builds the talk as an editable PowerPoint file: presentation/kd_distillation_talk.pptx

    python -m presentation.export_data     # chart numbers from results/ -> presentation/chart_data.json
    cd presentation && npm install         # once: installs pptxgenjs into presentation/node_modules
    node presentation/build_deck.js        # writes the .pptx

- Speaker notes come from script.md: each "## Slide N · ..." section becomes slide N's notes. Edit the
  script there and rebuild, so the printed script and the notes stay the same.
- All charts are native PowerPoint charts (right-click → Edit Data in PowerPoint). Their numbers come
  from chart_data.json; the other numbers on the slides are typed below and match paper/numbers_test.md.
- pptxgenjs cannot write per-series markers, dashes or error bars, so patchCharts() rewrites each
  chart's series after the file is written.
*/
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
const { applyTheme } = require("./lib/apply_theme.js");

const HERE = __dirname;
const OUT = path.join(HERE, "kd_distillation_talk.pptx");
const DATA = JSON.parse(fs.readFileSync(path.join(HERE, "chart_data.json"), "utf8"));
const DECK_TITLE = "When Does Distillation Pay Off?";

// Theme: ink and slate text, one burnt-orange accent, and the paper's three method colours.
const THEME = {
  name: "Distillation",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14202E", // ink: titles, dark slides
    lt1: "FFFFFF",
    dk2: "3C4757", // body text
    lt2: "F0F2F5", // card fill
    accent1: "B4470F", // accent: eyebrows, key numbers
    accent2: "257DE0", // SFT
    accent3: "F47230", // word-level KD
    accent4: "00B894", // sequence-level KD
    accent5: "5F6B7A", // muted text, teacher
    accent6: "FBEEE6", // highlight fill
    hlink: "1F6FC5",
    folHlink: "5F6B7A",
  },
};
const HEX = {
  ...THEME.colors,
  line: "D5DAE1",
  grid: "E3E7EC",
  onDark: "F7F6F2",
  onDarkSoft: "C9D3DF",
  kdOnDark: "F47230",
  kdLight: "F8A378", // KD, not significant (categories chart)
  white: "FFFFFF",
};
const M = { sft: HEX.accent2, kd: HEX.accent3, seq: HEX.accent4, teacher: HEX.accent5 };

const W = 13.333, MX = 0.75, CW = W - 2 * MX;
const HEAD = "+mj-lt"; // theme heading font (Cambria), for card headings and big numbers

// ------------------------------------------------------------------------------------------
// Speaker notes from script.md
// ------------------------------------------------------------------------------------------
function readNotes() {
  const md = fs.readFileSync(path.join(HERE, "script.md"), "utf8").replace(/\r\n/g, "\n");
  const notes = {};
  for (const part of md.split(/^## /m).slice(1)) {
    const m = part.match(/^Slide (\d+) · ([^\n]*)\n([\s\S]*)$/);
    if (!m) continue;
    const body = m[3].trim()
      .replace(/\*\[([\s\S]*?)\]\*/g, "[$1]") // cues keep their brackets
      .replace(/\*\*([\s\S]*?)\*\*/g, "$1")
      .replace(/\*([\s\S]*?)\*/g, "$1")
      .replace(/([^\n])\n(?!\n|- )[ \t]*/g, "$1 "); // unwrap lines; keep paragraphs and list items
    notes[Number(m[1])] = `SLIDE ${m[1]} · ${m[2]}\n\n${body}`;
  }
  return notes;
}
const NOTES = readNotes();

// ------------------------------------------------------------------------------------------
// Deck, layouts and helpers
// ------------------------------------------------------------------------------------------
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = DECK_TITLE;
pres.subject = "Knowledge distillation from Llama-3.2-3B to Llama-3.2-1B";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

function footer(dark) {
  const color = dark ? HEX.onDarkSoft : HEX.accent5;
  return [{ text: { text: DECK_TITLE, options: { x: MX, y: 6.95, w: 6, h: 0.3, fontSize: 11, color, margin: 0, isTextBox: true } } }];
}
function contentLayout(name, dark) {
  pres.defineSlideMaster({
    title: name,
    background: { color: dark ? HEX.dk1 : HEX.lt1 },
    objects: [
      { placeholder: { options: { name: "eyebrow", type: "body", x: MX, y: 0.5, w: CW, h: 0.32, fontSize: 14, bold: true, charSpacing: 1,
        color: dark ? HEX.kdOnDark : HEX.accent1, margin: 0, valign: "top", bullet: false }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.84, w: CW, h: 0.72, fontFace: THEME.headFontFace, fontSize: 34,
        bold: true, color: dark ? HEX.onDark : HEX.dk1, margin: 0, valign: "top", align: "left" }, text: "" } },
      ...footer(dark),
    ],
    slideNumber: { x: W - MX - 1, y: 7.0, w: 1, h: 0.3, fontSize: 11, color: dark ? HEX.onDarkSoft : HEX.accent5, align: "right", margin: 0 },
  });
}
contentLayout("CONTENT", false);
contentLayout("CONTENT_DARK", true);
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: MX, y: 0.75, w: CW, h: 0.4, fontSize: 16, bold: true, charSpacing: 1,
      color: HEX.kdOnDark, margin: 0, valign: "top", bullet: false }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.6, w: CW, h: 2.4, fontFace: THEME.headFontFace, fontSize: 54,
      bold: true, color: HEX.onDark, margin: 0, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: MX, y: 4.25, w: 10.4, h: 0.95, fontSize: 20, color: HEX.onDarkSoft,
      margin: 0, valign: "top", bullet: false }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: MX, y: 6.4, w: CW, h: 0.4, fontSize: 16, color: HEX.onDarkSoft,
      margin: 0, valign: "top", bullet: false }, text: "" } },
  ],
});

let slideNo = 0;
const sections = new Set();
function newSlide(layout, section) {
  slideNo += 1;
  if (!sections.has(section)) {
    pres.addSection({ title: section }); // just before the section's first slide
    sections.add(section);
  }
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  if (!NOTES[slideNo]) throw new Error(`script.md has no "## Slide ${slideNo} · ..." section`);
  s.addNotes(NOTES[slideNo]);
  return s;
}
function content(section, eyebrow, title, dark = false) {
  const s = newSlide(dark ? "CONTENT_DARK" : "CONTENT", section);
  s.addText(eyebrow, { placeholder: "eyebrow", bullet: false, align: "left" });
  s.addText(title, { placeholder: "title", align: "left" });
  return s;
}
function text(s, t, o) {
  s.addText(t, { isTextBox: true, margin: 0, valign: "top", fontSize: 18, color: C.text2, ...o });
}
function card(s, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: o.fill || C.background2 }, objectName: o.name });
}
function dot(s, x, y, color, size = 0.2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: size, h: size, rectRadius: 0.05, fill: { color } });
}
function colourKey(s, y) {
  const items = [[M.sft, "SFT", 1.05], [M.kd, "Word-level KD", 2.25], [M.seq, "Sequence-level KD", 2.6]];
  let x = MX;
  for (const [color, label, w] of items) {
    dot(s, x, y + 0.06, color, 0.22);
    text(s, label, { x: x + 0.34, y, w: w - 0.34, h: 0.34, fontSize: 16, color: HEX.onDarkSoft, valign: "middle" });
    x += w + 0.25;
  }
}
const sign = (v, d = 2) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);

// Chart styling shared by every chart, so axes and labels look the same throughout.
const AXES = {
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 13, valAxisLabelFontSize: 13,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLineColor: HEX.line, valAxisLineShow: false,
  valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 13, legendColor: HEX.dk2,
  valAxisTitleColor: HEX.accent5, valAxisTitleFontSize: 13, valAxisTitleFontFace: "+mn-lt",
  catAxisTitleColor: HEX.accent5, catAxisTitleFontSize: 13, catAxisTitleFontFace: "+mn-lt",
};
const CHART_PATCHES = []; // one entry per addChart call, in order (pptxgenjs numbers charts that way)

// ------------------------------------------------------------------------------------------
// Slides
// ------------------------------------------------------------------------------------------
// 1 · Title
{
  const s = newSlide("TITLE_DARK", "Why");
  s.addText("Advanced Artificial Intelligence · Final project", { placeholder: "eyebrow", bullet: false });
  s.addText("When Does Distillation\nPay Off?", { placeholder: "title", align: "left" });
  s.addText("Data budget and teacher-signal sparsity in distilling\na LoRA-tuned Llama-3.2-3B into Llama-3.2-1B",
    { placeholder: "subtitle", bullet: false });
  s.addText("[Your name] · [Date]", { placeholder: "byline", bullet: false });
  colourKey(s, 5.45);
}

// 2 · Motivation
{
  const s = content("Why", "Motivation", "Small models are cheap to serve, but weaker");
  const w = (CW - 0.4) / 2, y = 1.9, h = 2.85;
  const cards = [
    ["Teacher", "Llama-3.2-3B + LoRA", [["36.9", "test ROUGE-L"], ["36", "tokens/s, one request"], ["8.9", "GB of GPU memory"]]],
    ["Student, plain fine-tuning", "Llama-3.2-1B", [["35.2", "test ROUGE-L"], ["62", "tokens/s, one request"], ["3.8", "GB of GPU memory"]]],
  ];
  cards.forEach(([label, model, metrics], i) => {
    const x = MX + i * (w + 0.4);
    card(s, x, y, w, h, { name: label });
    text(s, label, { x: x + 0.4, y: y + 0.35, w: w - 0.8, h: 0.3, fontSize: 14, bold: true, color: C.accent5 });
    text(s, model, { x: x + 0.4, y: y + 0.7, w: w - 0.8, h: 0.5, fontSize: 24, bold: true, fontFace: HEAD, color: C.text1 });
    const mw = (w - 0.8) / 3;
    metrics.forEach(([num, lab], j) => {
      text(s, num, { x: x + 0.4 + j * mw, y: y + 1.45, w: mw - 0.1, h: 0.65, fontSize: 40, bold: true, fontFace: HEAD, color: C.text1 });
      text(s, lab, { x: x + 0.4 + j * mw, y: y + 2.12, w: mw - 0.15, h: 0.55, fontSize: 14 });
    });
  });
  text(s, "Knowledge distillation (KD) trains the small model to imitate the large one. When is that worth it, compared with fine-tuning the small model on the same data?",
    { x: MX, y: 5.15, w: CW, h: 1.0, fontSize: 20, color: C.text1 });
}

// 3 · Research questions
{
  const s = content("Why", "Research questions", "Three questions a practitioner would ask");
  const w = (CW - 0.8) / 3, y = 1.9, h = 4.3;
  const qs = [
    ["RQ1", "Does distillation beat fine-tuning?", "Same data, steps and settings; only the training target differs. Which kinds of tasks gain?"],
    ["RQ2", "Does it help more when data is scarce?", "The student gets 10% to 100% of the training data; the teacher always uses all of it."],
    ["RQ3", "How much of the teacher is needed?", "Keep only the teacher’s top 1, 10 or 100 tokens per position: 400 to 40,000 times less to store."],
  ];
  qs.forEach(([rq, q, d], i) => {
    const x = MX + i * (w + 0.4);
    card(s, x, y, w, h, { name: rq });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.4, y: y + 0.4, w: 0.95, h: 0.42, rectRadius: 0.21, fill: { color: C.accent6 } });
    text(s, rq, { x: x + 0.4, y: y + 0.4, w: 0.95, h: 0.42, fontSize: 15, bold: true, color: C.accent1, align: "center", valign: "middle" });
    text(s, q, { x: x + 0.4, y: y + 1.05, w: w - 0.8, h: 1.3, fontSize: 24, bold: true, fontFace: HEAD, color: C.text1 });
    text(s, d, { x: x + 0.4, y: y + 2.5, w: w - 0.8, h: 1.6, fontSize: 17 });
  });
}

// 4 · Method
{
  const s = content("How", "Method", "One teacher, three ways to train the student");
  card(s, MX, 1.85, CW, 0.7, { fill: C.text1, name: "Teacher" });
  dot(s, MX + 0.35, 2.1, HEX.onDarkSoft);
  text(s, [
    { text: "Teacher   ", options: { bold: true, color: HEX.onDark } },
    { text: "Llama-3.2-3B + LoRA (rank 16), trained once on all data, then frozen", options: { color: HEX.onDarkSoft } },
  ], { x: MX + 0.75, y: 1.85, w: CW - 1.0, h: 0.7, fontSize: 18, valign: "middle" });
  const w = (CW - 0.8) / 3, y = 2.8, h = 3.0;
  const ms = [
    [M.sft, "SFT", "Learns from the reference answers", "Loss: cross-entropy"],
    [M.kd, "Word-level KD", "Learns from the teacher’s next-token distributions, softened at τ = 2", "Loss: ½ cross-entropy + ½ τ²·KL"],
    [M.seq, "Sequence-level KD", "Learns from the teacher’s own greedy answers", "Loss: cross-entropy"],
  ];
  ms.forEach(([color, name, what, loss], i) => {
    const x = MX + i * (w + 0.4);
    card(s, x, y, w, h, { name });
    dot(s, x + 0.4, y + 0.47, color);
    text(s, name, { x: x + 0.72, y: y + 0.35, w: w - 0.92, h: 0.45, fontSize: 20, bold: true, fontFace: HEAD, color: C.text1, valign: "middle" });
    text(s, what, { x: x + 0.4, y: y + 1.0, w: w - 0.8, h: 1.25, fontSize: 18 });
    text(s, loss, { x: x + 0.4, y: y + 2.35, w: w - 0.8, h: 0.4, fontSize: 15, color: C.accent5 });
  });
  text(s, "All students: Llama-3.2-1B, full fine-tuning, same data, steps, settings and seeds. Each keeps its best epoch by validation ROUGE-L.",
    { x: MX, y: 6.05, w: CW, h: 0.5, fontSize: 14, color: C.accent5 });
}

// 5 · Experimental design
{
  const s = content("How", "Experimental design", "A controlled, repeated experiment");
  const w = (CW - 3 * 0.35) / 4, y = 1.9, h = 2.75;
  const tiles = [
    ["12,860", "Dolly-15k training examples; 500 for validation and 500 for test"],
    ["4", "student data budgets: 10, 25, 50 and 100% of the training set"],
    ["3", "seeds per setting; 69 training runs, about 40 GPU-hours on V100s"],
    ["10,000", "bootstrap resamples per paired test, Holm-corrected for multiple tests"],
  ];
  tiles.forEach(([num, lab], i) => {
    const x = MX + i * (w + 0.35);
    card(s, x, y, w, h);
    text(s, num, { x: x + 0.3, y: y + 0.35, w: w - 0.6, h: 0.8, fontSize: 40, bold: true, fontFace: HEAD, color: C.text1 });
    text(s, lab, { x: x + 0.3, y: y + 1.25, w: w - 0.6, h: 1.3, fontSize: 16 });
  });
  text(s, "Every choice was fixed on the validation split before the test split was opened. All numbers in this talk are test ROUGE-L.",
    { x: MX, y: 5.05, w: CW, h: 1.0, fontSize: 20, color: C.text1 });
}

// Table styling shared by slides 6 and 13
const RULE = { type: "solid", pt: 0.75, color: HEX.line };
const NONE = { type: "none" };
function tableRows(header, rows, highlight = []) {
  const cell = (t, i, o = {}) => ({ text: t, options: { align: i === 0 ? "left" : "right", border: [NONE, NONE, RULE, NONE], ...o } });
  return [
    header.map((t, i) => cell(t, i, { bold: true, color: HEX.dk1, border: [NONE, NONE, { type: "solid", pt: 1.25, color: HEX.dk2 }, NONE] })),
    ...rows.map((r, j) => r.map((t, i) => cell(t, i, highlight.includes(j) ? { fill: { color: HEX.accent6 } } : {}))),
  ];
}

// 6 · RQ1
{
  const s = content("Findings", "RQ1 · Distillation vs. fine-tuning, all data", "Both kinds of KD add about 1.2 ROUGE-L");
  s.addTable(tableRows(["Model", "ROUGE-L", "vs. SFT [95% interval]"], [
    ["1B base model", "20.97", "–"],
    ["1B SFT", "35.20 ± 0.31", "–"],
    ["1B word-level KD", "36.39 ± 0.27", "+1.19 [+0.15, +2.22]"],
    ["1B sequence-level KD", "36.42 ± 0.17", "+1.22 [−0.02, +2.46]"],
    ["3B teacher", "36.85", "+1.64 [+0.07, +3.21]"],
  ], [2, 3]), { x: MX, y: 1.95, w: 7.7, colW: [3.0, 2.0, 2.7], rowH: 0.52, fontSize: 17, color: HEX.dk2, valign: "middle",
    margin: [0.05, 0.12, 0.05, 0.12], objectName: "RQ1 table" });
  text(s, "72%", { x: 8.95, y: 1.95, w: 3.6, h: 1.15, fontSize: 72, bold: true, fontFace: HEAD, color: C.accent1 });
  text(s, "of the gap between fine-tuning and the teacher is closed by word‑level KD (74% by sequence‑level KD)",
    { x: 8.95, y: 3.2, w: 3.6, h: 1.6, fontSize: 18 });
  text(s, "Mean ± SD over 3 seeds; paired bootstrap over 500 test examples. KD vs. sequence-level KD: −0.03, no difference. After Holm correction over the three comparisons, neither gain is significant alone; the next slides show it repeats at every data budget.",
    { x: MX, y: 5.55, w: CW, h: 0.95, fontSize: 14, color: C.accent5 });
}

// 7 · Categories (native bar chart; the significant bar is darker)
{
  const s = content("Findings", "RQ1 · By task category", "The gain comes from question answering");
  const cats = DATA.categories;
  const vals = cats.map((c) => Math.round(c.diff * 10) / 10 || 0);
  s.addChart(pres.charts.BAR, [{ name: "KD minus SFT by category", labels: cats.map((c) => `${c.name} (${c.n})`), values: vals }], {
    x: MX, y: 1.8, w: CW, h: 4.3, barDir: "bar", catAxisOrientation: "maxMin", barGapWidthPct: 45,
    valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 3.4, ...AXES, valGridLine: { style: "none" }, showLegend: false,
    catAxisLabelFontSize: 16, catAxisLabelColor: HEX.dk1, chartColors: [HEX.kdLight], objectName: "Category chart",
  });
  CHART_PATCHES.push({ match: "KD minus SFT by category", kind: "bar", series: [{
    color: HEX.kdLight, pointColors: cats.map((c) => (c.sig ? M.kd : null)),
    labels: { format: "+0.0;-0.0;0.0", size: 15, bold: true, color: HEX.dk1, pos: "outEnd" },
  }] });
  text(s, "Word-level KD minus SFT, test ROUGE-L, all data, mean over 3 seeds; test examples per category in brackets. Darker bar: significant after Holm correction over the 8 categories (closed QA: p = 0.03 before correction).",
    { x: MX, y: 6.2, w: CW, h: 0.55, fontSize: 13, color: C.accent5 });
}

// 8 · Deployment (dark)
{
  const s = content("Findings", "RQ1 · Deployment", "Near-teacher quality at under half the cost", true);
  const w = (CW - 2 * 0.5) / 3;
  const stats = [
    ["98.8%", "of the teacher’s ROUGE-L kept by the distilled 1B student (36.4 vs. 36.9)"],
    ["2.2×", "faster generation at batch size 32 (1.7× for a single request)"],
    ["2.4×", "less GPU memory (3.8 vs. 8.9 GB at batch size 32)"],
  ];
  stats.forEach(([num, lab], i) => {
    const x = MX + i * (w + 0.5);
    text(s, num, { x, y: 2.3, w, h: 1.2, fontSize: 72, bold: true, fontFace: HEAD, color: HEX.onDark });
    text(s, lab, { x, y: 3.6, w: w - 0.2, h: 1.3, fontSize: 19, color: HEX.onDarkSoft });
  });
  text(s, "One V100, fp16, greedy decoding, exactly 128 new tokens per prompt. A trained student runs exactly like the 1B base model, and the merged teacher like the 3B base model.",
    { x: MX, y: 5.8, w: CW, h: 0.7, fontSize: 14, color: HEX.onDarkSoft });
}

// 9 · RQ2 (two native charts)
{
  const s = content("Findings", "RQ2 · Data budget", "The gain is +1.0 to +1.3 at every data budget");
  const labels = DATA.fractions.map((f) => `${f}%`);
  const B = DATA.budget;
  text(s, "Test ROUGE-L by student data budget", { x: MX, y: 1.8, w: 6.5, h: 0.35, fontSize: 16, bold: true, color: C.text1 });
  s.addChart(pres.charts.LINE, [
    { name: "SFT", labels, values: B.sft.mean },
    { name: "Word-level KD", labels, values: B.kd.mean },
    { name: "Sequence-level KD", labels, values: B.seqkd.mean },
    { name: "Teacher (3B + LoRA, all data)", labels, values: labels.map(() => DATA.teacher) },
  ], {
    x: MX - 0.1, y: 2.15, w: 6.75, h: 3.95, ...AXES, valAxisMinVal: 32, valAxisMaxVal: 37.5, valAxisMajorUnit: 1,
    valAxisLabelFormatCode: "0", showValAxisTitle: true, valAxisTitle: "ROUGE-L", showCatAxisTitle: true,
    catAxisTitle: "Student data (% of 12,860 examples)", chartColors: [M.sft, M.kd, M.seq, M.teacher], objectName: "RQ2 scores chart",
  });
  const sd = (k) => ({ plus: B[k].sd, minus: B[k].sd, color: M[k === "seqkd" ? "seq" : k], w: 1.25 });
  CHART_PATCHES.push({ match: "Teacher (3B + LoRA, all data)", kind: "line", series: [
    { color: M.sft, line: { w: 2.25 }, marker: { symbol: "circle", size: 9, edge: HEX.white }, err: sd("sft") },
    { color: M.kd, line: { w: 2.25 }, marker: { symbol: "square", size: 8, edge: HEX.white }, err: sd("kd") },
    { color: M.seq, line: { w: 2.25 }, marker: { symbol: "triangle", size: 9, edge: HEX.white }, err: sd("seqkd") },
    { color: M.teacher, line: { w: 1.5, dash: "dash" } },
  ] });

  text(s, "Gain over SFT at the same budget, 95% interval", { x: 7.7, y: 1.8, w: 4.9, h: 0.35, fontSize: 16, bold: true, color: C.text1 });
  const G = DATA.gain;
  s.addChart(pres.charts.BAR, [
    { name: "Word-level KD − SFT", labels, values: G.kd.map((r) => r.diff) },
    { name: "Sequence-level KD − SFT", labels, values: G.seqkd.map((r) => r.diff) },
  ], {
    x: 7.6, y: 2.15, w: 4.98, h: 3.95, barDir: "col", barGapWidthPct: 60, ...AXES, valAxisMinVal: -0.5, valAxisMaxVal: 2.5,
    valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "+0.0;-0.0;0", catAxisLabelPos: "low", showCatAxisTitle: true,
    catAxisTitle: "Student data (%)", chartColors: [M.kd, M.seq], objectName: "RQ2 gain chart",
  });
  const ci = (rows) => ({ plus: rows.map((r) => r.high - r.diff), minus: rows.map((r) => r.diff - r.low), color: HEX.dk2, w: 1.25 });
  CHART_PATCHES.push({ match: "Word-level KD − SFT", kind: "bar", series: [
    { color: M.kd, err: ci(G.kd) }, { color: M.seq, err: ci(G.seqkd) },
  ] });

  const t = DATA.trend.kd;
  text(s, [
    { text: "Gain at 100% minus gain at 10%: " },
    { text: sign(t.diff), options: { bold: true, color: C.text1 } },
    { text: ` (95% interval ${sign(t.low)} to ${sign(t.high)}), so no trend. KD with 50% of the data ≈ SFT with all of it (−0.05).` },
  ], { x: MX, y: 6.25, w: CW, h: 0.45, fontSize: 15 });
}

// 10 · 10-epoch control
{
  const s = content("Findings", "RQ2 · Control: 10% of the data, 10 epochs", "Trained longer, SFT overfits and KD does not");
  const E = DATA.epochs;
  const labels = E.sft.mean.map((_, i) => String(i + 1));
  text(s, "Validation ROUGE-L after each epoch, 10% of the data", { x: MX, y: 1.8, w: 7.4, h: 0.35, fontSize: 16, bold: true, color: C.text1 });
  s.addChart(pres.charts.LINE, [
    { name: "SFT, 10 epochs", labels, values: E.sft.mean },
    { name: "Word-level KD, 10 epochs", labels, values: E.kd.mean },
    { name: "Sequence-level KD, 10 epochs", labels, values: E.seqkd.mean },
  ], {
    x: MX - 0.1, y: 2.15, w: 7.55, h: 4.0, ...AXES, valAxisMinVal: 29, valAxisMaxVal: 35, valAxisMajorUnit: 1,
    valAxisLabelFormatCode: "0", showValAxisTitle: true, valAxisTitle: "ROUGE-L (validation)", showCatAxisTitle: true,
    catAxisTitle: "Epoch (cosine learning-rate schedule over all 10 epochs)", chartColors: [M.sft, M.kd, M.seq], objectName: "Epoch chart",
  });
  const sd = (k, color) => ({ plus: E[k].sd, minus: E[k].sd, color, w: 1 });
  CHART_PATCHES.push({ match: "SFT, 10 epochs", kind: "line", series: [
    { color: M.sft, line: { w: 2.25 }, marker: { symbol: "circle", size: 8, edge: HEX.white }, err: sd("sft", M.sft) },
    { color: M.kd, line: { w: 2.25 }, marker: { symbol: "square", size: 7, edge: HEX.white }, err: sd("kd", M.kd) },
    { color: M.seq, line: { w: 2.25 }, marker: { symbol: "triangle", size: 8, edge: HEX.white }, err: sd("seqkd", M.seq) },
  ] });
  const stats = [
    ["31.9 → 30.0", "SFT validation ROUGE-L, from epoch 2 to epoch 10", C.text1],
    ["+1.62", "KD minus SFT on test when both train 10 epochs (p < 0.001)", C.accent1],
    ["+1.12", "KD at 10 epochs vs. SFT at its best length (3 epochs): no larger gain than before", C.text1],
  ];
  stats.forEach(([num, lab, color], i) => {
    const y = 2.0 + i * 1.38;
    text(s, num, { x: 8.65, y, w: 3.93, h: 0.55, fontSize: 30, bold: true, fontFace: HEAD, color });
    text(s, lab, { x: 8.65, y: y + 0.58, w: 3.93, h: 0.75, fontSize: 15 });
  });
  text(s, "The cosine learning-rate schedule spans all 10 epochs, so this is not a pure test of the number of steps.",
    { x: MX, y: 6.3, w: CW, h: 0.4, fontSize: 13, color: C.accent5 });
}

// 11 · RQ3 (dot plot as a line chart without lines)
{
  const s = content("Findings", "RQ3 · Top-k teacher signal, 25% of the data", "Keeping only the top-k tokens loses the gain");
  const T = DATA.topk;
  const inner = T.map((r) => `${r.label}\n${Math.round(100 * r.mass)}%`);
  const outer = T.map((r, i) => (i === 0 || T[i - 1].tau !== r.tau ? `τ = ${r.tau}` : ""));
  const labels = [inner, outer];
  const pick = (tau) => T.map((r) => (r.tau === tau ? r.mean : null));
  text(s, "Test ROUGE-L, word-level KD students (mean ± SD, 3 seeds)", { x: MX, y: 1.8, w: 7.4, h: 0.35, fontSize: 16, bold: true, color: C.text1 });
  s.addChart(pres.charts.LINE, [
    { name: "KD, τ = 2", labels, values: pick(2) },
    { name: "KD, τ = 1", labels, values: pick(1) },
    { name: "SFT, 25% data", labels, values: T.map(() => DATA.sft25) },
  ], {
    x: MX - 0.1, y: 2.15, w: 7.55, h: 4.0, ...AXES, catAxisMultiLevelLabels: true, valAxisMinVal: 32.5, valAxisMaxVal: 35,
    valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0", showValAxisTitle: true, valAxisTitle: "ROUGE-L", displayBlanksAs: "gap",
    chartColors: [M.kd, M.kd, M.sft], objectName: "Top-k chart",
  });
  const sd = (tau) => {
    const v = T.map((r) => (r.tau === tau ? r.sd : null));
    return { plus: v, minus: v, color: M.kd, w: 1.25 };
  };
  const lab = { format: "0.00", size: 12, bold: false, color: HEX.dk2, pos: "r" };
  CHART_PATCHES.push({ match: "SFT, 25% data", kind: "line", series: [
    { color: M.kd, marker: { symbol: "square", size: 10, edge: HEX.white }, err: sd(2), labels: lab },
    { color: M.kd, marker: { symbol: "square", size: 9, fill: HEX.white, edge: M.kd, edgeW: 2 }, err: sd(1), labels: lab },
    { color: M.sft, line: { w: 1.75, dash: "dash" } },
  ] });
  const full = T.find((r) => r.key === "full_T2");
  const stats = [
    [sign(full.mean - DATA.sft25, 1), "full KD at τ = 2 over SFT: the only clear gain", C.accent1],
    ["≤ 22%", "of that gain kept by top-1, top-10 or top-100, though top-100 needs 400× less storage", C.text1],
    ["23–47%", "of the softened teacher probability sits in the top 1–100 tokens: most is in the tail", C.text1],
  ];
  stats.forEach(([num, l, color], i) => {
    const y = 2.0 + i * 1.38;
    text(s, num, { x: 8.65, y, w: 3.93, h: 0.55, fontSize: 30, bold: true, fontFace: HEAD, color });
    text(s, l, { x: 8.65, y: y + 0.58, w: 3.93, h: 0.75, fontSize: 15 });
  });
  text(s, "Percentages under the labels: share of the softened teacher probability that top-k keeps. At τ = 1, full KD is no better than SFT (33.50 vs. 33.55). No single top-k difference survives Holm correction.",
    { x: MX, y: 6.3, w: CW, h: 0.45, fontSize: 13, color: C.accent5 });
}

// 12 · Qualitative example
{
  const s = content("Meaning", "Analysis · What ROUGE-L rewards", "Some gains are real fixes, some are wording");
  card(s, MX, 1.85, CW, 1.3);
  text(s, [
    { text: "“Classify the overall sentiment of this piece of text as either positive or negative: The little girl really wanted to buy that beautiful dress but her mom did not have enough money.”   " },
    { text: "Reference: Negative", options: { bold: true, color: C.text1 } },
  ], { x: MX + 0.35, y: 1.85, w: CW - 0.7, h: 1.3, fontSize: 17, valign: "middle" });
  const rows = [
    [M.sft, "SFT", "This sentence has a positive sentiment. The little girl really wanted to buy that beautiful dress.", "0.0 · wrong"],
    [M.kd, "KD", "Negative", "100.0 · right"],
    [M.teacher, "Teacher", "The overall sentiment of this sentence is negative. The little girl wanted to buy a dress but her mom did not have enough money.", "8.0 · right, wordy"],
  ];
  rows.forEach(([color, who, what, score], i) => {
    const y = 3.45 + i * 0.85;
    if (i > 0) s.addShape(pres.shapes.LINE, { x: MX, y: y - 0.12, w: CW, h: 0, line: { color: HEX.line, width: 0.75 } });
    dot(s, MX, y + 0.07, color);
    text(s, who, { x: MX + 0.32, y, w: 1.3, h: 0.35, fontSize: 18, bold: true, color: C.text1 });
    text(s, what, { x: MX + 1.75, y, w: 7.55, h: 0.7, fontSize: 16 });
    text(s, score, { x: MX + 9.5, y, w: CW - 9.5, h: 0.35, fontSize: 16, bold: true, color: C.text1, align: "right" });
  });
  text(s, "Seed 42 shown; SFT says “positive” with 2 of 3 seeds, KD is right with all 3. Other large KD gains are only closer wording (“typically” vs. “usually” harvested), which ROUGE-L scores the same way.",
    { x: MX, y: 6.05, w: CW, h: 0.6, fontSize: 13, color: C.accent5 });
}

// 13 · Validation vs. test
{
  const s = content("Meaning", "Analysis · Validation vs. test", "Three validation findings did not replicate");
  s.addTable(tableRows(["Pattern seen on validation", "Validation", "Test"], [
    ["KD gain grows with data", "+0.69 → +1.40", "+1.29 → +1.19, flat"],
    ["Top-1 KD matches full KD", "−0.04", "−0.92"],
    ["Temperature 1 vs. 2 makes no difference", "−0.17", "−1.05 (p = 0.019)"],
  ]), { x: MX, y: 1.95, w: CW, colW: [5.4, 3.0, 3.433], rowH: 0.55, fontSize: 17, color: HEX.dk2, valign: "middle",
    margin: [0.05, 0.12, 0.05, 0.12], objectName: "Validation vs test table" });
  text(s, "With one-point effects, 500 test examples and 3 seeds, single comparisons sit near the detection limit. Fixing choices first, correcting for multiple tests and reporting intervals were necessary, not optional.",
    { x: MX, y: 4.6, w: CW, h: 1.1, fontSize: 20, color: C.text1 });
  text(s, "None of the validation patterns was significant either (the trend test gave p = 0.27), and validation scores are biased upward because they also picked each run’s best epoch.",
    { x: MX, y: 5.9, w: CW, h: 0.6, fontSize: 14, color: C.accent5 });
}

// 14 · Limitations
{
  const s = content("Meaning", "Limitations", "How far these results go");
  const w = (CW - 0.4) / 2, h = 2.1;
  const items = [
    ["Scope", "One model family, one dataset and one 3B teacher, which must share a 32 GB GPU with the student."],
    ["Metric", "ROUGE-L only: it rewards wording and penalises wordy but correct answers. No human or LLM‑judge evaluation."],
    ["Statistical power", "500 test examples and 3 seeds: one-point effects sit near the detection limit."],
    ["Tuning", "The learning rate was tuned for SFT and reused; KD got only a 4-run sweep of α and τ at one budget."],
  ];
  items.forEach(([head, body], i) => {
    const x = MX + (i % 2) * (w + 0.4), y = 1.9 + Math.floor(i / 2) * (h + 0.35);
    card(s, x, y, w, h, { name: head });
    text(s, head, { x: x + 0.4, y: y + 0.35, w: w - 0.8, h: 0.45, fontSize: 22, bold: true, fontFace: HEAD, color: C.text1 });
    text(s, body, { x: x + 0.4, y: y + 0.9, w: w - 0.8, h: 1.05, fontSize: 17 });
  });
}

// 15 · Takeaways
{
  const s = content("Meaning", "Conclusion", "Takeaways");
  const steps = [
    ["A fine-tuned teacher helps at every data budget", "About +1.2 ROUGE-L from 10% to 100% of the data, not more when data is scarce; KD on half the data matches SFT on all of it."],
    ["Sequence-level KD is the cheap option", "It matches word-level KD without running the teacher during training, and its answers loop least."],
    ["Keep the full, softened distribution", "Top-k shortcuts and a sharper teacher (τ = 1) lose most of the gain."],
  ];
  steps.forEach(([head, body], i) => {
    const y = 1.95 + i * 1.5;
    s.addShape(pres.shapes.OVAL, { x: MX, y, w: 0.8, h: 0.8, fill: { color: C.accent6 } });
    text(s, String(i + 1), { x: MX, y, w: 0.8, h: 0.8, fontSize: 30, bold: true, fontFace: HEAD, color: C.accent1, align: "center", valign: "middle" });
    text(s, head, { x: MX + 1.15, y: y - 0.02, w: CW - 1.15, h: 0.45, fontSize: 22, bold: true, fontFace: HEAD, color: C.text1 });
    text(s, body, { x: MX + 1.15, y: y + 0.48, w: CW - 1.15, h: 0.8, fontSize: 18 });
  });
}

// 16 · Thank you
{
  const s = newSlide("TITLE_DARK", "Meaning");
  s.addText(DECK_TITLE, { placeholder: "eyebrow", bullet: false });
  s.addText("Thank you", { placeholder: "title", align: "left" });
  s.addText("Questions?", { placeholder: "subtitle", bullet: false });
  s.addText("[Your name] · [email] · Paper and code: [link]", { placeholder: "byline", bullet: false });
  colourKey(s, 5.45);
}

// ------------------------------------------------------------------------------------------
// Chart series rewrite: markers, dashes, error bars and labels per series, in the schema's order
// ------------------------------------------------------------------------------------------
const emu = (pt) => Math.round(pt * 12700);
const ln = (color, w, dash) =>
  `<a:ln w="${emu(w)}" cap="rnd"><a:solidFill><a:srgbClr val="${color}"/></a:solidFill><a:prstDash val="${dash || "solid"}"/><a:round/></a:ln>`;
const NO_LINE = "<a:ln><a:noFill/></a:ln>";
const EMPTY_PT = /<c:pt idx="\d+"><c:v><\/c:v><\/c:pt>/g;
function numLit(vals) {
  const pts = vals.map((v, i) => (v == null ? "" : `<c:pt idx="${i}"><c:v>${v}</c:v></c:pt>`)).join("");
  return `<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="${vals.length}"/>${pts}</c:numLit>`;
}
function errBars(e) {
  return `<c:errBars><c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/><c:plus>${numLit(e.plus)}</c:plus>` +
    `<c:minus>${numLit(e.minus)}</c:minus><c:spPr>${ln(e.color, e.w)}</c:spPr></c:errBars>`;
}
function dLbls(l) {
  if (!l) return "<c:dLbls><c:delete val=\"1\"/></c:dLbls>";
  return `<c:dLbls><c:numFmt formatCode="${l.format}" sourceLinked="0"/><c:spPr><a:noFill/>${NO_LINE}</c:spPr>` +
    `<c:txPr><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="${l.size * 100}" b="${l.bold ? 1 : 0}"><a:solidFill><a:srgbClr val="${l.color}"/></a:solidFill>` +
    `<a:latin typeface="+mn-lt"/></a:defRPr></a:pPr><a:endParaRPr lang="en-US"/></a:p></c:txPr><c:dLblPos val="${l.pos}"/>` +
    "<c:showLegendKey val=\"0\"/><c:showVal val=\"1\"/><c:showCatName val=\"0\"/><c:showSerName val=\"0\"/><c:showPercent val=\"0\"/><c:showBubbleSize val=\"0\"/></c:dLbls>";
}
function part(ser, tag) {
  const m = ser.match(new RegExp(`<c:${tag}>[\\s\\S]*?</c:${tag}>`));
  if (!m) throw new Error(`chart series has no <c:${tag}>`);
  return m[0];
}
function rebuildSeries(ser, kind, o) {
  const head = ser.match(/<c:idx val="\d+"\/>\s*<c:order val="\d+"\/>/)[0];
  const tx = part(ser, "tx"), cat = part(ser, "cat"), val = part(ser, "val").replace(EMPTY_PT, "");
  const err = o.err ? errBars(o.err) : "";
  if (kind === "bar") {
    const dpt = (o.pointColors || []).map((c, i) => (c ? `<c:dPt><c:idx val="${i}"/><c:invertIfNegative val="0"/><c:bubble3D val="0"/>` +
      `<c:spPr><a:solidFill><a:srgbClr val="${c}"/></a:solidFill></c:spPr></c:dPt>` : "")).join("");
    const sp = `<c:spPr><a:solidFill><a:srgbClr val="${o.color}"/></a:solidFill></c:spPr>`;
    return `<c:ser>${head}${tx}${sp}<c:invertIfNegative val="0"/>${dpt}${dLbls(o.labels)}${err}${cat}${val}</c:ser>`;
  }
  const sp = `<c:spPr>${o.line ? ln(o.color, o.line.w, o.line.dash) : NO_LINE}</c:spPr>`;
  const mk = o.marker
    ? `<c:marker><c:symbol val="${o.marker.symbol}"/><c:size val="${o.marker.size}"/><c:spPr><a:solidFill><a:srgbClr val="${o.marker.fill || o.color}"/></a:solidFill>` +
      `${ln(o.marker.edge || o.color, o.marker.edgeW || 1)}</c:spPr></c:marker>`
    : "<c:marker><c:symbol val=\"none\"/></c:marker>";
  return `<c:ser>${head}${tx}${sp}${mk}${dLbls(o.labels)}${err}${cat}${val}<c:smooth val="0"/></c:ser>`;
}
async function patchCharts(file) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  for (const [i, spec] of CHART_PATCHES.entries()) {
    const name = `ppt/charts/chart${i + 1}.xml`;
    let xml = await zip.file(name).async("string");
    if (!xml.includes(spec.match)) throw new Error(`${name} is not the chart with "${spec.match}"`);
    let n = 0;
    xml = xml.replace(/<c:ser>[\s\S]*?<\/c:ser>/g, (ser) => rebuildSeries(ser, spec.kind, spec.series[n++]));
    if (n !== spec.series.length) throw new Error(`${name}: ${n} series, but ${spec.series.length} patches`);
    zip.file(name, xml);
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await patchCharts(OUT);
  await applyTheme(OUT, THEME);
  console.log(`wrote ${OUT} (${slideNo} slides, notes from script.md)`);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
