"use strict";
// Text from files and from the server only ever goes into the page as text, never as HTML.

const $ = id => document.getElementById(id);
const NAMES = { waiting: "Waiting", reading: "Reading", looking: "Looked up in the ERP", ready: "Ready", entering: "Typing", saving: "Saving", entered: "Entered",
  practised: "Practised, not saved", already: "Already entered", no_order: "Order not found", skipped: "To correct", retake: "New photo needed", unsure: "Look in the ERP" };
const TROUBLE = ["skipped", "retake", "unsure"], OPEN = [...TROUBLE, "no_order"];

let place = { name: "main" };   // the screen that is open
let state = null;               // last answer of /api/state
let drawn = "";                 // what the screen was drawn from, so that nothing is redrawn without a change
let gone = false;

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.flat(Infinity).filter(c => c !== null && c !== undefined && c !== false).map(c => c instanceof Node ? c : String(c)));
  return node;
}
const button = (text, work, kind = "", more = {}) => el("button", { type: "button", class: kind, onclick: work, ...more }, text);
const count = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;

// `answered`: the error says what the program answered, or that it did not. Any other error is a fault of this page.
const byProgram = error => Object.assign(error, { answered: true });
async function api(path, body) {
  const answer = await fetch("/api/" + path, body === undefined ? {} : { method: "POST", body }).catch(error => { throw byProgram(error); });
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw byProgram(new Error(data.error || "The program did not answer. Start it again from its icon."));
  return data;
}

// A fault of this page goes to the maker of the program (reports.py), with the page as it is now. Nobody has to wait for it.
const faults = new Map();
function tell(kind, text, detail = "") {
  const n = (faults.get(kind + text) || 0) + 1, here = place;
  faults.set(kind + text, n);
  if (n > 3) return;
  setTimeout(() => {
    try {
      const page = ["settings", "phones"].includes(here.name) || here !== place ? "" : pageNow();
      fetch("/api/report", { method: "POST", body: JSON.stringify({ kind, text, detail, sheet: here.name === "sheet" ? here.id : null, page }) }).catch(() => {});
    } catch { }
  }, 50);
}
function pageNow() {
  const copy = document.documentElement.cloneNode(true), from = document.querySelectorAll("input"), to = copy.querySelectorAll("input");
  from.forEach((input, i) => {
    if (input.type === "password") to[i].remove();
    else if (["checkbox", "radio"].includes(input.type)) to[i].toggleAttribute("checked", input.checked);
    else if (input.type !== "file") to[i].setAttribute("value", input.value);
  });
  for (const script of copy.querySelectorAll("script")) script.remove();
  return copy.outerHTML;
}
// The Report button: one click, and the maker gets the window as it is now, the log and the last sheets. The person goes on at once.
$("report").addEventListener("click", async () => {
  const b = $("report"), here = place;
  b.disabled = true;
  setTimeout(() => { b.disabled = false; }, 5000);
  let page = "";
  try { page = ["settings", "phones"].includes(here.name) ? "" : pageNow(); } catch { }
  try {
    const { sent } = await api("report", JSON.stringify({ kind: "pressed", text: `Report was pressed on the screen ${here.name}`, sheet: ["sheet", "correct"].includes(here.name) ? here.id : null, page, picture: here.name !== "phones" }));
    say(sent ? "Thank you. The report is sent." : "Reports are off on this PC. Fill in the address for phone photos in Settings, then press Report again.", !sent);
  } catch (error) {
    say(fault(error), true);
  }
});
function fault(error) {
  if (!error.answered) tell("page", `${error.name}: ${error.message}`, error.stack);
  return error.message;
}
addEventListener("error", event => { if (event.message) tell("page", event.message, event.error?.stack || `${event.filename}:${event.lineno}`); });
addEventListener("unhandledrejection", event => tell("page", "Not caught: " + (event.reason?.message || event.reason), event.reason?.stack));

let messageTimer = 0;
function say(text, bad = false) {
  clearTimeout(messageTimer);
  $("message").textContent = text;
  $("message").className = bad ? "bad" : "";
  $("message").hidden = !text;
  if (text && !bad) messageTimer = setTimeout(() => say(""), 8000);
}

// Runs one request of the person; what goes wrong is shown on top of the screen.
async function act(path, body = "", after = null) {
  say("");
  try {
    const answer = await api(path, body);
    if (after) after(answer);
  } catch (error) {
    say(fault(error), true);
  }
  await refresh();
}

// `points`: a list below the question. `promise`: what the person has to tick before "yes" can be clicked. `careful`: Enter alone means no.
let greyed = 0;
function ask(text, yes, no = "Cancel", points = [], promise = "", careful = false) {
  const box = $("ask"), agreed = box.querySelector("button");
  box.querySelector(".more").replaceChildren(...[points.length > 0 && el("ul", { tabIndex: 0 }, points.map(t => el("li", {}, t))),
    promise && el("label", { class: "tick" }, el("input", { type: "checkbox", onchange(e) { agreed.disabled = !e.target.checked; } }), promise)].filter(Boolean));
  // The key press or the double click that opened the question must not answer it too.
  agreed.disabled = true;
  clearTimeout(greyed);
  if (!promise) greyed = setTimeout(() => { agreed.disabled = false; if (!careful && document.activeElement?.value === "no") agreed.focus(); }, 400);
  box.querySelector("[value=no]").textContent = no;
  box.querySelector("p").textContent = text;
  box.querySelector("button").textContent = yes;
  box.returnValue = "no";
  box.showModal();
  return new Promise(done => box.addEventListener("close", () => done(box.returnValue === "yes"), { once: true }));
}
for (const b of $("ask").querySelectorAll("button")) b.addEventListener("click", () => $("ask").close(b.value));
$("ask").addEventListener("keydown", event => { if (event.repeat && ["Enter", " "].includes(event.key)) event.preventDefault(); });       // a key that is held down

// --- moving between screens

function go(name, id = 0, from = null) {
  installing = false;
  place = { name, id, from };
  drawn = "";
  say("");
  $("view").replaceChildren();
  scrollTo(0, 0);
  refresh();
}

const nameOf = node => (node.getAttribute("aria-label") || node.textContent) + node.id;
function draw(...nodes) {
  const old = $("view").contains(document.activeElement) ? nameOf(document.activeElement) : null;
  $("view").replaceChildren(...nodes.filter(Boolean));
  if (old) [...$("view").querySelectorAll("button, a, input, select")].find(n => nameOf(n) === old)?.focus({ preventScroll: true });
}
let pressed = false;            // a redraw between mouse down and mouse up would lose the click
addEventListener("pointerdown", () => { pressed = true; });
for (const end of ["pointerup", "pointercancel", "blur"]) addEventListener(end, () => setTimeout(() => { pressed = false; }));

async function refresh() {
  if (gone) return;
  const here = place;
  try {
    state = await api("state");
    let data = state;
    if (here.name === "history") data = await api("batches");
    if (here.name === "batch") data = await api("batch?id=" + here.id);
    if (here.name === "sheet") data = await api("sheet?id=" + here.id);
    if (here.name === "print") data = await api("print?id=" + here.id);
    if (here.name === "list") data = await api("list?state=" + here.id);
    if (here.name === "phones") data = state.phone;
    if (here.name === "update") data = state.update;
    if (here.name === "settings") data = drawn ? null : await api("settings");
    if (here !== place) return;
    $("practice").hidden = !state.practice;
    $("beta").hidden = !state.version.startsWith("0.");
    $("beta").textContent = "Beta " + state.version;
    updateBar(state.update);
    for (const name of ["main", "history", "phones", "settings", "update"]) $("nav-" + name).classList.toggle("here", name === here.name);
    const text = data && JSON.stringify(["main", "sheet"].includes(here.name) ? data : [data, state.practice, state.mode, state.wanted]);
    if (data === null || text === drawn || pressed) return;
    drawn = text;
    SCREENS[here.name](data);
  } catch (error) {
    if (here !== place) return;
    if (here.name === "sheet" && error.answered && !(error instanceof TypeError)) return go("main");
    say(error.answered && error instanceof TypeError ? "The program is closed. Start it again from its icon." : fault(error), true);
  }
}

// --- main screen

const SCREENS = {
  main(s) {
    draw(...practisedPanel(s), s.mode !== "idle" ? runPanel(s) : s.missing.length ? firstPanel(s) : idlePanel(s), ...phoneNotes(s.phone), ...statusPart(s),
      s.inbox.other.length > 0 && el("p", { class: "notice" }, "Not used, because only JPG and PNG photos can be read: " + s.inbox.other.join(", ")),
      ...queueTable(s), ...attentionTable(s.attention), ...noOrderTable(s.no_order), ...alreadyTable(s), ...(s.batch ? lastBatch(s.batch, s.mode) : []));
  },
  history(data) {
    const rows = data.batches.map(b => el("tr", {}, el("td", { class: "number" }, b.id), el("td", {}, when(b.started)),
      ...["entered", "practised", "already"].map(k => el("td", { class: "number" }, b.counts[k] || 0)),
      el("td", { class: "number" }, OPEN.reduce((n, k) => n + (b.counts[k] || 0), 0)),
      el("td", { class: "number" }, Object.values(b.counts).reduce((a, n) => a + n, 0)),
      el("td", {}, BATCH[b.state]),
      el("td", { class: "act" }, el("span", { class: "buttons" }, button("Open", () => go("batch", b.id), "small"), csvLink(b.id, "small")))));
    draw(el("div", { class: "title" }, el("h2", {}, "History")),
      data.entered.length > 0 && el("h3", {}, "Entered packing lists"),
      data.entered.length > 0 && table(["Entered", "Order", "Style", "#Pieces", "ERP number", ""], data.entered.map(s => el("tr", {}, el("td", {}, when(s.when)), el("td", { class: "order" }, s.order), el("td", {}, s.style),
        el("td", { class: "number" }, s.pieces ?? ""), el("td", {}, inErp(s)), el("td", { class: "act" }, el("span", { class: "buttons" }, printButton(s), button("Open", openSheet(s), "small", { "aria-label": `Open order ${s.order}` })))))),
      data.entered.length > 0 && data.batches.reduce((n, b) => n + (b.counts.entered || 0), 0) > data.entered.length && el("p", { class: "older" }, "For an older one, open its batch below."),
      data.entered.length > 0 && el("h3", {}, "Batches"),
      rows.length ? table(["#Batch", "Arrived", "#Entered", "#Practised", "#Already entered", "#Needs attention", "#All sheets", "State", ""], rows)
        : el("p", {}, "No batches yet."));
  },
  batch(b) {
    draw(el("div", { class: "title" }, el("div", {}, el("h2", {}, `Batch ${b.id}`), el("p", {}, `${BATCH[b.state]}. Arrived ${when(b.started)}${b.source && ", " + b.source}. ${summary(b)}`)),
      el("div", { class: "buttons" }, forReal(b), ...batchButtons(b), csvLink(b.id), button("Back", () => go("history")))), ...sheetTables(b));
  },
  list(data) {
    const name = COUNTED.find(([key]) => key === place.id)[1];
    draw(el("div", { class: "title" }, el("h2", {}, name), el("div", { class: "buttons" }, button("Back", () => go("main")))),
      ...(!data.sheets.length ? [el("p", {}, "No sheets.")] : TROUBLE.includes(place.id) ? attentionTable(data.sheets) : place.id === "no_order" ? noOrderTable(data.sheets) : [doneTable(data.sheets)]));
  },
  sheet: sheetScreen,
  print: printScreen,
  phones: phonesScreen,
  update: updateScreen,
  settings: settingsScreen,
};

const LEFT = ["waiting", "reading", "looking", "ready", "entering", "saving"];
const COUNTED = [["entered", "Entered today"], ["practised", "Practised today"], ["already", "Already entered"], ["no_order", "Order not found"], ["skipped", "To correct"],
  ["retake", "New photo needed"], ["unsure", "Look in the ERP"]];
const BATCH = { arriving: "Arriving", queued: "Waiting", running: "Entering", held: "Paused", cancelled: "Cancelled", finished: "Finished", stopped: "Stopped" };
const leftIn = b => LEFT.reduce((n, k) => n + (b.counts[k] || 0), 0);
const allIn = b => Object.values(b.counts).reduce((a, n) => a + n, 0);
const waitingIn = s => s.queue.filter(b => ["queued", "running"].includes(b.state));

function firstPanel(s) {
  return el("section", { class: "panel" },
    el("div", { class: "grow" }, el("h2", {}, "Fill in the ERP login"),
      el("p", {}, `Missing: ${s.missing.join(", ")}. After this, packing lists can be entered.`),
      s.queue.length > 0 && el("p", {}, `${count(s.queue.length, "batch", "batches")} ${s.queue.length === 1 ? "waits" : "wait"} until then.`)),
    el("div", { class: "buttons" }, button("Open Settings", () => go("settings"), "main big")));
}

function idlePanel(s) {
  const ready = waitingIn(s), sheets = ready.reduce((n, b) => n + leftIn(b), 0), coming = s.inbox.photos > 0 || s.queue.some(b => b.state === "arriving");
  const lines = [];
  if (ready.length) lines.push(ready.length === 1 ? `${count(sheets, "sheet")} to enter.` : `${count(sheets, "sheet")} to enter. The batch that came first is entered first.`);
  if (coming) lines.push("More photos are arriving.");
  if (!ready.length && !coming) lines.push("Drop photos of packing lists here, or put them in the Inbox folder. A photo leaves the Inbox when the program has taken it. Photos added together are one batch.");
  if (s.practice && ready.length) lines.push("Practice mode is on: the sheets are typed into the ERP, but nothing is saved. To save them, turn practice mode off in Settings.");
  const add = button("Add photos", () => $("files").click(), ready.length || practisedPanel(s).length ? "" : "main big");
  const folder = button("Open Inbox folder", () => act("open_inbox"));
  return el("section", { class: "panel" },
    el("div", { class: "grow" }, el("h2", {}, ready.length ? `${count(ready.length, "batch", "batches")} waiting` : "No new photos"), lines.map(l => el("p", {}, l))),
    el("div", { class: "buttons" }, ready.length ? [folder, add, button("Start", () => { act("start", "", () => say("")); say("Starting."); }, "main big")] : [folder, add]));
}

// How much is done, and what waits for a person. Every number opens its list.
function statusPart(s) {
  const n = key => s.tally[key] || 0, left = LEFT.reduce((sum, key) => sum + n(key), 0);
  const done = n("entered") + n("practised") + n("already"), open = OPEN.reduce((sum, key) => sum + n(key), 0);
  if (!done && !open && !left) return [];
  const shown = COUNTED.filter(([key]) => n(key) || !["practised", "unsure"].includes(key) && (key !== "entered" || !s.practice));
  const cell = (number, name, kind, props) => el(props ? "button" : "div", { class: "count " + (number ? kind : "none"), ...props }, el("b", {}, number), el("span", {}, name));
  const clear = button("Clear finished", () => act("clear_done", "", () => say("The finished sheets are cleared from this screen. You find them in History.")), "small");
  return [el("section", { class: "status", "aria-label": "Status" },
    el("div", { class: "head" }, el("h3", {}, "Status"), done > 0 && clear), el("p", {}, (left ? `${done + open} of ${count(done + open + left, "sheet")} processed.` : "All sheets are processed.") + (open ? ` ${count(open, "needs", "need")} a person.` : "")
      + (s.cleared ? ` ${count(s.cleared, "finished sheet")} cleared today, see History.` : "")),
    el("div", { class: "counts" }, shown.map(([key, name]) => cell(n(key), name, OPEN.includes(key) ? "open" : "done", n(key) ? { type: "button", onclick: () => go("list", key) } : null)),
      cell(left, "Still to do", "")))];
}

function queueTable(s) {
  if (!s.queue.length) return [];
  const state = b => b.state === "running" ? `${s.mode === "paused" ? "Paused" : "Entering"}, ${allIn(b) - leftIn(b)} of ${allIn(b)} done`
    : b.state === "queued" && s.mode !== "idle" && s.wanted && !s.wanted.includes(b.id) ? "Not started" : BATCH[b.state];
  return [el("h3", {}, "Queue"), table(["#Batch", "Arrived", "From", "#Photos", "State", ""], s.queue.map(b => el("tr", { class: b.state === "running" ? "now" : "" },
    el("td", { class: "number" }, b.id), el("td", {}, when(b.started)), el("td", {}, b.source), el("td", { class: "number" }, allIn(b)),
    el("td", { class: "state" }, state(b)), el("td", { class: "act" }, el("span", { class: "buttons" }, ...batchButtons(b, "small"))))))];
}

function batchButtons(b, kind = "") {
  const label = text => ({ "aria-label": `${text} batch ${b.id}` });
  const cancel = async () => {
    const left = leftIn(b);
    if (await ask(`${count(left, "sheet")} of batch ${b.id} will not be entered. You can put the batch back from History.`, "Cancel this batch", "Keep it")) act("cancel_batch?id=" + b.id);
  };
  const idle = state.mode === "idle", chosen = !idle && (!state.wanted || state.wanted.includes(b.id)), paused = b.state === "running" && ["paused", "pausing"].includes(state.mode);
  return [
    b.state === "queued" && !chosen && !state.missing.length && button("Start", () => act("start?id=" + b.id), kind, label("Start")),
    paused && button("Resume", () => act("resume"), kind, label("Resume")),
    ["queued", "running"].includes(b.state) && !paused && button("Pause", () => act("pause_batch?id=" + b.id), kind, label("Pause")),
    b.state === "held" && button("Resume", () => act("resume_batch?id=" + b.id), kind, label("Resume")),
    b.state === "cancelled" && leftIn(b) > 0 && button("Put back in the queue", () => act("resume_batch?id=" + b.id, "", () => go("main")), kind, label("Put back")),
    ["arriving", "queued", "running", "held"].includes(b.state) && button("Cancel", cancel, kind, label("Cancel")),
  ].filter(Boolean);
}

function runPanel(s) {
  const sheets = s.batch ? s.batch.sheets : [];
  const left = sheets.filter(x => LEFT.includes(x.state)), more = waitingIn(s).filter(b => b.id !== s.batch?.id);
  const now = left.find(x => ["entering", "saving"].includes(x.state)) || left.find(x => ["looking", "ready"].includes(x.state)) || left.find(x => x.state === "reading");
  const done = sheets.length - left.length;
  const paused = s.mode === "paused";
  let line = left.length ? "Opening the ERP and looking up what is in it." : "Closing the ERP.";
  if (now) line = `Sheet ${now.pos}: ` + { reading: "reading the photo", looking: `looking for order ${now.order} in the ERP`, ready: "opening the ERP", entering: `typing order ${now.order} into the ERP`,
    saving: `saving order ${now.order}` }[now.state];
  if (paused) line = left.length ? `${count(left.length, "sheet")} left in this batch.` : "";
  const title = { paused: s.tries_again ? "Waiting for the ERP" : "Paused", pausing: "Pausing after this sheet", stopping: "Stopping after this sheet" }[s.mode] || "Entering";
  const buttons = [
    now && !paused && button("Skip this sheet", () => act("skip?id=" + now.id), "", { disabled: now.state === "saving" }),
    s.mode !== "stopping" && button("Stop", () => act("stop")),
    ["paused", "pausing"].includes(s.mode) ? button(s.tries_again ? "Try now" : "Resume all", () => act("resume"), "main big") : button("Pause all", () => act("pause"), "", { disabled: s.mode !== "running" }),
  ];
  return el("section", { class: "panel" },
    el("div", { class: "grow" }, el("h2", {}, s.batch ? `${title}: batch ${s.batch.id}, ${done} of ${sheets.length} done` : title),
      s.stopped_by && el("p", { class: "bad" }, s.stopped_by),
      s.tries_again && el("p", {}, "The program tries again by itself every 5 minutes. You do not have to do anything."), line && el("p", {}, line),
      more.length > 0 && el("p", {}, `${count(more.length, "more batch", "more batches")} ${more.length === 1 ? "waits" : "wait"}.`),
      el("progress", { max: sheets.length || 1, value: done, "aria-label": "Sheets done" })),
    el("div", { class: "buttons" }, buttons.filter(Boolean)));
}

// The batch that is being entered, or the last one. Its sheets that need attention are in the table above.
function lastBatch(b, mode) {
  const kept = { ...b, sheets: b.sheets.filter(x => !x.cleared) };
  if (mode === "idle" && kept.sheets.length < b.sheets.length && kept.sheets.every(x => [...OPEN, "already"].includes(x.state))) return [];     // cleared: it is in History
  const text = b.ended ? `${BATCH[b.state]} ${when(b.ended)}. ${summary(b)}` : summary(b);
  return [el("div", { class: "title", style: "margin-top: 22px" }, el("div", {}, el("h2", {}, `Batch ${b.id}`), el("p", {}, text)),
    el("div", { class: "buttons" }, !practisedPanel(state).length && forReal(b), mode === "idle" && csvLink(b.id))), restTable(kept, [...OPEN, "already"])].filter(Boolean);
}

// What was only practised is not in the ERP. Said in large type, because everything else looked as if it had been entered.
function practisedPanel(s) {
  const n = s.mode === "idle" && s.batch ? s.batch.sheets.filter(x => x.state === "practised" && !x.cleared).length : 0;
  return !n ? [] : [el("section", { class: "panel" },
    el("div", { class: "grow" }, el("h2", {}, "Nothing was saved in the ERP"),
      el("p", {}, `${n === 1 ? "1 sheet was" : `${n} sheets were`} only practised in batch ${s.batch.id}: typed into the ERP and closed without saving.`)),
    el("div", { class: "buttons" }, forReal(s.batch, "main big")))];
}

function forReal(b, kind = "") {
  const off = state.practice;                                            // practice mode is turned off only while nothing runs, and only after a yes to exactly that
  const left = ["held", "cancelled", "arriving"].includes(b.state) ? 0 : leftIn(b);        // they go on together with the practised ones
  return b.counts.practised && !(off && state.mode !== "idle") ? button("Enter these for real", async () => {
    const text = `${count(b.counts.practised, "practised sheet")} will be typed again and saved in the ERP.${left ? ` ${count(left, "sheet")} of this batch that ${left === 1 ? "is" : "are"} still waiting will be saved too.` : ""}`
      + (off ? " Practice mode is turned off: from now on every sheet is saved." : "");
    if (await ask(text, "Enter for real", "Cancel", [], "", true)) act(`for_real?id=${b.id}${off ? "&practice_off=1" : ""}`, "", () => go("main"));
  }, kind) : null;
}

function summary(b) {
  const c = b.counts, parts = [];
  if (c.entered) parts.push(`${c.entered} entered`);
  if (c.practised) parts.push(`${c.practised} practised, not saved`);
  if (c.already) parts.push(`${c.already} already entered before`);
  if (c.no_order) parts.push(`${c.no_order} with an order that was not found`);
  if (c.skipped) parts.push(`${c.skipped} to correct`);
  if (c.retake) parts.push(count(c.retake, "needs a new photo", "need a new photo"));
  if (c.unsure) parts.push(`${c.unsure} to look up in the ERP`);
  const left = leftIn(b);
  if (left) parts.push(`${left} left`);
  return parts.length ? parts.join(", ") + "." : "";
}

function sheetTables(b) {
  return [...attentionTable(b.sheets.filter(s => TROUBLE.includes(s.state)), false), ...noOrderTable(b.sheets.filter(s => s.state === "no_order"), false), restTable(b)].filter(Boolean);
}

// Only Sea or Air was missing: one press answers it, and the sheet is entered. Every other rule is checked again.
async function shipBy(s, ship) {
  let answer = null;
  const { form } = await api("sheet?id=" + s.id).catch(() => ({}));
  if (form) await act("correct?id=" + s.id, JSON.stringify({ ...form, ship }), got => { answer = got; });
  if (answer?.ok) say(`Sheet ${s.pos} of batch ${s.batch} goes by ${ship === "SEA" ? "sea" : "air"}. It is typed into the ERP next.`);
  else if (answer) openSheet(s)();
}

const openSheet = s => () => go("sheet", s.id, place);
function attentionTable(sheets, all = true) {
  if (!sheets.length) return [];
  return [el("h3", {}, "To correct"), table([...(all ? ["#Batch"] : []), "#Sheet", "State", "Order", "Reason", ""], sheets.map(s => el("tr", {},
    all && el("td", { class: "number" }, s.batch), el("td", { class: "number" }, s.pos), el("td", { class: "state is-" + s.state }, NAMES[s.state]),
    el("td", { class: "order" }, s.order || s.name), el("td", {}, s.reason + (s.more ? ` (and ${s.more} more)` : "")),
    el("td", { class: "act" }, asNew(s), " ", s.only_ship && ["Sea", "Air"].map(name => button(name, () => shipBy(s, name.toUpperCase()), "small", { "aria-label": `${name}, sheet ${s.pos} of batch ${s.batch}` })),
      button(s.state === "unsure" ? "Open" : "Correct", openSheet(s), "small", { "aria-label": `Open sheet ${s.pos} of batch ${s.batch}` })))))];
}

function noOrderTable(sheets, all = true) {
  if (!sheets.length) return [];
  return [el("div", { class: "title", style: "margin: 24px 0 8px" }, el("h3", { style: "margin: 0" }, "Order not found in the ERP"),
    all && sheets.length > 1 && button("Look again for all", () => act("look_again"), "small")), table([...(all ? ["#Batch"] : []), "#Sheet", "Order", "Style", "What to do", ""], sheets.map(s => el("tr", {},
    all && el("td", { class: "number" }, s.batch), el("td", { class: "number" }, s.pos), el("td", { class: "state is-no_order" }, s.order), el("td", {}, s.style), el("td", {}, s.reason),
    el("td", { class: "act" }, button("Look again", () => act("retry?id=" + s.id), "small", { "aria-label": `Look again, sheet ${s.pos} of batch ${s.batch}` }),
      button("Correct", openSheet(s), "small", { "aria-label": `Open sheet ${s.pos} of batch ${s.batch}` })))))];
}

function alreadyTable(s) {
  if (!s.already.length) return [];
  const more = (s.tally.already || 0) - s.already.length;
  return [el("h3", {}, "Already in the ERP"), doneTable(s.already), more > 0 && el("p", { class: "quiet" }, button(`Show ${more} more`, () => go("list", "already"), "small"))].filter(Boolean);
}

// The ERP number, and whose list it is: signed in as another supplier nobody finds it.
// --- the page that the ERP prints

const printButton = s => s.state === "entered" && s.erp_no && button("Print", () => go("print", s.id, place), "small", { "aria-label": `Print packing list ${s.erp_no} of order ${s.order}` });

function printScreen(p) {
  const back = place.from || { name: "history" }, get = () => act("print_get?id=" + p.id);
  if (!p.got && !p.asked && !p.said && !place.asked) { place.asked = true; get(); }          // nobody has to ask twice
  const waits = p.asked || !p.got && !p.said;
  const frame = p.stamp > 0 && el("iframe", { class: "print", title: `Packing list ${p.erp_no}`, src: `/api/print_page?id=${p.id}&at=${p.stamp}` });
  if (frame) frame.setAttribute("sandbox", "allow-same-origin allow-modals");
  const lines = [waits ? "It is fetched from the ERP. This takes up to a minute." + (state.mode === "running" || state.mode === "finishing" ? " A batch is open, so it can take longer." : "") : p.said && el("strong", { class: "bad" }, p.said + "."),
    p.got && `As it was in the ERP ${when(p.got)}. If it was changed in the ERP after that, press Get it again.`];
  draw(el("div", { class: "title" }, el("div", {}, el("h2", {}, `Packing list ${p.erp_no}`), el("p", {}, `Order ${p.order}`), lines.filter(Boolean).map(t => el("p", { role: "status" }, t))),
    el("div", { class: "buttons" }, frame && button("Print", () => { frame.contentWindow.focus(); frame.contentWindow.print(); }, "main big"),
      button(p.got ? "Get it again" : "Try again", get, "", { disabled: waits }), button("Back", () => go(back.name, back.id, back.from)))), frame);
}

const inErp = s => s.erp_no + (s.erp_no && s.supplier ? `, under ${s.supplier}` : "");

// The order has a packing list already, and this sheet is another one of it. The old one stays as it is.
const asNew = (s, after = null) => s.is_there && button("Enter as new packing list", async () => {
  if (await ask(`${s.reason}. Is this sheet another delivery? Then a new packing list${s.pieces ? ` with ${s.pieces} pieces` : ""} is added in the ERP. The old one stays as it is.`,
    "Add a new packing list", "Cancel", [], "", true)) act("as_new?id=" + s.id, "", () => { if (after) after(); say(`Order ${s.order} is entered as a new packing list next.`); });
}, "small", { "aria-label": `Enter as new packing list, sheet ${s.pos} of batch ${s.batch}` });

function doneTable(sheets) {
  const why = sheets.some(s => s.reason);
  return table(["#Batch", "#Sheet", "Order", "Style", "#Pieces", why ? "Why" : "ERP number", ""], sheets.map(s => el("tr", {}, el("td", { class: "number" }, s.batch), el("td", { class: "number" }, s.pos),
    el("td", { class: "order" }, s.order || s.name), el("td", {}, s.style), el("td", { class: "number" }, s.pieces ?? ""), el("td", {}, why ? s.reason : inErp(s)),
    el("td", { class: "act" }, el("span", { class: "buttons" }, asNew(s), printButton(s), button("Open", openSheet(s), "small", { "aria-label": `Open sheet ${s.pos} of batch ${s.batch}` }))))));
}

function restTable(b, shown = OPEN) {
  const rest = b.sheets.filter(s => !shown.includes(s.state));
  return rest.length > 0 && el("div", { style: "margin-top: 14px" }, table(["#Sheet", "State", "Order", "Style", "#Pieces", "ERP number", ""], rest.map(s =>
    el("tr", { class: ["reading", "entering", "saving"].includes(s.state) ? "now" : "" },
      el("td", { class: "number" }, s.pos), el("td", { class: "state is-" + s.state }, NAMES[s.state]), el("td", { class: "order" }, s.order || s.name), el("td", {}, s.style),
      el("td", { class: "number" }, s.pieces ?? ""), el("td", {}, inErp(s)),
      el("td", { class: "act" }, ["waiting", "looking", "ready"].includes(s.state)
        ? button("Skip", () => act("skip?id=" + s.id), "small", { "aria-label": `Skip sheet ${s.pos}` })
        : el("span", { class: "buttons" }, printButton(s), button("Open", openSheet(s), "small", { "aria-label": `Open sheet ${s.pos} of batch ${s.batch}` })))))));
}

function table(heads, rows, kind = "") {
  return el("table", { class: kind }, el("thead", {}, el("tr", {}, heads.map(h => el("th", { class: h.startsWith("#") ? "number" : "", scope: "col" }, h.replace("#", ""))))),
    el("tbody", {}, rows));
}
const csvLink = (id, kind = "") => el("a", { class: "button " + kind, href: "/api/csv?id=" + id, download: "" }, "Save as CSV");

function when(text) {
  const day = new Date(text.replace(" ", "T")), time = day.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  return day.toDateString() === new Date().toDateString() ? `today ${time}` : `${day.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })} ${time}`;
}

// --- one sheet

function sheetScreen(s) {
  const back = place.from || { name: "main" };
  const leave = () => go(back.name, back.id, back.from);
  const actions = [];
  if (s.state === "unsure") actions.push(
    button("It is in the ERP", () => act("in_erp?id=" + s.id, "", leave)),
    button("It is not in the ERP", async () => {
      if (await ask(`The sheet will be entered again at the next start. Is order ${s.order} really not in the ERP list?`, "It is not in the ERP")) act("not_in_erp?id=" + s.id, "", leave);
    }));
  const before = s.state === "already" && !place.correct;        // nothing to do; the table opens only when the person says that this is wrong
  if (s.is_there) actions.push(asNew(s, () => go("main")));
  if (before) actions.push(button("This is wrong", () => { place.correct = true; drawn = ""; refresh(); }), button("Look again", () => act("retry?id=" + s.id, "", () => go("main"))));
  else if (s.form) actions.push(
    button("Remove from list", () => act("remove?id=" + s.id, "", leave)),
    button("Try again", () => act("retry?id=" + s.id, "", () => go("main"))),
    button("Choose a new photo", () => pickNewPhoto(s.id)));
  if (s.state === "entered" && s.erp_no) actions.push(button("Print", () => go("print", s.id, place), "main"));
  const next = s.form && !before && nextSheet(s, back);
  if (next) actions.push(button("Next sheet", () => go("sheet", next.id, back)));
  actions.push(button("Back", leave));

  const title = el("div", { class: "title" }, el("div", {}, el("h2", {}, `Sheet ${s.pos}: ${NAMES[s.state].toLowerCase().replace("erp", "ERP")}`),
    el("p", {}, `Batch ${s.batch}, ${s.name}` + (s.erp_no ? `, ERP number ${inErp(s)}` : "") + (s.by_hand ? ", corrected by hand" : ""))), el("div", { class: "buttons" }, actions));
  if (s.form && !before) return correctScreen(s, title, back);
  const wrong = new Set(s.problems.map(p => p.row).filter(r => r !== null));
  const photo = photoOf(s);
  photo.mark(wrong);

  const v = s.values, facts = v && [["Order", v.order], ["Style", v.style], ["Article", v.article], ["Colour", v.colour], ["Ship", v.ship], ["Box size", v.box], ["Page total", v.total ?? ""]];
  draw(title, el("div", { class: "sheet" }, photo.node,
      el("div", {},
        s.problems.length > 0 && el("ul", { class: "reasons" }, s.problems.map(p => el("li", {}, p.text))),
        s.anyway.length > 0 && el("ul", { class: "reasons calm" }, el("li", {}, "A person entered this sheet anyway:"), s.anyway.map(t => el("li", { class: "told" }, t))),
        v ? el("dl", { class: "facts" }, facts.map(([name, value]) => [el("dt", {}, name), el("dd", {}, value === "" ? "-" : value)]))
          : el("p", {}, "No values were read from this photo."),
        v && table(["Cartons", "Size", "Cartons x pieces", "#Total", "#Gross kg", "#Net kg", ""], v.rows.map((r, i) =>
          el("tr", { class: wrong.has(i) ? "wrong" : "" }, el("td", {}, r.cartons), el("td", {}, r.size), el("td", {}, r.count),
            ...[r.total, r.gross, r.net].map(n => el("td", { class: "number" }, n)), el("td", {}, wrong.has(i) ? el("strong", {}, "Wrong") : ""))), "values"))));
}

// The photo with the lines marked: red where something is not clear, calm where a line only has to be compared.
function photoOf(s) {
  const paper = el("div", { class: "paper" }), photo = el("div", { class: "photo", tabIndex: 0 }, paper), note = el("span", {});
  let lines = new Map(), loaded = false, moved = false, here;
  const show = () => {
    if (!loaded) return;
    for (const old of paper.querySelectorAll(".mark")) old.remove();
    for (const line of here === undefined ? lines.keys() : new Set([...lines.keys(), here])) if (s.boxes[line]) {
      const [x, y, w, h] = s.boxes[line], mark = el("div", { class: line === here ? "mark here" : "mark " + lines.get(line) });
      mark.style.left = 100 * x / image.naturalWidth + "%";
      mark.style.top = 100 * y / image.naturalHeight + "%";
      mark.style.width = 100 * w / image.naturalWidth + "%";
      mark.style.height = 100 * h / image.naturalHeight + "%";
      paper.append(mark);
      if (here === undefined ? !moved : line === here) photo.scrollTop = Math.max(0, mark.offsetTop - photo.clientHeight / 2);
      moved = true;
    }
    const kinds = new Set(lines.values());
    note.textContent = kinds.has("calm") ? "The lines to compare are marked." + (kinds.has("") ? " Red: not clear." : "") : kinds.has("") ? "The lines to look at are marked in red." : "";
  };
  const image = el("img", { alt: `Photo of sheet ${s.pos}`, src: `/api/page?id=${s.id}&v=${encodeURIComponent(s.name + s.straight)}`, onload() { loaded = true; show(); } });
  paper.append(image);
  const larger = button("Larger photo", () => { larger.textContent = photo.classList.toggle("large") ? "Smaller photo" : "Larger photo"; }, "small");
  return { node: el("div", {}, photo, el("div", { class: "under" }, note, larger)),
    mark(red, calm = []) { lines = new Map([...[...calm].map(n => [n, "calm"]), ...[...red].map(n => [n, ""])].sort((a, b) => a[0] - b[0])); show(); },
    follow(line) { if (line !== here) { here = line; show(); } } };       // the line that is typed now
}

// --- correcting a sheet by hand

const drafts = new Map();       // what the person has typed, kept while the program is open
const UNCLEAR = { "carton numbers": ["first", "last"], "number of cartons": ["first", "last", "pieces"], pieces: ["pieces"], "line total": ["pieces"], size: ["size"],
  "gross weight": ["gross"], "net weight": ["net"], line: ["first", "last", "size", "pieces", "net", "gross"] };
const TOP = [["order", "Order"], ["style", "Style"], ["article", "Article"], ["colour", "Colour"], ["box", "Box size"]];

// The one to correct after this one: from the same batch when the person came from there, else from the whole list. After the last comes the first.
function nextSheet(s, from) {
  const all = state.attention.filter(x => x.state === "skipped" && x.id !== s.id && (from.name !== "batch" || x.batch === s.batch));
  return all.find(x => x.batch < s.batch || x.batch === s.batch && x.pos > s.pos) || all[0];
}

// Why every line has to be compared, also those that were read clearly.
const EVERY = { blank: "This paper has no ruled lines", unsure: "Something on this page was not clear" };
const YES = { colour: "Yes. I looked in the ERP.", same_colour: "Yes. It is the same colour.", order_twin: "Yes. This is on the paper.", new_box: "Yes. This is the size of the box." };
const yesTo = p => p.text.includes(" is already in the ERP: ") ? "Yes. That list is another colour." : YES[p.code] || "This is right. We counted again.";
// The corrected sheet goes to the ERP, and the next one to correct is opened. `refused`: what to do when something still does not fit.
const enterSheet = (s, form, key, from, refused) => act("correct?id=" + s.id, JSON.stringify(form), answer => {
  if (!answer.ok) return refused(answer);
  drafts.delete(key);
  tables.delete(key);
  for (const part of ["top", "end"]) answered.delete(key + part);
  const mode = state.mode, next = nextSheet(s, from);
  next ? go("sheet", next.id, from) : go("main");
  say((mode === "paused" || mode === "pausing" ? `Sheet ${s.pos} is in the queue. It is typed into the ERP when you press Resume all.` : `Sheet ${s.pos} is in the queue and is typed into the ERP next.`)
    + (next ? ` This is the next one to correct: sheet ${next.pos} of batch ${next.batch}.` : ""));
});
// What the ERP refused has no rule of its own in the table. The entry that it is about is marked until somebody changes it.
const REFUSED = [[/^The style on the sheet|but with the style/, ["order", "style"]], [/the style of the sheet/, ["style"]], [/ is not in the ERP/, ["order"]], [/^This order has the colours|colour on the sheet/, ["colour"]]];
const NO_SIZE = /Size (\S+) is not in this order/g;
const refusedOf = s => [...new Set(s.problems.filter(p => !p.code).flatMap(p => REFUSED.filter(([text]) => text.test(p.text)).flatMap(([, fields]) => fields)))];
const SHOWN = 3;                // messages above the table, so that the table itself stays in view
function correctScreen(s, title, from) {
  const key = s.id + " " + s.changed;
  if (!drafts.has(key)) drafts.set(key, structuredClone(s.form));
  if (asks(s) && !tables.has(key)) return askScreen(s, title, from, key);
  const form = drafts.get(key), photo = photoOf(s), refused = refusedOf(s), same = name => form[name] === s.form[name];
  const sizes = new Set(s.problems.filter(p => !p.code).flatMap(p => [...p.text.matchAll(NO_SIZE)].map(m => m[1])));
  const list = el("ul", { class: "reasons" }), body = el("tbody", {}), sums = el("p", { class: "sums" });
  const send = button("Check and enter", async () => {
    clearTimeout(timer);
    await enterSheet(s, form, key, from, answer => {
      judge(answer);
      const first = answer.problems.find(p => !p.confirmed);
      body.rows[first.row]?.scrollIntoView({ block: "center" });
      if (first.row === null) scrollTo(0, 0);
      say(`Not entered yet. ${first.text}. ${answer.anyway.first.length ? "" : "If the table is right, click Enter anyway."}`.replace("..", ".").trim(), true);
    });
  }, "main big");
  // One click, no question: what is in the table goes into the ERP. Only what the ERP cannot do without is missed.
  const anyway = button("Enter anyway", async () => {
    clearTimeout(timer);
    await enterSheet(s, { ...form, anyway: true }, key, from, answer => {
      judge(answer);
      const first = answer.problems.find(p => !p.confirmed && p.text === answer.anyway.first[0]) || answer.problems.find(p => !p.confirmed);
      if (first.row === null) scrollTo(0, 0); else body.rows[first.row]?.scrollIntoView({ block: "center" });
      say(`The ERP needs this first. ${first.text}.`.replace("..", "."), true);
      tell("question", `Enter anyway was not possible: ${first.text}`, answer.problems.map(p => p.text).join("\n"));
    });
  });

  let timer = 0, asked = 0, all = false;
  const changed = () => { asked++; clearTimeout(timer); timer = setTimeout(look, 250); };       // an answer that is still on its way is about the old values
  async function look(ticked = false) {
    const mine = ++asked;
    try {
      const answer = await api("check?id=" + s.id, JSON.stringify(form));
      if (mine === asked && list.isConnected) judge(answer, ticked);
    } catch (error) { say(fault(error), true); }
  }

  function judge(answer, ticked = false) {
    if (!list.isConnected) return;                      // the person went to another screen meanwhile
    list.style.minHeight = ticked ? list.getBoundingClientRect().height + "px" : "";     // a shorter text must not move the next line under the mouse
    form.confirmed = answer.confirmed;
    if (answer.colour) form.colour = document.querySelector('.facts [aria-label="Colour"]').value = answer.colour;       // the ERP's spelling, after the person's yes
    const open = answer.problems.filter(p => !p.confirmed), rowsOf = found => new Set(found.map(p => p.row).filter(r => r !== null));
    const wrong = rowsOf(open.filter(p => p.code !== "compare")), calm = [...rowsOf(open.filter(p => p.code === "compare"))].filter(i => !wrong.has(i));
    const told = s.problems.filter(p => !p.code && p.text);      // what the ERP said, or what was wrong with the photo
    const dim = open.filter(p => p.code === "compare" || p.code === "look" && p.row !== null), top = answer.problems.length > 1 && open.find(p => p.code === "look" && p.row === null);
    const rest = answer.problems.filter(p => !dim.includes(p) && p !== top), short = rest.length > SHOWN + 1 && !all;
    const unread = rowsOf(open.filter(p => p.code === "look")).size, misfit = rowsOf(open.filter(p => p.code !== "look" && p.code !== "compare")).size;
    const red = wrong.size > 0 && `${count(wrong.size, "line is", "lines are")} red: something there ${[unread && "is not clear", misfit && "does not fit"].filter(Boolean).join(" or ")}.`;
    list.replaceChildren(...told.map(p => el("li", { class: "told" }, p.text)), ...(dim.length === 1 ? [dim[0].text] : !dim.length ? []
      : EVERY[form.every] ? [`${EVERY[form.every]}, so compare every line with the photo and tick it. Enter ticks a line and goes to the next.`, red] : [`${dim.length} lines are not clear. Compare each red line with the paper and tick it.`])
      .filter(Boolean).map(t => el("li", {}, t)), ...(short ? rest.slice(0, SHOWN) : rest).map(p => el("li", { class: p.confirmed ? "done" : "" }, p.text,
      p.confirm && el("label", { class: "tick" }, el("input", { type: "checkbox", checked: p.confirmed, onchange(e) {
        form.confirmed = e.target.checked ? [...form.confirmed, p.text] : form.confirmed.filter(t => t !== p.text);
        look();
      } }), yesTo(p)),
      !p.confirm && p.confirmed && el("label", { class: "tick" }, el("input", { type: "checkbox", checked: true, onchange() {
        form.confirmed = form.confirmed.filter(t => t !== p.answer);
        look();
      } }), "Entered anyway"))));
    if (short) list.append(el("li", {}, button(`Show ${rest.length - SHOWN} more`, () => { all = true; judge(answer); }, "small")));
    const wrongSize = r => sizes.has(r.size.trim()), stays = !open.length && (refused.length > 0 && refused.every(same) || form.rows.some(wrongSize));         // nothing was changed since the ERP refused it
    if (!open.length && !stays) list.append(el("li", { class: "good" }, tables.get(key) ? "Everything fits. Compare the whole sheet with the photo once: is every line there, also the last one? Then send it." : "Everything fits."));
    list.classList.toggle("fits", !open.length && !stays);
    for (const name of refused) document.querySelector(`.facts .${name} input`)?.classList.toggle("unclear", same(name));
    if (sizes.size) [...body.rows].forEach((row, i) => row.querySelector(".size").classList.toggle("unclear", wrongSize(form.rows[i])));
    list.classList.toggle("calm", open.length > 0 && open.every(p => p.code === "compare") && !told.length);
    topNote?.classList.toggle("done", form.seen);
    [...body.rows].forEach((row, i) => {
      row.className = wrong.has(i) ? "wrong" : calm.includes(i) ? "compare" : form.rows[i]?.unclear && form.rows[i].seen ? "compared" : "";
      row.querySelector(".product").textContent = answer.lines[i] || "";
    });
    sums.textContent = `${count(answer.sums.cartons, "carton")}, ${count(answer.sums.pieces, "piece")}, net ${answer.sums.net} kg, gross ${answer.sums.gross} kg`;
    const places = rows => rows.map(i => form.rows[i]?.line).filter(line => line !== undefined);
    photo.mark(places([...wrong]), places(calm));
  }

  const field = (from, name, label, more = {}) => el("input", { type: "text", value: from[name] ?? "", "aria-label": label, autocomplete: "off", spellcheck: false,
    oninput(e) { from[name] = e.target.value; changed(); }, ...more });
  const tick = (from, label, text) => el("label", { class: "tick" }, el("input", { type: "checkbox", checked: from.seen, "aria-label": label,
    onchange(e) { from.seen = e.target.checked; look(true); } }), text);

  const ticks = form.rows.some(r => r.unclear);
  // Enter ticks the line and goes to the next one to compare; the blue frame in the photo goes with it. A key that is held down or hit twice ticks nothing.
  let entered = 0;
  function enter(event, r) {
    if (event.key !== "Enter" || event.target.type === "button" || !ticks) return;
    event.preventDefault();
    if (event.repeat || Date.now() - entered < 400) return;
    entered = Date.now();
    const at = form.rows.indexOf(r), waits = (x, i) => x.unclear && !x.seen && i !== at;
    if (r.unclear) body.rows[at].querySelector(".tick input").checked = r.seen = true;
    look(true);
    const later = form.rows.findIndex((x, i) => i > at && waits(x, i)), next = later < 0 ? form.rows.findIndex(waits) : later;
    if (next < 0) return;
    body.rows[next].querySelector(".tick input").focus({ preventScroll: true });
    body.rows[next].scrollIntoView({ block: "center" });
  }
  function lines() {
    body.replaceChildren(...form.rows.map((r, i) => {
      const doubt = new Set((r.doubts || []).flatMap(d => UNCLEAR[d] || []));
      const cell = (name, label, more = {}) => el("td", {}, field(r, name, `Line ${i + 1} ${label}`, { class: name + (doubt.has(name) ? " unclear" : ""), inputMode: "decimal", ...more }));
      return el("tr", { onfocusin() { photo.follow(r.line ?? undefined); }, onkeydown(e) { enter(e, r); } }, cell("first", "first carton", { onchange: sort }), cell("last", "last carton"), cell("size", "size", { inputMode: "text" }), cell("pieces", "pieces"),
        el("td", { class: "number product" }), cell("net", "net"), cell("gross", "gross"),
        ticks && el("td", { class: "ticked" }, r.unclear && tick(r, `Line ${i + 1} compared`)),
        el("td", { class: "act" }, button("Delete", () => { form.rows.splice(i, 1); lines(); look(); }, "small", { "aria-label": `Delete line ${i + 1}` })));
    }));
  }
  function sort(event) {        // a line that was added at the end goes to its place
    const moved = form.rows[event.target.closest("tr").rowIndex - 1];
    const number = r => Number(r.first) || Infinity, before = form.rows.map(number).join();
    form.rows.sort((a, b) => number(a) - number(b) || 0);
    if (form.rows.map(number).join() === before) return;
    lines();
    look();
    setTimeout(() => body.rows[form.rows.indexOf(moved)].querySelector(".last").focus());
  }
  const more = button("Add a line", () => {
    addLine(form);
    lines();
    look();
    body.rows[body.rows.length - 1].querySelector(".size").focus();
  });

  const ship = el("div", { role: "radiogroup", "aria-label": "Ship" }, [["SEA", "Sea"], ["AIR", "Air"]].map(([value, text]) => el("label", { class: "choice" },
    el("input", { type: "radio", name: "by", checked: form.ship === value, onchange() { form.ship = value; look(); } }), text)));
  const topNote = form.unclear.length > 0 && el("p", { class: "top" }, `Not clear in the photo: ${form.unclear.map(d => d.replace(LOST, "maybe another line below $1")).join(", ")}.`, tick(form, "Top of the page compared", "Compared")) || null;
  const fact = (name, label, input) => el("div", { class: name }, el("dt", {}, label), el("dd", {}, input));
  const facts = TOP.map(([name, label]) => fact(name, label, field(form, name, label)));
  lines();
  title.classList.add("tight");
  draw(title, el("div", { class: "sheet correct" }, photo.node, el("div", {}, list,
    el("dl", { class: "facts edit" }, facts.slice(0, 3), fact("ship", "Ship", ship), facts.slice(3),
      fact("total", "Page total", field(form, "total", "Page total", { inputMode: "numeric" }))),
    topNote,
    el("table", { class: "values edit" }, el("thead", {}, el("tr", {}, ["Carton", "to", "Size", "Pieces", "#Cartons x pieces", "Net kg", "Gross kg", ...(ticks ? ["Compared"] : []), ""].map(h =>
      el("th", { class: h.startsWith("#") ? "number" : h === "Compared" ? "ticked" : "", scope: "col" }, h.replace("#", ""))))), body),
    el("div", { class: "finish" }, sums, el("div", { class: "buttons" }, more, anyway, send)))));
  look();
}

// --- one question after the other: only what is not clear or does not fit, each with its piece of the photo. Then the whole sheet is shown once as a table.

function addLine(form) {
  const last = form.rows.at(-1), next = last ? Number(last.last || last.first) + 1 : 1;
  form.rows.push({ first: next ? String(next) : "", last: "", size: "", pieces: "", net: "", gross: "" });
}
const tables = new Map();       // sheets shown as a table: true after the last question, false when the person wanted the table
const answered = new Set();     // the part of the heading that was compared, while the page total is still open
const open_ = (s, i) => s.form.rows[i].unclear || s.problems.some(p => p.row === i);
const asks = s => s.form.rows.length > 0 && !s.form.every && !(s.form.rows.length > 2 && s.form.rows.every((r, i) => open_(s, i)))     // else the table is quicker
  && (s.form.unclear.length > 0 || s.form.rows.some(r => r.unclear) || s.problems.some(p => p.code));
const ENTRY = { "order number": "order", style: "style", "article number": "article", colour: "colour", "ship mode": "ship", "box size": "box", "page total": "total", "number of cartons": "total" };
const TOP_NAMES = { ...Object.fromEntries(TOP), ship: "Ship", total: "Page total" };
const LINE = [["first", "Carton"], ["last", "to"], ["size", "Size"], ["pieces", "Pieces"], ["net", "Net kg"], ["gross", "Gross kg"]];
const LOST = /^lines below (carton \d+)$/;                         // sheet.py, MISSED: writing below the table that may be a line
const BELOW = { includes: d => ["page total", "number of cartons"].includes(d) || LOST.test(d) };

// What to ask now, from the top of the page to its end, and how many questions are left.
function questions(form, open, key) {
  const unclear = form.seen ? [] : form.unclear, above = unclear.filter(d => !BELOW.includes(d)), below = unclear.filter(d => BELOW.includes(d)), out = [];
  const seen = part => { answered.add(key + part); form.seen = [above, below].every((some, i) => !some.length || answered.has(key + ["top", "end"][i])); };
  const names = list => list.join(" and the "), entries = list => [...new Set(list.flatMap(d => ENTRY[d] || ["order", "style", "colour", "ship", "box"]))];
  if (above.length && !answered.has(key + "top")) out.push({ at: "top", text: `Top of the page. Not clear: the ${names(above)}`, fields: entries(above), red: entries(above), problems: [], yes: () => seen("top") });
  const single = open.filter(p => p.row === null && p.code !== "look");
  const about = p => p.text.includes(" has several styles in the ERP: ") ? "style" : ["order", "order_twin"].includes(p.code) ? "order" : p.code === "ship" ? "ship" : ["colour", "same_colour"].includes(p.code) ? "colour" : ["box", "new_box"].includes(p.code) || p.text.startsWith("Box size") ? "box" : "";
  const one = (p, at, name) => out.push({ at, text: p.text, fields: name ? [name] : [], red: name ? [name] : [], problems: [p] });
  for (const p of single) if (about(p) && !out[0]?.fields.includes(about(p))) one(p, "top", about(p));
  for (const i of [...new Set(open.map(p => p.row).filter(r => r !== null))].sort((a, b) => a - b)) {
    const row = form.rows[i], found = open.filter(p => p.row === i), look = found.find(p => p.code === "look"), name = found[0].text.split(":")[0];
    out.push({ at: i, row, text: look ? `${name}. Not clear: the ${names(row.doubts || ["line"])}` : `${name}. Something does not fit`, problems: found.filter(p => p !== look),
      red: look ? (row.doubts || []).flatMap(d => UNCLEAR[d] || []) : [], yes: look && (() => { row.seen = true; }) });
  }
  if (below.length && !answered.has(key + "end")) {
    const lost = below.find(d => LOST.test(d)), rest = below.filter(d => !LOST.test(d));
    out.push({ at: "end", text: "End of the page" + (rest.length ? `. Not clear: the ${names(rest)}` : ""), fields: ["total"], red: ["total"], problems: [], yes: () => seen("end"),
      lost: lost && `There may be another line below ${lost.match(LOST)[1]}. Is there one in the photo?` });
  }
  for (const p of single) if (!about(p)) one(p, "end", ["total", "typed"].includes(p.code) ? "total" : "");
  return out;
}

// A piece of the photo, as wide as the screen allows: one line, what stands above the lines, or what stands below them.
function cutOf(s, at) {
  const boxes = s.boxes.filter(Boolean), line = typeof at === "number" ? s.boxes[at] : null;
  if (typeof at === "number" ? !line : !boxes.length) return null;
  const cut = el("div", { class: "cut" });
  cut.append(el("img", { alt: "This part of the photo", src: `/api/page?id=${s.id}&v=${encodeURIComponent(s.name + s.straight)}`, onload(e) {
    const { naturalWidth: wide, naturalHeight: high } = e.target, first = Math.min(...boxes.map(b => b[1])), end = Math.max(...boxes.map(b => b[1] + b[3]));
    const clip = (y, h) => { const from = Math.max(0, Math.min(y, high - 1)); return [from, Math.max(1, Math.min(y + h, high) - from)]; };
    const [y, h] = line ? clip(line[1] - 0.1 * line[3], 1.3 * line[3]) : at === "top" ? clip(first - Math.min(first, 0.5 * wide), Math.min(first, 0.5 * wide)) : clip(end, 0.22 * wide);
    const [x, w] = line ? [Math.max(0, line[0]), Math.max(1, Math.min(line[2], wide - Math.max(0, line[0])))] : [0, wide];
    cut.style.aspectRatio = `${w} / ${h}`;
    Object.assign(e.target.style, { width: 100 * wide / w + "%", left: -100 * x / w + "%", top: -100 * y / h + "%" });
  } }));
  return cut;
}

function askScreen(s, title, from, key) {
  const form = drafts.get(key), photo = photoOf(s), card = el("div", { class: "ask edit" });
  const table = finished => { tables.set(key, finished); correctScreen(s, title, from); };
  let busy = false, shown = 0, now = null, told = true;
  const often = new Map();                                              // how often each question was shown
  async function look(before = null) {
    busy = true;
    const colour = form.colour;
    try {
      const answer = await api("check?id=" + s.id, JSON.stringify(form));
      if (!card.isConnected) return;
      form.confirmed = answer.confirmed;
      if (answer.colour && form.colour === colour) form.colour = answer.colour;
      const open = questions(form, answer.problems.filter(p => !p.confirmed), key);
      if (before) say("");                                               // what was said about the question before
      if (!open.length) return answer.whole || !before ? table(true) : await enterSheet(s, form, key, from, () => table(true));
      show(open);
      if (before && before.text === now.text && now.problems.length) say(now.problems[0].text
        + (!now.problems[0].confirm && answer.anyway.over.length ? ". If the paper says exactly this, click Show the whole sheet, then Enter anyway." : ""), true);
    } catch (error) { say(fault(error), true); } finally { busy = false; }
  }
  // A key that is held down or hit twice, or a double click, must not answer the next question too.
  const ready = () => !busy && Date.now() - shown > 400;
  function yes() {
    if (!ready()) return;
    now.yes?.();
    told = false;                                                       // what the ERP said is read once
    look(now);
  }
  function show(open) {
    now = open[0];
    often.set(now.text, (often.get(now.text) || 0) + 1);
    if (often.get(now.text) === 3) tell("question", `Shown 3 times: ${now.text}`, now.problems.map(p => p.text).join("\n"));
    const q = now, counted = q.problems.filter(p => p.confirm), all = counted.length > 0 && counted.length === q.problems.length, only = !q.yes && all;
    const both = q.yes && all && q.row;                                  // the line is unclear and its weight unusual: one click answers both, Enter only the first
    const input = (from, name, label) => el("label", { class: name }, el("span", {}, label), el("input", { type: "text", value: from[name] ?? "", autocomplete: "off", spellcheck: false,
      class: q.red.includes(name) ? "unclear" : "", oninput(e) { from[name] = e.target.value; } }));
    const ship = () => el("div", { class: "by", role: "radiogroup", "aria-label": "Ship" }, [["SEA", "Sea"], ["AIR", "Air"]].map(([value, text]) => el("label", { class: "choice" },
      el("input", { type: "radio", name: "by", checked: form.ship === value, onchange() { form.ship = value; } }), text)));
    card.replaceChildren(...[el("p", { class: "left" }, open.length === 1 ? "Last question" : `${open.length} questions left`), el("h3", {}, q.text),
      ...s.problems.filter(p => told && !p.code && p.text).map(p => el("p", { class: "told" }, p.text)), cutOf(s, q.row ? q.row.line ?? -1 : q.at),
      el("div", { class: "values" }, q.row ? LINE.map(([name, label]) => input(q.row, name, label)) : q.fields.map(name => name === "ship" ? ship() : input(form, name, TOP_NAMES[name]))),
      q.lost && el("p", { class: "misfit" }, q.lost), ...q.problems.filter(p => p.text !== q.text).map(p => el("p", { class: "misfit" }, p.text)),
      el("div", { class: "buttons" }, only ? button(yesTo(counted[0]), () => {
        if (!ready()) return;
        form.confirmed = [...form.confirmed, counted[0].text];
        look(q);
      }, "main big") : both ? button(yesTo(counted[0]), () => {
        if (!ready()) return;
        form.confirmed = [...form.confirmed, ...counted.map(p => p.text)];
        yes();
      }, "main big") : button(q.lost ? "No line is missing" : q.yes ? "This is right" : "Check again", yes, "main big"),
        q.lost && button("A line is missing", () => { addLine(form); table(false); }), (only || both) && button(q.fields?.includes("colour") ? "I changed the colour" : "I changed a number", yes), button("Show the whole sheet", () => { say(""); table(false); })),
      el("p", { class: "hint" }, q.yes ? "Compare the numbers with the photo. Put wrong ones right, then press Enter." : only ? "Look into the carton or at the paper. Click the button only when it is true." : "Put it right, then press Enter.")].filter(Boolean));
    card.onkeydown = event => {
      if (event.key !== "Enter" || event.target.type === "button") return;
      event.preventDefault();
      if (!event.repeat) yes();
    };
    photo.mark([]);
    photo.follow(q.row?.line ?? undefined);
    const start = card.querySelector("input.unclear, input:checked") || card.querySelector("input");
    start?.focus({ preventScroll: true });
    if (start?.type === "text") start.select();
    shown = Date.now();
  }
  title.classList.add("tight");
  draw(title, el("div", { class: "sheet correct" }, photo.node, card));
  look();
}

let newPhotoFor = 0;
function pickNewPhoto(id) {
  newPhotoFor = id;
  $("file").value = "";
  $("file").click();
}
$("file").addEventListener("change", () => {
  const file = $("file").files[0];
  if (file) act(`new_photo?id=${newPhotoFor}&name=${encodeURIComponent(file.name)}`, file, () => go("main"));
});

// --- phones

function phoneNotes(p) {
  return [p.error && el("p", { class: "quiet" }, "Phone photos: " + p.error),
    p.problems.length > 0 && el("div", { class: "notice" }, el("div", {}, p.problems.map(t => el("p", {}, t))),
      button("Close message", () => act("phone_ok"), "small"))].filter(Boolean);
}

let codeShown = false;
let codeNumber = 0;             // a new number makes the browser ask for the picture again

function phonesScreen(p) {
  const title = el("div", { class: "title" }, el("h2", {}, "Phones"));
  if (!p.address) return draw(title, el("section", { class: "panel" },
    el("div", { class: "grow" }, el("h2", {}, "Phone photos are not set up"), el("p", {}, "Fill in the address for phone photos in Settings first.")),
    button("Open Settings", () => go("settings"), "main big")));
  const again = () => { drawn = ""; };
  const show = () => act("phone_first", "", () => { codeShown = true; codeNumber++; again(); });
  const fresh = button("Make a new code", async () => {
    if (!await ask("Phones that use the old code stop working and must scan the new one.", "Make a new code")) return;
    let answer = await newCode("phone_new");
    if (answer?.stuck && await ask(`The old code could not be closed. ${answer.stuck} If you go on, photos that were sent but are not here yet are lost.`, "Make it anyway"))
      answer = await newCode("phone_new?give_up=1");
    if (answer && !answer.stuck) { codeShown = true; codeNumber++; again(); }
    await refresh();
    if (answer && !answer.stuck) say("The new code is ready.");
  });
  const visible = codeShown && p.paired && !p.old;
  const steps = ["Open the camera of the phone and point it at this code.", "Open the link that appears.", "Send photos of the sheets. Photos that are chosen together become one batch."];
  draw(title, ...phoneNotes(p),
    p.old ? el("section", { class: "panel" }, el("div", { class: "grow" }, el("h2", {}, "A new code is needed"),
      el("p", {}, "The present code does not fit the address in Settings.")), fresh)
    : visible ? el("section", { class: "code" }, el("img", { src: "/api/phone_code?n=" + codeNumber, alt: "Phone code" }),
      el("div", {}, el("ol", {}, steps.map(t => el("li", {}, t))), el("p", { class: "quiet" }, "Whoever scans this code can send photos to this PC."),
        el("div", { class: "buttons" }, button("Hide phone code", () => { codeShown = false; again(); refresh(); }), fresh)))
    : el("section", { class: "panel" }, el("div", { class: "grow" }, el("h2", {}, "Send photos from a phone"),
      el("p", {}, "A phone scans the code once and stays linked to this PC.")),
      el("div", { class: "buttons" }, p.paired && fresh, button("Show phone code", show, "main big"))));
}

async function newCode(path) {
  say("Collecting the last photos of the old code. This can take a minute.");
  try {
    const answer = await api(path, "");
    say("");
    return answer;
  } catch (error) {
    say(fault(error), true);
  }
}

// --- update

// On top of every screen, also when the page is scrolled down, so that nobody goes on with an old version for days. Only the screen Update itself does not need it.
function updateBar(u) {
  const bar = $("newer"), [head, text, work] = bar.children, late = u.step === "ready" || u.step === "failed" && u.version;
  bar.hidden = !(u.installed && (u.step === "available" || late) && place.name !== "update");
  if (bar.hidden) return;
  head.textContent = u.step === "ready" ? `Version ${u.version} is ready.` : `Version ${u.version} is out. Please update.`;
  text.textContent = u.busy ? "Possible as soon as the batch is finished." : u.step === "ready" ? "The program must start again." : "It takes a few minutes. Your lists, photos and settings stay.";
  work.disabled = u.busy;
}
$("newer").querySelector("button").addEventListener("click", () => {
  const step = state.update.step;
  go("update");
  if (step === "available") { installing = true; act("update_get"); }
});

let installing = false;         // the person pressed Install and stayed on this screen, so the last step needs no other press

function updateScreen(u) {
  const panel = (head, lines, work = null, bar = null) => draw(el("div", { class: "title" }, el("h2", {}, "Update")), el("section", { class: "panel" },
    el("div", { class: "grow" }, el("h2", {}, head), lines.filter(Boolean).map(t => el("p", {}, t)), bar), work && el("div", { class: "buttons" }, work)));
  const wait = u.busy && "A batch is open. Update when it is finished.";
  const install = () => { installing = true; act("update_get"); };
  const change = () => {
    installing = false;
    startAgain("update_switch", 240, `Version ${u.version} is starting. This can take some minutes. Leave this window open.`, u.version);
  };
  if (!u.installed) return panel("Updates only work in the installed program", [`This is version ${state.version}, started from the source code.`]);
  if (u.step === "checking") return panel("Looking for a new version", [`You have version ${state.version}.`]);
  if (u.step === "available") return panel(`Version ${u.version} is available`,
    [`You have version ${state.version}. Your lists, photos and settings stay. The program starts again at the end.`, wait],
    button("Install", install, "main big", { disabled: u.busy }));
  if (u.step === "loading") return panel(u.text, [u.busy ? "It goes on when the batch is finished." : `${u.percent} percent`], null,
    el("progress", { max: 100, value: u.percent, "aria-label": u.text }));
  if (u.step === "testing") return panel(u.text, [u.busy ? "It goes on when the batch is finished." : "This can take some minutes."]);
  if (u.step === "ready" && installing && !u.busy) return change();
  if (u.step === "ready") return panel(`Version ${u.version} is ready`, ["The program must start again.", wait],
    button("Start the new version", change, "main big", { disabled: u.busy }));
  if (u.step === "failed") return panel("The update did not work", [u.text, wait],
    button("Try again", u.version ? install : () => act("update_look"), "main big", { disabled: u.busy }));
  panel(u.step === "newest" ? "No new version" : "Update", [u.text || `You have version ${state.version}.`], button("Look again", () => act("update_look")));
}

// --- settings

function settingsScreen(s) {
  const field = (name, note, control, id = "") => el("div", { class: "field" }, el(id ? "label" : "div", id ? { htmlFor: id } : { class: "name" }, name, note && el("small", { style: "font-weight: 400" }, note)), control);
  const text = (id, value, more = {}) => el("input", { id, type: "text", value, autocomplete: "off", spellcheck: false, ...more });
  const choice = (name, value, options) => el("div", { role: "radiogroup" }, Object.entries(options).map(([key, label]) =>
    el("label", { class: "choice" }, el("input", { type: "radio", name, value: key, checked: key === value }), label)));
  const picked = name => document.querySelector(`input[name=${name}]:checked`)?.value;
  const save = () => act("settings", JSON.stringify({
    erp_url: $("erp_url").value, user: $("user").value, password: $("password").value, over_percent: $("over_percent").value,
    login: picked("login"), browser: picked("browser") ?? s.browser, practice: picked("practice") === "on", look_first: (picked("look_first") ?? "on") === "on",
    phone_address: $("phone_address").value,
  }), () => { drawn = ""; say("Settings saved."); });
  draw(el("div", { class: "title" }, el("h2", {}, "Settings")), el("section", { class: "form" },
    field("ERP address", "Starts with http://", text("erp_url", s.erp_url), "erp_url"),
    field("Login type", "", choice("login", s.login, { supplier: "Supplier", master: "Master" })),
    field("User name", "", text("user", s.user), "user"),
    field("Password", s.password_saved ? "A password is saved. Leave empty to keep it." : "No password is saved.",
      text("password", "", { type: "password", autocomplete: "new-password", placeholder: s.password_saved ? "Saved" : "" }), "password"),
    s.own_browser ? "" : field("Browser", "", choice("browser", s.browser, { chrome: "Chrome", edge: "Edge" })),
    field("Practice mode", "On: everything is typed, nothing is saved.", choice("practice", s.practice ? "on" : "off", { on: "On", off: "Off, save in the ERP" })),
    field("Sheets that were read without a doubt", "", s.look_first_may_change ? choice("look_first", s.look_first ? "on" : "off", { on: "A person compares them once, then they are entered", off: "Enter them without asking" })
      : el("div", {}, "A person compares them once with the photo, then they are entered.")),
    field("Allowed difference from the ordered quantity, in percent", "", text("over_percent", s.over_percent, { type: "number", min: 0, max: 100 }), "over_percent"),
    field("Address for phone photos", "Starts with https://. Leave empty if phones are not used.", text("phone_address", s.phone_address), "phone_address"),
    field("Inbox shortcut on the desktop", "Photos that are put in this folder together become one batch.", el("div", {}, button("Create shortcut", () => act("shortcut", "", () => say("The shortcut Inbox is on the desktop."))))),
    field("Finished sheets for training", "One file with the photos and their right values, so that the program learns to read better. It stays on this PC until you copy it.", el("div", {}, button("Make the file", () => act("for_training", "",
      a => say(`${a.sheets} ${a.sheets === 1 ? "sheet is" : "sheets are"} in the file "${a.file}". Its folder is open now.`))))),
    el("div", { class: "buttons" }, button("Save settings", save, "main"), button("Cancel", () => go("main")))));
}

// --- header, photos dropped into the window, start

$("nav-main").addEventListener("click", () => go("main"));
$("nav-history").addEventListener("click", () => go("history"));
$("nav-phones").addEventListener("click", () => { codeShown = false; go("phones"); });
$("nav-settings").addEventListener("click", () => go("settings"));
$("nav-update").addEventListener("click", async () => {
  go("update");
  if (state?.update.installed && !["checking", "loading", "testing", "ready"].includes(state.update.step)) await act("update_look");
});
// The program itself is asked: just after Start this page may not have heard yet that a batch runs. Without an answer the last known state counts.
const running = async () => { try { return (await api("state")).mode !== "idle"; } catch { return Boolean(state) && state.mode !== "idle"; } };
const mayEnd = async yes => !await running() || await ask("Sheets are being entered. What is left stays in the queue until the next start.", yes);
$("nav-restart").addEventListener("click", async () => {
  if (await mayEnd("Restart")) startAgain("restart", 60, "The program is starting again.");
});
$("nav-close").addEventListener("click", async () => {
  if (!await mayEnd("Close")) return;
  gone = true;                  // no other request while it ends
  say("The program is closing.");
  clearTimeout(messageTimer);
  try {
    await api("close", "");
  } catch (error) {
    if (!(error instanceof TypeError)) {        // a TypeError: it does not answer, so it has ended already
      gone = false;
      say(fault(error), true);
      return refresh();
    }
  }
  $("view").replaceChildren();
  for (const b of document.querySelectorAll("nav button")) b.disabled = true;
  say("The program is closed. You can close this window.");
  clearTimeout(messageTimer);
  window.close();
});

// Asks the program to end, and opens the page of the one that starts after it.
async function startAgain(path, seconds, text, version = "") {
  gone = true;                  // no other request while it ends
  say(text);
  clearTimeout(messageTimer);
  try {
    const { next } = await api(path, "");
    if (version) sessionStorage.setItem("update", version);
    $("view").replaceChildren();
    for (const end = Date.now() + seconds * 1000; Date.now() < end;) {
      await new Promise(done => setTimeout(done, 500));
      const up = await fetch("/up?key=" + next).catch(() => null);
      if (up && up.ok) return location.replace("/?key=" + next);
    }
    say("The program did not start again. Start it from its icon.", true);
  } catch (error) {
    gone = false;
    say(fault(error), true);
    refresh();
  }
}

async function add(files) {
  say("");
  const failed = [], group = crypto.randomUUID();       // photos that are added together are one batch
  let n = 0, batch = null;
  for (const file of files) {
    say(`Adding photo ${++n} of ${files.length}.`);
    try {
      if (file.size > 40 * 1024 * 1024) throw new Error(`${file.name} is larger than 40 MB`);
      await api(`add?group=${group}&name=${encodeURIComponent(file.name)}`, file);
    } catch (error) {
      failed.push(error instanceof TypeError ? `${file.name} could not be added` : error.message);
    }
  }
  try {
    batch = (await api("added?group=" + group, "")).batch;
  } catch (error) { failed.push(error.message); }
  const added = batch ? `${count(files.length - failed.length, "photo")} added as batch ${batch}.` : "";
  say([...failed, added].filter(Boolean).join(". "), failed.length > 0);
  refresh();
}
$("files").addEventListener("change", async () => { await add([...$("files").files]); $("files").value = ""; });

let hideDrop = 0;
addEventListener("dragover", event => {
  event.preventDefault();
  clearTimeout(hideDrop);
  hideDrop = setTimeout(() => { $("drop").hidden = true; }, 250);
  $("drop").hidden = !event.dataTransfer.types.includes("Files");
});
addEventListener("drop", event => {
  event.preventDefault();
  $("drop").hidden = true;
  if (event.dataTransfer.files.length) {
    if (place.name !== "main") go("main");
    add([...event.dataTransfer.files]);
  }
});

new EventSource("/api/alive");      // tells the program that a window is open
refresh().then(() => {              // after an update: did the new version start, or did the launcher go back?
  const wanted = sessionStorage.getItem("update");
  sessionStorage.removeItem("update");
  if (wanted && state) say(wanted === state.version ? `Version ${wanted} is installed.`
    : `Version ${wanted} did not start on this PC. Version ${state.version} is running again.`, wanted !== state.version);
});
(async function poll() {
  await refresh();
  setTimeout(poll, state && state.mode !== "idle" ? 1000 : 2000);
})();
