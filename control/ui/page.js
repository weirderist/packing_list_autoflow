"use strict";
// Text from the reports only ever goes into the page as text, never as HTML.
const $ = id => document.getElementById(id);
let state = null, shown = "errors", all = false;

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) key === "class" ? node.className = value : key.startsWith("on") ? node.addEventListener(key.slice(2), value) : key in node ? node[key] = value : node.setAttribute(key, value);
  node.append(...children.flat(Infinity).filter(c => c !== null && c !== undefined && c !== false).map(c => c instanceof Node ? c : String(c)));
  return node;
}
const button = (text, work, kind = "", more = {}) => el("button", { type: "button", class: kind, onclick: work, ...more }, text);
const count = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const table = (heads, rows) => el("table", {}, el("thead", {}, el("tr", {}, heads.map(h => el("th", { class: h.startsWith("#") ? "number" : "", scope: "col" }, h.replace("#", ""))))), el("tbody", {}, rows));
function say(text) { $("message").textContent = text; $("message").className = "bad"; $("message").hidden = !text; }

async function api(path, body) {
  const answer = await fetch("/api/" + path, body === undefined ? {} : { method: "POST", body: JSON.stringify(body) }).catch(() => { throw new Error("The control page has ended. Start it again from its icon."); });
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw new Error(data.error || "The control page has ended. Start it again from its icon.");
  return data;
}

function when(text) {
  if (!text) return "never";
  const at = new Date(text.replace(" ", "T")), time = at.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }), days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(at).setHours(0, 0, 0, 0)) / 864e5);
  return days === 0 ? `today ${time}` : days === 1 ? `yesterday ${time}` : `${at.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })} ${time}`;
}
const share = d => d.entered ? `${Math.round(100 * d.without / d.entered)} %` : "-";

function syncPanel() {
  const s = state, busy = s.syncing, came = s.came;
  const what = came && [came.reports && count(came.reports, "problem report"), came.counts && count(came.counts, "daily count"), came.photos && count(came.photos, "photo")].filter(Boolean).join(", ");
  return el("section", { class: "panel" },
    el("div", { class: "grow" }, el("h2", {}, busy ? "Collecting from Cloudflare" : s.synced ? `Last sync ${when(s.synced)}` : "Not synced yet"),
      busy ? el("p", {}, "This can take some minutes when a lot is waiting.") : [
        s.fault && el("p", { class: "bad" }, s.fault + (s.synced ? " What was collected before is shown below." : "")),
        came && (what ? el("p", {}, `New: ${what}.`) : !s.fault && el("p", {}, "Nothing new was waiting.")),
        el("p", { class: s.overdue ? "bad" : "" }, s.overdue ? "The last sync is almost a week ago. Cloudflare keeps things for 7 days only: press Sync now." : "Cloudflare keeps things for 7 days, so press Sync at least once a week. Nothing runs in between.")]),
    el("div", { class: "buttons" }, button("Phone", () => phone(), "", { disabled: busy }), button("Sync", sync, "main big", { disabled: busy })));
}

/** One phone may look at the same things from anywhere. It fetches them from Cloudflare itself, this PC may be off. */
function phone(code = false, busy = "") {
  const ask = (path, text, then) => async () => {
    say("");
    phone(code, text);
    try { state = await api(path, {}); then(); } catch (error) { phone(); say(error.message); }
  };
  draw(el("section", { class: "panel" }, el("div", { class: "grow" }, el("h2", {}, busy || "Master control on your phone"),
      el("p", {}, state.phone ? `A phone is linked since ${when(state.phone)}.` : "No phone is linked."),
      el("p", {}, "The phone gets the reports from Cloudflare by itself, also when this PC is off. One phone at a time: a new code cuts off the phone before it.")),
    !busy && el("div", { class: "buttons" }, code ? button("Done", ask("phone-done", "One moment", main), "main big")
      : [button("Back", main), state.phone && button("Cut the phone off", ask("phone-off", "One moment", () => phone())), button("Show the code", ask("phone", "Preparing the code", () => phone(true)), "main big")])),
    code && !busy && el("div", { class: "code" }, el("img", { src: "/api/qr?" + Date.now(), alt: "QR code for your phone" }),
      el("ol", {}, ["Open the camera on your phone and point it at the code.", "Open the link in Chrome and wait until the numbers are there.", "In Chrome, open the menu at the top right and choose Add to Home screen. From then on the icon opens it.", "Press Done here."].map(t => el("li", {}, t)),
        el("p", { class: "quiet" }, "The code is good for one phone and for 30 minutes. Do not send it to anybody: whoever has it can see every report."))));
}

async function sync() {
  say("");
  state.syncing = true;
  main();
  try { state = await api("sync", {}); } catch (error) { state.syncing = false; say(error.message); }
  main();
}

function numbers() {
  const s = state, cell = (n, name, kind = "") => el("div", { class: kind }, el("b", {}, n), el("span", {}, name));
  return el("div", { class: "numbers" },
    el("section", {}, el("h3", {}, "Installations"), el("div", { class: "row" }, cell(s.installations, "PCs"), cell(s.active, "active in 7 days"))),
    el("section", {}, el("h3", {}, "Packing lists entered"), el("div", { class: "row" }, cell(s.done.today.entered, "today"), cell(s.done.week.entered, "7 days"), cell(s.done.all.entered, "all"),
      cell(share(s.done.week), "no question, 7 days", "minor"), cell(share(s.done.all), "no question, all", "minor"))),
    el("section", {}, el("h3", {}, "Errors"), el("div", { class: "row" }, cell(s.new_errors, "new", s.new_errors ? "bad" : ""), cell(s.errors, "all"))));
}

function pcTable() {
  return !state.pcs.length ? el("p", { class: "quiet" }, "No PC has sent anything yet. PCs with version 0.9.7 or newer report by themselves when the address for phone photos is filled in under Settings.")
    : table(["PC", "Supplier", "Version", "Windows", "Last heard", "#Today", "#7 days", "#All", "#No question", "#Waits for a person", "#Seconds a sheet", "#Errors"], state.pcs.map(p => el("tr", { class: p.active ? "" : "asleep" },
      el("td", {}, p.pc), el("td", {}, p.supplier || "-", p.practice && " (practice mode)"), el("td", {}, p.version), el("td", {}, p.windows), el("td", {}, when(p.heard)),
      ...[p.done.today.entered, p.done.week.entered, p.done.all.entered, share(p.done.all), (p.total.skipped || 0) + (p.total.retake || 0) + (p.total.unsure || 0) + (p.total.no_order || 0), p.seconds === null || p.seconds === undefined ? "-" : Math.round(p.seconds), p.errors]
        .map(n => el("td", { class: "number" }, n)))));
}

function problemList() {
  const of = { errors: p => p.error, all: () => true }, fits = of[shown] || (p => p.kind === shown), found = state.problems.filter(fits), few = all ? found : found.slice(0, 30);
  const filter = (key, name) => button(`${name} ${state.problems.filter(of[key] || (p => p.kind === key)).length}`, () => { shown = key; all = false; main(); }, "small", { "aria-pressed": String(shown === key) });
  const kinds = Object.entries(state.kinds).filter(([kind]) => state.problems.some(p => p.kind === kind));
  return [el("div", { class: "title", style: "margin: 26px 0 8px" }, el("h3", { style: "margin: 0" }, "What went wrong"), state.problems.some(p => p.new) && button("Mark all as seen", async () => {
      try { await api("look", { all: true }); state = await api("state"); } catch (error) { say(error.message); } main(); }, "small")),
    kinds.length > 0 && el("div", { class: "filter", style: "margin-bottom: 10px" }, filter("errors", "Errors"), kinds.map(([kind, name]) => filter(kind, name)), filter("all", "All")),
    found.length ? table(["Time", "PC", "Version", "Kind", "What", ""], few.map(p => el("tr", { class: `${p.new ? "new" : ""} ${p.error ? "error" : ""}` }, el("td", {}, when(p.at)), el("td", {}, p.pc), el("td", {}, p.version), el("td", {}, p.kind_name),
      el("td", { class: "what" }, p.text), el("td", { class: "act" }, button("Open", () => open_(p), "small", { "aria-label": `Open the report of ${p.at}` }))))) : el("p", { class: "quiet" }, "Nothing."),
    found.length > few.length && el("p", { style: "margin-top: 10px" }, button(`Show ${found.length - few.length} more`, () => { all = true; main(); }, "small"))];
}

function draw(...nodes) { $("view").replaceChildren(...nodes.flat(Infinity).filter(Boolean)); }
function main() {
  if (!state) return;
  draw(syncPanel(), numbers(), el("h3", {}, "PCs"), pcTable(), problemList());
}

async function open_(p) {
  say("");
  const y = scrollY, back = () => { main(); scrollTo(0, y); };
  let got;
  try { got = await api("report?file=" + encodeURIComponent(p.file)); await api("look", { files: [p.file] }); } catch (error) { return say(error.message); }
  p.new = false;
  state.new_errors = state.problems.filter(x => x.error && x.new).length;
  const r = got.report, file = encodeURIComponent(p.file), sheet = r.sheet?.sheet, kg = g => (g / 1000).toFixed(3);
  const list = state.problems.filter({ errors: x => x.error, all: () => true }[shown] || (x => x.kind === shown)), next = list[list.indexOf(p) + 1];
  draw(el("div", { class: "title" }, el("div", {}, el("h2", {}, got.kind_name), el("p", {}, `PC ${r.pc}, ${when(r.at)}, version ${r.version}` + (r.sheet ? `, batch ${r.sheet.batch}, sheet ${r.sheet.pos}, order ${r.sheet.order_no || "not read"}` : ""))),
      el("div", { class: "buttons" }, next && button("Next", () => open_(next)), button("Back", back))),
    el("ul", { class: "reasons" }, String(r.text || "").split("\n").map(t => el("li", {}, t))),
    el("div", { class: "report" },
      got.has.includes("page.html") && el("section", { class: "wide" }, el("h3", {}, "The page as the person had it"), el("iframe", { src: "/api/page?file=" + file, title: "The page as the person had it", sandbox: "" })),
      got.has.includes("window.jpg") && el("section", { class: "wide" }, el("h3", {}, "The window when Report was pressed"), el("img", { src: "/api/picture?of=window&file=" + file, alt: "The window of the program" })),
      got.has.includes("photo.jpg") && el("section", {}, el("h3", {}, "Photo"), el("img", { src: "/api/picture?file=" + file, alt: "Photo of the sheet" })),
      got.has.includes("erp.jpg") && el("section", {}, el("h3", {}, "The ERP at that moment"), el("img", { src: "/api/picture?of=erp&file=" + file, alt: "The ERP page" })),
      sheet && el("section", {}, el("h3", {}, "What the program has"), el("p", { class: "quiet", style: "margin-bottom: 8px" }, [sheet.order, sheet.style, sheet.colour, sheet.ship, sheet.box, `total ${sheet.total ?? "not read"}`].filter(Boolean).join(", ")),
        table(["Cartons", "Size", "#Pieces", "#Gross kg", "#Net kg", "Not clear"], sheet.rows.map(x => el("tr", {}, el("td", {}, x.first === x.last ? x.first : `${x.first} to ${x.last}`), el("td", {}, x.size), ...[x.pieces, kg(x.gross), kg(x.net)].map(n => el("td", { class: "number" }, n)), el("td", {}, x.doubts.join(", ")))))),
      r.events?.length > 0 && el("section", {}, el("h3", {}, "What happened to the sheet"), el("pre", {}, r.events.join("\n"))),
      r.recent?.length > 0 && el("section", { class: "wide" }, el("h3", {}, "The last sheets on this PC"), table(["Changed", "Sheet", "Order", "State", "What"], r.recent.map(s => el("tr", {}, el("td", {}, when(s.updated)), el("td", {}, `${s.batch}/${s.pos}`),
        el("td", {}, s.order_no), el("td", {}, s.state), el("td", { class: "what" }, [...s.problems, ...s.events.slice(-3)].join(" | ")))))),
      r.detail && el("section", { class: "wide" }, el("h3", {}, "Details"), el("pre", {}, r.detail)),
      got.log && el("section", { class: "wide" }, el("h3", {}, "Log of the program"), el("pre", {}, got.log))));
  for (const pre of document.querySelectorAll("pre")) pre.scrollTop = pre.scrollHeight;
  scrollTo(0, 0);
}

new EventSource("/api/alive");             // the program ends when this window is closed
api("state").then(got => { state = got; main(); }, error => say(error.message));
