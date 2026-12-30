// Finds things on an ERP page the way a person does: by the words on the screen. Returns elements to Playwright.
(() => {
  const tight = s => (s || "").replace(/\s+/g, "").toLowerCase();
  const seen = e => { const r = e.getBoundingClientRect(); return r.width > 1 && r.height > 1 && getComputedStyle(e).visibility !== "hidden" };
  const own = e => [...e.childNodes].filter(n => n.nodeType === 3).map(n => n.data).join(" ");
  const CONTROL = "input:not([type=hidden]):not([type=radio]):not([type=checkbox]), textarea, select, .select2-selection";
  const root = () => document.querySelector("[data-pf-scope]") || document;
  const heads = t => [...t.querySelectorAll("thead th, thead td")].map(h => tight(h.textContent));

  // The control that belongs to a label: the only one beside it in the page, else to its right on the same line, or straight below it.
  // A box in a table never belongs to a label outside that table: lines scrolled out of sight can lie under the label.
  function control(label) {
    const want = tight(label).replace(/:$/, "");
    const labels = [...root().querySelectorAll("*")].filter(e => seen(e) && !e.closest("th") && tight(own(e)).replace(/:$/, "") === want);
    let best = null, score = 1e9;
    for (const l of labels) {
      const beside = [...l.parentElement.querySelectorAll(CONTROL)].filter(seen);
      if (beside.length === 1 && beside[0].closest("table") === l.closest("table")) return beside[0];
      const a = l.getBoundingClientRect();
      for (const c of root().querySelectorAll(CONTROL)) {
        if (!seen(c) || c.closest("table") !== l.closest("table")) continue;
        const b = c.getBoundingClientRect(), middle = (a.top + a.bottom) / 2;
        let d = 1e9;
        if (b.left >= a.left + 5 && b.top <= middle && b.bottom >= middle) d = Math.max(0, b.left - a.right);
        else if (b.top >= a.bottom - 4 && b.top - a.bottom < 45 && b.left < a.right && b.right > a.left) d = 400 + b.top - a.bottom;
        if (d < score && d < 500) { score = d; best = c }
      }
    }
    return best;
  }
  // Every choice of a drop-down, also of one that the page hides behind its own search box.
  function choices(label) {
    let c = control(label);
    if (c && c.tagName !== "SELECT") c = [...(c.closest(".select2-container")?.parentElement || c.parentElement).querySelectorAll("select")].pop();
    return c && c.options ? [...c.options].map(o => o.textContent.trim()) : null;
  }
  function button(text) {
    const want = tight(text), all = [...root().querySelectorAll("button, a, input[type=button], input[type=submit], [role=button], [role=tab], li, span, div")];
    return all.filter(e => seen(e) && tight(e.tagName === "INPUT" ? e.value : e.textContent) === want).pop() || null;
  }
  // A table by its headings. The headings may sit in a separate table above the scrolling lines.
  function table(names) {
    const want = names.map(tight), has = t => { const h = heads(t); return want.every(w => h.includes(w)) };
    const all = [...root().querySelectorAll("table")], lines = t => [...t.tBodies].reduce((n, b) => n + b.rows.length, 0), found = all.filter(has);
    if (!found.length) return null;
    const head = heads(found[0]);
    // With a second table of the same headings on the page, the one with the most lines is the list. After a search it has only a few: then the one that was marked while it was whole.
    const body = found.find(t => t.hasAttribute("data-pf-list") && seen(t)) || found.filter(t => seen(t) && lines(t)).sort((a, b) => lines(a) - lines(b)).pop() || all.find(t => seen(t) && t.tBodies[0]?.rows[0]?.cells.length === head.length) || found.find(seen);
    return body ? {body, head} : null;
  }
  function mark(names) {
    if ([...document.querySelectorAll("[data-pf-list]")].some(seen)) return true;       // the list may show only what was searched for before
    const t = table(names);
    if (t) t.body.setAttribute("data-pf-list", "");
    return !!t;
  }
  function read(names) {
    const t = table(names); if (!t) return null;
    return {head: t.head, rows: [...t.body.tBodies].flatMap(b => [...b.rows]).filter(r => r.cells.length === t.head.length)
      .map(r => [...r.cells].map(c => { const i = c.querySelector("input:not([type=hidden]), select"); return (i ? i.value : c.textContent).trim() }))};
  }
  // The ERP's own numbers of the colour and the size of every line. They are sent when it saves, the names are not.
  function ids(names) {
    const t = table(names); if (!t) return null;
    return [...t.body.tBodies].flatMap(b => [...b.rows]).filter(r => r.cells.length === t.head.length).map(r => [r.dataset.comboid || "", r.dataset.sizeid || ""]);
  }
  function cell(names, row, heading, inside) {
    const t = table(names); if (!t) return null;
    const r = [...t.body.tBodies].flatMap(b => [...b.rows]).filter(r => r.cells.length === t.head.length)[row];
    const c = r && r.cells[t.head.lastIndexOf(tight(heading))];
    return c ? (inside ? c.querySelector(inside) : c) : null;
  }
  const lines = t => [...t.body.tBodies].flatMap(b => [...b.rows]).filter(r => r.cells.length === t.head.length);
  const count = names => { const t = table(names); return t ? lines(t).length : 0 };
  // Presses the button in a cell, like the + and - of a carton line. False when there is none, or when it cannot be pressed now.
  function press(names, row, heading) {
    const e = cell(names, row, heading, "button, a, input, img, i");
    if (!e || !seen(e) || e.disabled) return false;
    e.click();
    return true;
  }
  // Types many fields of a table, one after the other, each as the page gets it from a person: into the field, the value, "input", "change", out of the field. One by one through the
  // browser's remote control this took 20 seconds on an old PC. Stops at a field that cannot be typed into; the caller reads everything back.
  function fill(names, jobs) {
    const t = table(names); if (!t) return 0;
    const rows = lines(t), at = {};
    let done = 0;
    for (const [row, heading, value] of jobs) {
      const el = rows[row]?.cells[at[heading] ??= t.head.lastIndexOf(tight(heading))]?.querySelector("input");
      if (!el || el.readOnly || el.disabled) return done;
      if (el.value.trim() === "" || Number(el.value) !== Number(value)) {
        el.focus();
        el.value = value;
        el.dispatchEvent(new Event("input", {bubbles: true}));
        el.dispatchEvent(new Event("change", {bubbles: true}));
        el.blur();
      }
      done++;
    }
    return done;
  }
  // A round choice by the word beside it, like "Internal". null when it is not there or hidden.
  function radio(text) {
    const word = r => r.closest("label") || r.parentElement;
    return [...root().querySelectorAll("input[type=radio]")].find(r => seen(word(r)) && tight(word(r).textContent) === tight(text)) || null;
  }
  const chosen = text => { const r = radio(text); return r ? r.checked : null };
  // The report that the ERP prints, by itself: how it looks now, with its pictures inside, without scripts, links and names. null while it is not there.
  const LOOK = ["display", "box-sizing", "vertical-align", "text-align", "white-space", "word-break", "overflow-wrap", "font-family", "font-size", "font-weight", "font-style", "line-height", "color", "background-color",
    "border-collapse", "border-spacing", "table-layout", ...["top", "right", "bottom", "left"].flatMap(s => [`padding-${s}`, `margin-${s}`, `border-${s}-width`, `border-${s}-style`, `border-${s}-color`])];
  async function printed(order) {
    const has = e => tight(e.textContent).includes(tight(order)), tables = [...document.querySelectorAll("table")].filter(t => seen(t) && has(t) && !t.querySelector("input:not([type=hidden]), select, button"));
    if (!tables.length) return null;
    let e = tables.pop();
    while (e.parentElement && e.parentElement !== document.body && ![...e.parentElement.querySelectorAll("input:not([type=hidden]), select, button, packflow-label")].some(seen)) e = e.parentElement;
    const copy = e.cloneNode(true), from = [e, ...e.querySelectorAll("*")], to = [copy, ...copy.querySelectorAll("*")], kinds = new Map(), gone = [];
    for (let i = 0; i < from.length; i++) {
      const old = from[i], now = to[i], is = old.tagName, how = getComputedStyle(old);
      if (["SCRIPT", "NOSCRIPT", "STYLE", "LINK", "IFRAME", "INPUT", "SELECT", "BUTTON", "TEXTAREA", "OBJECT", "EMBED"].includes(is) || how.display === "none") { gone.push(now); continue }
      let text = LOOK.map(p => `${p}:${how.getPropertyValue(p)}`).join(";");
      if (old.querySelector("table")) text += ";margin-left:0;margin-right:0;padding-left:0;padding-right:0";       // what puts the report into the middle of the window makes it narrower on paper
      if (["TABLE", "TD", "TH", "COL", "IMG"].includes(is)) text += `;width:${how.width}`;
      if (["TR", "TD", "TH", "IMG"].includes(is)) text += `;height:${how.height}`;
      for (const a of [...now.attributes]) if (!["colspan", "rowspan"].includes(a.name)) now.removeAttribute(a.name);
      if (is === "IMG") {
        if (!old.complete) return null;
        try {
          const data = await (await fetch(old.src)).blob();
          if (!data.type.startsWith("image/")) throw 0;
          now.src = await new Promise(done => { const r = new FileReader(); r.onload = () => done(r.result); r.readAsDataURL(data) });
        } catch { gone.push(now); continue }
      }
      if (!kinds.has(text)) kinds.set(text, `c${kinds.size}`);
      now.className = kinds.get(text);
    }
    gone.forEach(g => g.remove());
    return {body: copy.outerHTML, style: [...kinds].map(([text, name]) => `.${name}{${text}}`).join("\n"), text: copy.textContent};
  }
  // Limits the searches above to the window with this title (or to the whole page again).
  function scope(title, needs) {
    document.querySelectorAll("[data-pf-scope]").forEach(e => e.removeAttribute("data-pf-scope"));
    if (!title) return true;
    const t = [...document.querySelectorAll("*")].filter(e => seen(e) && tight(own(e)) === tight(title)).pop();
    for (let e = t; e && e !== document.body; e = e.parentElement)
      if ([...e.querySelectorAll("button, a, input")].some(b => seen(b) && tight(b.value || b.textContent) === tight(needs))) { e.setAttribute("data-pf-scope", ""); return true }
    return false;
  }
  // The ERP's own message window: its text, or "" when it is closed.
  function popup() {
    const w = document.getElementById("AlertModal");
    if (!w || !seen(w)) return "";
    const labels = [...w.querySelectorAll("[id^=Alertlabel]")].filter(seen).map(e => e.innerText.trim()).filter(Boolean);
    return labels.join(" ") || w.innerText.trim();
  }
  window.__pf = {mark, control, choices, button, read, ids, cell, count, press, fill, radio, chosen, printed, scope, popup};
})()
