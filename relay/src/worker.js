// Passes encrypted photos from a phone to one office PC. It cannot open them: the key is only in the QR code and on the PC.
//
//   PUT    /v1/<channel>/<id>   phone: hand in a photo (201 new, 200 was already here)
//   GET    /v1/photos           PC: what is waiting      header X-Pickup-Secret
//   GET    /v1/photos/<id>      PC: one photo            header X-Pickup-Secret
//   DELETE /v1/photos/<id>      PC: photo is saved       header X-Pickup-Secret
//   DELETE /v1/photos           PC: stop using this channel for good
//   GET    /v1/training         phone: the public key for training copies (404: this relay makes none)
//   PUT    /v1/viewer           owner of a channel: from now on one phone may look at it (body: SHA-256 of its secret); DELETE: no phone may
//   GET    /v1/view/<channel>        that phone: what is waiting                     header X-View-Secret
//   GET    /v1/view/<channel>/<id>   that phone: one of them, with ?start its first bytes. It can neither hand in nor delete anything.
//   GET    /control             the page for that phone: the owner's master control
//
// The channel is SHA-256 of the pickup secret, so whoever has only the QR code can hand in but not collect or delete.
//
// Training copies: with the variables TRAINING_KEY and TRAINING_BOX (see training.mjs) a photo that comes with the header X-Copy-Key is also
// put into the channel TRAINING_BOX, behind that header's 256 bytes: the photo's own key, which only the owner of TRAINING_KEY can open.
import { DurableObject } from "cloudflare:workers";
import page from "./phone.html";
import control from "./control.html";

const MAX_PHOTO = 4 * 1024 * 1024;
const MIN_PHOTO = 12 + 16 + 1;                   // nonce, tag and at least one byte
const MAX_WAITING = 150;                         // photos per channel
const MAX_BYTES = 150 * 1024 * 1024;             // per channel; 30 channels stay under the 5 GB of the free plan
const KEEP = 7 * 24 * 3600 * 1000;
const CHUNK = 1024 * 1024;                       // one database row has a size limit
const COPY_KEY = 256;                            // bytes in front of a training copy
const START = 300;                               // bytes that show whether a copy is a photo or a report
const MAX_COPIES = 800, MAX_COPY_BYTES = 800 * 1024 * 1024;

const HEADERS = {
  "Cache-Control": "no-store",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Strict-Transport-Security": "max-age=31536000",
  "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
};

function answer(status, body = null, extra = {}) {
  const json = body !== null && !(body instanceof Uint8Array);
  return new Response(json ? JSON.stringify(body) : body, {
    status, headers: { ...HEADERS, ...(body === null ? {} : { "Content-Type": json ? "application/json" : "application/octet-stream" }), ...extra },
  });
}

const url64 = (text) => text.replace(/\+/g, "-").replace(/\//g, "_").replace("=", "");
const base64 = (buffer) => btoa(String.fromCharCode(...new Uint8Array(buffer)));
const sha256 = async (data) => base64(await crypto.subtle.digest("SHA-256", data));

const ready = {};                                // the pages and their policies, made once per start
async function policed(page) {
  const html = page.replace(/\r\n/g, "\n");
  const hash = async (tag) => `'sha256-${await sha256(new TextEncoder().encode(html.split(`<${tag}>`)[1].split(`</${tag}>`)[0]))}'`;
  const policy = `default-src 'none'; script-src ${await hash("script")}; style-src ${await hash("style")}; img-src blob: data:; `
    + "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
  return { html, policy };
}

export default {
  async fetch(request, env, context) {
    const path = new URL(request.url).pathname;
    const training = env.TRAINING_KEY && /^[\w-]{43}$/.test(env.TRAINING_BOX ?? "");
    if (path === "/" || path === "/control") {
      if (request.method !== "GET" && request.method !== "HEAD") return answer(405);
      const { html, policy } = await (ready[path] ??= policed(path === "/" ? page : control));
      return new Response(html, { headers: { ...HEADERS, "Content-Type": "text/html; charset=utf-8", "Content-Security-Policy": policy } });
    }
    if (path === "/v1/training") return request.method !== "GET" ? answer(405) : training ? answer(200, { key: env.TRAINING_KEY }) : answer(404);
    const box = (channel, body, more = "") => env.MAILBOX.get(env.MAILBOX.idFromName(channel))
      .fetch(new Request(`https://box${id ? "/" + id : "/"}${more}`, { method: request.method, body }));
    const hashed = async (secret) => url64(await sha256(Uint8Array.from(secret.match(/../g), (pair) => parseInt(pair, 16))));

    const upload = path.match(/^\/v1\/([\w-]{43})\/([0-9a-f]{32})$/);
    const pickup = path.match(/^\/v1\/photos(?:\/([0-9a-f]{32}))?$/);
    const view = path.match(/^\/v1\/view\/([\w-]{43})(?:\/([0-9a-f]{32}))?$/);
    const id = upload?.[2] ?? pickup?.[1] ?? view?.[2] ?? (path === "/v1/viewer" ? "viewer" : undefined);
    if (upload) {
      if (request.method !== "PUT") return answer(405);
      const size = Number(request.headers.get("Content-Length") ?? NaN);
      if (!Number.isInteger(size)) return answer(411);
      if (size > MAX_PHOTO) return answer(413);
      if (size < MIN_PHOTO) return answer(400);
      // The whole photo first: time that a mailbox spends waiting for a slow phone counts against the daily limit.
      const photo = await request.arrayBuffer(), copyKey = request.headers.get("X-Copy-Key") ?? "";
      const stored = await box(upload[1], photo);
      // The copy never holds up or fails the photo itself.
      if (training && stored.ok && /^[\w-]{342}$/.test(copyKey)) {
        const key = Uint8Array.from(atob(copyKey.replace(/-/g, "+").replace(/_/g, "/") + "=="), (c) => c.charCodeAt(0));
        context.waitUntil(box(env.TRAINING_BOX, new Blob([key, photo]), "?copy").catch(() => {}));
      }
      return stored;
    }
    if (view) {
      const secret = request.headers.get("X-View-Secret") ?? "";
      if (!/^[0-9a-f]{64}$/.test(secret)) return answer(401);
      if (request.method !== "GET") return answer(405);
      return box(view[1], undefined, `?view=${await hashed(secret)}${new URL(request.url).search === "?start" ? "&start" : ""}`);
    }
    if (pickup || id === "viewer") {
      const secret = request.headers.get("X-Pickup-Secret") ?? "";
      if (!/^[0-9a-f]{64}$/.test(secret)) return answer(401);
      if (request.method !== (pickup ? "GET" : "PUT") && request.method !== "DELETE") return answer(405);
      const viewer = request.method === "PUT" ? await request.text() : undefined;
      if (viewer !== undefined && !/^[\w-]{43}$/.test(viewer)) return answer(400);
      return box(await hashed(secret), viewer);
    }
    return answer(404);
  },
};

/** The waiting photos of one channel. */
export class Mailbox extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.tables();
  }

  tables() {
    // "done" is a table of its own so that a poll, which happens thousands of times a day, reads only what is waiting.
    this.sql.exec(`CREATE TABLE IF NOT EXISTS photos (id TEXT PRIMARY KEY, at INTEGER, size INTEGER) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS chunks (id TEXT, n INTEGER, data BLOB, PRIMARY KEY (id, n));
      CREATE TABLE IF NOT EXISTS done (id TEXT PRIMARY KEY, at INTEGER) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS closed (at INTEGER);
      CREATE TABLE IF NOT EXISTS viewer (secret TEXT);`);
  }

  one(query, ...values) {
    return this.sql.exec(query, ...values).toArray()[0];
  }

  async fetch(request) {
    const { pathname, search, searchParams } = new URL(request.url), id = pathname.slice(1);
    const data = request.method === "PUT" ? new Uint8Array(await request.arrayBuffer()) : null;
    if (this.one("SELECT at FROM closed")) return answer(410);
    if (id === "viewer") return this.lookedAtBy(data && new TextDecoder().decode(data));
    if (searchParams.has("view") && this.one("SELECT secret FROM viewer")?.secret !== searchParams.get("view")) return answer(403);
    if (id && searchParams.has("start")) return this.start(id);
    if (data) return this.put(id, data, search === "?copy");
    if (request.method === "DELETE") return id ? this.remove(id) : this.close();
    return id ? this.get(id) : answer(200, { photos: this.sql.exec("SELECT id, at, size FROM photos ORDER BY at, id").toArray() });
  }

  async put(id, data, copy) {
    // A phone that did not hear our answer sends the photo again, perhaps after the PC has already collected it.
    if (this.one("SELECT id FROM photos WHERE id = ? UNION ALL SELECT id FROM done WHERE id = ?", id, id)) return answer(200);
    if (data.length < MIN_PHOTO || data.length > MAX_PHOTO + (copy ? COPY_KEY : 0)) return answer(400);
    const { count, bytes } = this.one("SELECT COUNT(*) AS count, COALESCE(SUM(size), 0) AS bytes FROM photos");
    if (count >= (copy ? MAX_COPIES : MAX_WAITING) || bytes + data.length > (copy ? MAX_COPY_BYTES : MAX_BYTES)) return answer(507);
    const last = this.one("SELECT MAX(at) AS at FROM photos").at ?? 0;
    const at = Math.max(Date.now(), last + 1);   // keeps the order in which photos arrived
    this.ctx.storage.transactionSync(() => {
      for (let n = 0; n * CHUNK < data.length; n++) {
        this.sql.exec("INSERT INTO chunks VALUES (?, ?, ?)", id, n, data.slice(n * CHUNK, (n + 1) * CHUNK));
      }
      this.sql.exec("INSERT INTO photos VALUES (?, ?, ?)", id, at, data.length);
    });
    if (await this.ctx.storage.getAlarm() === null) await this.ctx.storage.setAlarm(at + KEEP);
    return answer(201);
  }

  lookedAtBy(secret) {
    this.ctx.storage.transactionSync(() => {
      this.sql.exec("DELETE FROM viewer");           // one phone at a time: a new one takes the place of the old one
      if (secret) this.sql.exec("INSERT INTO viewer VALUES (?)", secret);
    });
    return answer(204);
  }

  start(id) {
    const row = this.one("SELECT data FROM chunks WHERE id = ? AND n = 0", id);
    return row ? answer(200, new Uint8Array(row.data).slice(0, START)) : answer(404);
  }

  get(id) {
    const photo = this.one("SELECT size FROM photos WHERE id = ?", id);
    if (!photo) return answer(404);
    const data = new Uint8Array(photo.size);
    let end = 0;
    for (const row of this.sql.exec("SELECT data FROM chunks WHERE id = ? ORDER BY n", id)) {
      data.set(new Uint8Array(row.data), end);
      end += row.data.byteLength;
    }
    return answer(200, data);
  }

  remove(id) {
    if (this.one("SELECT id FROM photos WHERE id = ?", id)) {
      this.ctx.storage.transactionSync(() => {
        this.drop(id);
        this.sql.exec("INSERT OR IGNORE INTO done VALUES (?, ?)", id, Date.now());
      });
    }
    return answer(204);
  }

  drop(id) {
    this.sql.exec("DELETE FROM chunks WHERE id = ?", id);
    this.sql.exec("DELETE FROM photos WHERE id = ?", id);
  }

  async close() {
    await this.ctx.storage.deleteAlarm();
    await this.ctx.storage.deleteAll();
    this.tables();
    this.sql.exec("INSERT INTO closed VALUES (?)", Date.now());
    return answer(204);
  }

  async alarm() {
    const old = Date.now() - KEEP;
    for (const { id } of this.sql.exec("SELECT id FROM photos WHERE at <= ?", old).toArray()) this.drop(id);
    this.sql.exec("DELETE FROM done WHERE at <= ?", old);
    const { at } = this.one("SELECT MIN(at) AS at FROM (SELECT at FROM photos UNION ALL SELECT at FROM done)");
    if (at !== null) await this.ctx.storage.setAlarm(at + KEEP);
    else if (!this.one("SELECT at FROM closed UNION ALL SELECT 1 FROM viewer")) {
      await this.ctx.storage.deleteAll();
      this.tables();                             // this object may still be in memory and be used again
    }
  }
}
