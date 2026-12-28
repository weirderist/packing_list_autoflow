// Training copies of phone photos, for the owner of the relay. Phones seal them so that only the private key on this PC opens them.
//   node relay/training.mjs new ADDRESS   once: makes the keys, in data/training_box.json (private, never in git)
//   node relay/training.mjs deploy        puts the relay online with training copies switched on
//   node relay/training.mjs collect       brings the copies to data/from_phones, the problem reports of the PCs (packflow/reports.py) to data/reports, and
//                                         deletes them from the relay. When a phone may look at the master control (below), the reports stay there for their 7 days
//   node relay/training.mjs phone         links one phone to the master control (relay/src/control.html): prints the address for its QR code. On the input: {"seen": [], "files": []},
//                                         the names of the reports that it gets at once. A phone that was linked before is cut off
//   node relay/training.mjs phone-done    the address for the QR code stops working; a phone that has used it stays linked
//   node relay/training.mjs phone-off     no phone may look any more
// Without the variables that "deploy" sets, a relay makes no copies: an office that uses its own Cloudflare account shares nothing.
import { spawnSync } from "node:child_process";
import { createHash, randomBytes, webcrypto } from "node:crypto";
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url)), DATA = process.env.TRAINING_DATA || join(HERE, "../data");
const BOX = join(DATA, "training_box.json"), PHOTOS = join(DATA, "from_phones"), REPORTS = join(DATA, "reports"), PHONE = join(DATA, "control_phone.json");
const STAY = 300, STAY_BYTES = 200e6, PART = 3.5e6, USABLE = 30 * 60e3;         // reports that stay on the relay for the phone; bytes of one part for it; how long the QR code is good
const RSA = { name: "RSA-OAEP", hash: "SHA-256" }, { subtle } = webcrypto;
const read = () => JSON.parse(readFileSync(BOX, "utf8"));
const channel = (secret) => createHash("sha256").update(Buffer.from(secret, "hex")).digest("base64url");

async function make(address) {
  if (existsSync(BOX)) throw new Error(`${BOX} is there already. Without it no copy can be opened, so it is never written over.`);
  const pair = await subtle.generateKey({ ...RSA, modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]) }, true, ["encrypt", "decrypt"]);
  const text = async (kind, key) => Buffer.from(await subtle.exportKey(kind, key)).toString("base64");
  writeFileSync(BOX, JSON.stringify({ relay: new URL(address).origin, secret: randomBytes(32).toString("hex"),
    public: await text("spki", pair.publicKey), private: await text("pkcs8", pair.privateKey) }, null, 1), { flag: "wx" });
  console.log("The keys are made. Keep a copy of data/training_box.json.");
}

export const variables = () => { const box = read(); return ["--var", `TRAINING_KEY:${box.public}`, "--var", `TRAINING_BOX:${channel(box.secret)}`]; };

function deploy() {
  const wrangler = join(HERE, "node_modules/wrangler/bin/wrangler.js");
  process.exitCode = spawnSync(process.execPath, [wrangler, "deploy", "--config", join(HERE, "wrangler.jsonc"), ...variables()], { stdio: "inherit", cwd: HERE }).status;
}

export async function open(privateKey, id, data) {
  const inside = Buffer.from(await subtle.decrypt(RSA, privateKey, data.subarray(0, 256)));      // the photo's own key, then its channel
  const key = await subtle.importKey("raw", inside.subarray(0, 32), "AES-GCM", false, ["decrypt"]);
  const additionalData = Buffer.from(`2/${inside.subarray(32).toString("ascii")}/${id}`);
  const photo = await subtle.decrypt({ name: "AES-GCM", iv: data.subarray(256, 268), additionalData }, key, data.subarray(268));
  return { photo: Buffer.from(photo), office: createHash("sha256").update(inside.subarray(32)).digest("hex").slice(0, 6) };
}

const asker = (relay, secret) => async (method, path = "photos", body) => {
  const answer = await fetch(`${relay}/v1/${path}`, { method, body, headers: { "X-Pickup-Secret": secret }, redirect: "error" });
  if (!answer.ok) throw new Error(`The relay answered ${answer.status}`);
  return Buffer.from(await answer.arrayBuffer());
};

/** Everything that the phone needs waits on a channel of its own, sealed with a key that is only in the QR code. The phone closes the channel when it has it. */
async function phone() {
  const box = read(), { seen, files } = JSON.parse(readFileSync(0, "utf8")), pair = randomBytes(32), here = channel(pair.toString("hex")), secret = randomBytes(32).toString("hex");
  await phoneDone();
  const key = await subtle.importKey("raw", createHash("sha256").update("master control ").update(pair).digest(), "AES-GCM", false, ["encrypt"]), parts = [[]], until = Date.now() + USABLE;
  for (const name of files) {
    const data = readFileSync(join(REPORTS, name));
    if (data.length > PART) continue;
    if (parts.at(-1).reduce((sum, f) => sum + f.data.length, data.length) > PART) parts.push([]);
    parts.at(-1).push({ name, data });
  }
  const link = { channel: channel(box.secret), secret, private: box.private, until };
  for (const [n, some] of parts.entries()) {
    const about = Buffer.from(JSON.stringify({ parts: parts.length, files: some.map((f) => ({ name: f.name, size: f.data.length })), ...(n ? {} : { link, seen }) })), size = Buffer.alloc(4), iv = randomBytes(12);
    size.writeUInt32BE(about.length);
    const id = randomBytes(16).toString("hex"), sealed = await subtle.encrypt({ name: "AES-GCM", iv, additionalData: Buffer.from(`control/${here}/${id}`) }, key, Buffer.concat([size, about, ...some.map((f) => f.data)]));
    const answer = await fetch(`${box.relay}/v1/${here}/${id}`, { method: "PUT", body: Buffer.concat([iv, Buffer.from(sealed)]), redirect: "error" });
    if (!answer.ok) throw new Error(`The relay answered ${answer.status}`);
  }
  await asker(box.relay, box.secret)("PUT", "viewer", channel(secret));                       // last: until everything is there the old phone still works
  writeFileSync(PHONE, JSON.stringify({ at: new Date().toISOString(), pair: pair.toString("hex") }));
  console.log(JSON.stringify({ link: `${box.relay}/control#${pair.toString("base64url")}`, until }));
}

async function phoneDone() {
  if (!existsSync(PHONE)) return;
  const kept = JSON.parse(readFileSync(PHONE, "utf8"));
  if (!kept.pair) return;
  try { await asker(read().relay, kept.pair)("DELETE"); } catch (error) { if (!/ 410$/.test(error.message)) throw error; }          // 410: the phone has closed it
  writeFileSync(PHONE, JSON.stringify({ at: kept.at }));
}

async function phoneOff() {
  const box = read();
  await phoneDone();
  await asker(box.relay, box.secret)("DELETE", "viewer");
  rmSync(PHONE, { force: true });
}

async function collect() {
  const box = read(), privateKey = await subtle.importKey("pkcs8", Buffer.from(box.private, "base64"), RSA, false, ["decrypt"]);
  const relay = asker(box.relay, box.secret), ask = (method, path = "") => relay(method, "photos" + path);
  mkdirSync(PHOTOS, { recursive: true });
  mkdirSync(REPORTS, { recursive: true });
  let saved = 0, reports = 0, bad = 0;
  const stay = [], have = new Set(readdirSync(REPORTS).map((name) => name.match(/_([0-9a-f]{32})\.zip$/)?.[1]));
  for (const { id, at, size } of JSON.parse(await ask("GET")).photos) {
    if (!/^[0-9a-f]{32}$/.test(id)) throw new Error("The relay answered with something strange");
    if (have.has(id)) { stay.push({ id, size }); continue; }
    let copy;
    try { copy = await open(privateKey, id, await ask("GET", "/" + id)); } catch (error) {
      if (/relay|fetch/i.test(error.message)) throw error;
      bad++;                                       // rubbish or damaged; it goes away by itself after 7 days
      continue;
    }
    const report = copy.photo.subarray(0, 2).toString("latin1") === "PK", folder = report ? REPORTS : PHOTOS;        // a zip file
    const name = `${new Date(at).toISOString().slice(0, 16).replace(/[T:]/g, "-")}_${copy.office}_${id}.${report ? "zip" : "jpg"}`, part = join(folder, name + ".part");
    writeFileSync(part, copy.photo);
    const file = openSync(part, "r+"); fsyncSync(file); closeSync(file);
    renameSync(part, join(folder, name));
    if (report) stay.push({ id, size }); else await ask("DELETE", "/" + id);
    report ? reports++ : saved++;
  }
  let bytes = 0;                                   // they are here now. The phone still needs the newest ones
  for (const [n, { id, size }] of stay.reverse().entries()) if (!existsSync(PHONE) || n >= STAY || (bytes += size) > STAY_BYTES) await ask("DELETE", "/" + id);
  console.log(`${saved} photos saved in ${PHOTOS}, ${reports} reports in ${REPORTS}` + (bad ? `, ${bad} could not be opened` : ""));
}

const [, script, command, address] = process.argv;
if (script && fileURLToPath(import.meta.url) === script) {
  const work = { new: () => make(address), deploy, collect, phone, "phone-done": phoneDone, "phone-off": phoneOff }[command];
  if (work) await work(); else console.log("node relay/training.mjs new ADDRESS | deploy | collect | phone | phone-done | phone-off");
}
