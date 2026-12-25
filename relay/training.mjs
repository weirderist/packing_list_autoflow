// Training copies of phone photos, for the owner of the relay. Phones seal them so that only the private key on this PC opens them.
//   node relay/training.mjs new ADDRESS   once: makes the keys, in data/training_box.json (private, never in git)
//   node relay/training.mjs deploy        puts the relay online with training copies switched on
//   node relay/training.mjs collect       brings the copies to data/from_phones, the problem reports of the PCs (packflow/reports.py) to data/reports, and
//                                         deletes them from the relay
// Without the variables that "deploy" sets, a relay makes no copies: an office that uses its own Cloudflare account shares nothing.
import { spawnSync } from "node:child_process";
import { createHash, randomBytes, webcrypto } from "node:crypto";
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url)), DATA = process.env.TRAINING_DATA || join(HERE, "../data");
const BOX = join(DATA, "training_box.json"), PHOTOS = join(DATA, "from_phones"), REPORTS = join(DATA, "reports");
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

async function collect() {
  const box = read(), privateKey = await subtle.importKey("pkcs8", Buffer.from(box.private, "base64"), RSA, false, ["decrypt"]);
  const ask = async (method, path = "") => {
    const answer = await fetch(`${box.relay}/v1/photos${path}`, { method, headers: { "X-Pickup-Secret": box.secret }, redirect: "error" });
    if (!answer.ok) throw new Error(`The relay answered ${answer.status}`);
    return Buffer.from(await answer.arrayBuffer());
  };
  mkdirSync(PHOTOS, { recursive: true });
  mkdirSync(REPORTS, { recursive: true });
  let saved = 0, reports = 0, bad = 0;
  for (const { id, at } of JSON.parse(await ask("GET")).photos) {
    if (!/^[0-9a-f]{32}$/.test(id)) throw new Error("The relay answered with something strange");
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
    await ask("DELETE", "/" + id);
    report ? reports++ : saved++;
  }
  console.log(`${saved} photos saved in ${PHOTOS}, ${reports} reports in ${REPORTS}` + (bad ? `, ${bad} could not be opened` : ""));
}

const [, script, command, address] = process.argv;
if (script && fileURLToPath(import.meta.url) === script) {
  const work = { new: () => make(address), deploy, collect }[command];
  if (work) await work(); else console.log("node relay/training.mjs new ADDRESS | deploy | collect");
}
