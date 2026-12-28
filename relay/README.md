# Photo relay

Passes photos from a phone to one office PC. It runs on Cloudflare's free plan. Photos are encrypted on the phone; the key is only in the
QR code and on the PC, so neither Cloudflare nor the owner of the account can open them, unless training copies are switched on (below).
Photos not collected within 7 days are deleted.

## Put it online (once)

You need a free Cloudflare account (no card) and Node on the PC you do this from. In a terminal, in this folder:

1. `npm install`
2. `npx wrangler login` opens the browser. Sign in and press Allow.
3. `npx wrangler deploy`. The first time it asks for a name for your workers.dev address; choose one that does not name the company.
4. It prints an address like `https://photo-relay.your-name.workers.dev`. Open it on a phone: it must say "This phone is not linked to
   an office PC".
5. Type that address into the program's settings on each office PC. The program then shows the QR code for the phones.

After a change in this folder, run step 3 again. Linked phones stay linked.

## Training copies (off unless switched on)

During the test version the maker of the program may get a copy of each photo, to teach the program to read better. The phone page says so. The same way
carries the problem reports and daily counts of the PCs (packflow/reports.py); `collect` puts them into `data/reports`.
Step 3 above switches nothing on, so an office with a Cloudflare account of its own shares nothing. For the maker:

1. Once: `node relay/training.mjs new https://photo-relay.your-name.workers.dev` makes the keys in `data/training_box.json`. Keep a copy of that file.
2. `node relay/training.mjs deploy` instead of step 3. Step 3 alone switches the copies off again.
3. At least every 7 days: `node relay/training.mjs collect` brings the copies to `data/from_phones` and deletes them from the relay.

The phone seals the key of each photo for the maker's key, so Cloudflare still cannot open anything, and a copy opens no other photo. At most
800 copies or 800 MB wait at a time; after that no copies are made, and the photos reach the office PC all the same.

## The master control on the owner's phone

The relay also serves `/control`, a page for the phone of the maker. It shows what the control page on the laptop shows, also when the laptop is off. Link it once: on the laptop, Master control, Phone,
Show the code, and scan it. The code is good for one phone and 30 minutes. The phone then fetches the reports itself and opens them itself: the relay cannot. It can only look, not delete or hand in.
One phone at a time; a new code, or Cut the phone off, ends the access of the phone before at once.

While a phone is linked, `collect` leaves the reports (not the photos) on the relay until their 7 days are over, at most the newest 300. A phone that is not opened for longer than that misses some; a new code
brings everything of the last 60 days. The key that opens reports is then on the phone too. If the phone is lost, cut it off on the laptop.

## If something is wrong

- A phone with the code was lost: make a new code on the PC. The old one stops working, and phones with it are told to scan again.
- "Daily limit reached": it starts again at 00:00 UTC. The Inbox folder still works.

## Which storage, and does it fit the free plan

Checked on 2026-12-22 for 30 PCs, 1,000 photos a day, and a poll every 20 seconds while the program is open, 10 hours a day.

KV does not fit: it allows [1,000 writes a day](https://developers.cloudflare.com/kv/platform/limits/), which 1,000 photos use up before
anything else is written. So each channel is a Durable Object with SQLite.

| Free limit | Allowed | Used |
|---|---|---|
| [Worker requests](https://developers.cloudflare.com/workers/platform/limits/) | 100,000 a day | 30 x 10 h x 180 = 54,000 polls + 1,000 x 3 for photos = 57,000 |
| [Durable Object requests](https://developers.cloudflare.com/durable-objects/platform/pricing/) | 100,000 a day | the same 57,000 + about 1,000 alarms |
| Rows written | 100,000 a day | about 20 for each photo = 20,000 |
| Rows read | 5 million a day | about 20 for each poll = 1.1 million |
| Duration | 13,000 GB-s a day | 58,000 x 0.05 s (assumed) x 0.128 GB = 370 |
| [Storage](https://developers.cloudflare.com/durable-objects/platform/limits/) | 5 GB | at most 30 x 150 MB = 4.5 GB, even if no PC collects |

The rows for each photo and poll are careful estimates, not measured on Cloudflare. An idle Durable Object that can hibernate is not
charged for duration, and this one can.

The first limit to be reached is requests: 30 PCs open for about 18 hours a day. If the program stays open day and night, poll every 30
seconds (86,400 polls a day). One photo is at most 4 MB, stored in pieces of 1 MB because a database row has a size limit. A channel holds at
most 150 photos or 150 MB.

## What it does not protect against

Anyone who finds the address can hand in rubbish on channels of their own and use up the free limits. They cannot reach a real channel
without its QR code, nor read or delete a photo.

## Try it on this PC

`npm run dev` starts it locally. `RELAY_WORKER=1` makes `tests/test_relay_client.py` run against it as well.
