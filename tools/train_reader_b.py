"""Trains the second recogniser. Runs in data/work/train-venv: python -m tools.train_reader_b [STEPS] [15m] FOLD ...
FOLD is `public` (first step, NIST digits and letters only), a held-out group from tools.train_reader.FOLDS, or `final` (all sheets, the
model for users). `predict FOLD ...` reads the held-out sheets, `compare` sets A and B side by side from saved predictions only.

A fold sees nothing of its held-out sheets. Made-up lines are pieces of real lines (one to five signs) put together anew, with numbers that do
NOT obey the page's arithmetic: a net with memory would otherwise learn that 1x31 is followed by 31, and correct what is written."""
from __future__ import annotations

import gzip
import pickle
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from packflow.reader.recognise import ALPHABET
from packflow.reader.recognise_b import DIGIT, HEIGHT, LIMIT, SCALE, STEP, RecogniserB, level, shrink, strokes
from tools.label_lines import load_labels, sheet_lines

WORK = Path("data/work/folds_b")
OF_A = Path("data/work/folds")
MODEL = Path("packflow/reader/models/reader_b.onnx")
EMNIST = Path("data/work/emnist/gzip.zip")
CODE = {c: i + 1 for i, c in enumerate(ALPHABET)}
rng = np.random.default_rng(20)
pick = lambda things: things[int(rng.integers(len(things)))]


def all_crops() -> dict[str, list[tuple[str, np.ndarray]]]:
    """Per sheet the (kind, crop) of every line. Kept on disk, and found again when the code that cuts the lines changes."""
    code = [Path("packflow/reader") / n for n in ("lines.py", "prepare.py")]
    stamp = [p.read_text(encoding="utf-8") for p in code]
    file = WORK / "crops.pkl"
    if file.exists():
        old, crops = pickle.loads(file.read_bytes())
        if old == stamp:
            return crops
    crops = {s: [(x.kind, x.crop) for x in sheet_lines(s)] for s in load_labels()}
    WORK.mkdir(parents=True, exist_ok=True)
    file.write_bytes(pickle.dumps((stamp, crops)))
    return crops


# ---- the net -------------------------------------------------------------------------------------------------------

def make_net():
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            def conv(a, b, k=3, s=1, p=1):
                return nn.Sequential(nn.Conv2d(a, b, k, s, p, bias=False), nn.BatchNorm2d(b), nn.LeakyReLU(0.1, inplace=True))
            self.front = nn.Sequential(conv(2, 20, 5, STEP, 2), conv(20, 40, 3, (2, 1)), conv(40, 64, 3, (2, 1)), conv(64, 64), nn.Dropout2d(0.1),
                                       conv(64, 128, (6, 1), 1, 0), nn.Dropout2d(0.1))
            # LSTM, not GRU: torch trains it four times faster on a processor.
            self.first = nn.LSTM(128, 96, batch_first=True, bidirectional=True)
            self.second = nn.LSTM(192, 96, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(0.25)
            self.out = nn.Linear(192, len(ALPHABET) + 1)

        def forward(self, x):
            x = self.front(x).squeeze(2).transpose(1, 2)
            x = self.drop(self.first(x)[0])
            return self.out(self.drop(self.second(x)[0]))       # batch, steps, classes
    return Net()


def export(net, file: Path) -> None:
    import torch

    class Shares(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x).softmax(2)
    net.eval()
    torch.onnx.export(Shares(), torch.zeros(1, 2, HEIGHT, 640), str(file), input_names=["line"], output_names=["prob"],
                      dynamic_axes={"line": {3: "w"}, "prob": {1: "t"}}, opset_version=17, dynamo=False)


# ---- made-up lines -------------------------------------------------------------------------------------------------

def any_line() -> str:
    """Looks like a carton line, but every number is drawn on its own: only the ink can tell what it is."""
    r = random.Random(int(rng.integers(1 << 30)))
    if r.random() < 0.25:
        from tools.train_reader import random_heading
        return random_heading(r)
    number = lambda *sizes: "".join(r.choice("0123456789") for _ in range(r.choice(sizes)))
    kind = r.random()
    if kind < 0.12:
        return r.choice(["", "", "TOTAL = ", "TOTAL=", "TOTAL "]) + number(2, 3, 3, 4)
    if kind < 0.24:
        return r.choice(["ORDER NO:", "ORD NO:", "ART NO:", "A NO:", "STYLE NO:", ""]) + number(5, 6, 9, 9)
    if kind < 0.30:
        word = lambda n: "".join(r.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(n))
        return f"{word(1)}{number(2)}{r.choice('SAW')}{number(2)}-{word(3)}-{word(r.randint(3, 6))}-{number(3)}"
    carton = r.choice([number(1, 2, 3)] * 3 + [f"{number(1, 2)} TO {number(2)}", f"{number(2)}T{number(2)}", f"{number(1, 2)}-{number(2)}",
                                               f"{number(1, 2)},{number(2)}"])
    size = r.choice([number(2), number(2), f"{number(2)}/{number(2)}", f"{number(2)}/{number(2)}", '"', '"'])
    def weight():
        part = r.choice([number(1) + "00"] * 5 + [number(3), number(1), number(2)])
        return number(1, 1, 2) + ("" if r.random() < 0.1 else ".") + part
    a, b, c = (r.choice("---=") for _ in range(3))
    return f"{carton}{r.choice('-- ')}{size}{a}{number(1, 1, 1, 2)}x{number(1, 2, 2)}{b}{number(1, 2, 2, 3)}{c}{weight()}{r.choice('  -=')}{weight()}"


class Pieces:
    """Runs of one to five signs cut from level lines, per hand."""

    def __init__(self):
        self.of: dict[str, dict[str, list[np.ndarray]]] = {}

    def add(self, hand: str, text: str, image: np.ndarray) -> None:
        self.of.setdefault(hand, {}).setdefault(text, []).append(image)

    def compose(self, text: str) -> np.ndarray | None:
        hands = list(self.of)
        mine = self.of[pick(hands)]
        out, i = [np.zeros((HEIGHT, 4), np.float32)], 0
        tight = rng.random() < 0.35
        while i < len(text):
            if text[i] == " ":
                out.append(np.zeros((HEIGHT, int(rng.integers(8, 40))), np.float32))
                i += 1
                continue
            n = next((n for n in range(int(rng.integers(1, 6)), 0, -1) if text[i:i + n] in mine), 0)
            source = mine
            if not n or rng.random() < 0.04:
                n = 1
                have = [h for h in hands if text[i] in self.of[h]]
                if not have:
                    return None
                source = self.of[pick(have)]
            part = pick(source[text[i:i + n]])
            shift = int(rng.integers(-2, 3))
            if shift:
                part = cv2.warpAffine(part, np.float32([[1, 0, 0], [0, 1, shift]]), (part.shape[1], HEIGHT))
            out += [part * rng.uniform(0.75, 1.1), np.zeros((HEIGHT, int(rng.integers(0, 3 if tight else 7))), np.float32)]
            i += n
        line = np.concatenate(out, 1)
        return np.minimum(line, 1) if line.shape[1] < LIMIT else None


def public_pieces() -> Pieces:
    """Digits (the large NIST digits set) and capitals, thinned to a pen's width, and signs drawn with a shaky pen."""
    out = Pieces()
    with zipfile.ZipFile(EMNIST) as z:
        raw = lambda name: gzip.decompress(z.read(f"gzip/emnist-{name}-ubyte.gz"))
        for part, count in (("digits", 40000), ("balanced", 60000)):
            x = np.frombuffer(raw(f"{part}-train-images-idx3"), np.uint8, offset=16).reshape(-1, 28, 28)
            y = np.frombuffer(raw(f"{part}-train-labels-idx1"), np.uint8, offset=8)
            for n, i in enumerate(rng.choice(len(x), count, replace=False)):
                if part == "balanced" and not 10 <= y[i] < 36:          # its digits are in the other set, small letters are not needed
                    continue
                img = np.pad(x[i].T, 2)
                img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                deep = cv2.distanceTransform((img > 110).astype(np.uint8), cv2.DIST_L2, 5)
                img = (deep > rng.uniform(0.4, 0.85) * np.percentile(deep[deep > 0], 90)).astype(np.uint8)     # as if with a finer pen
                if img.sum() < 60:
                    continue
                ys, xs = np.flatnonzero(img.any(1)), np.flatnonzero(img.any(0))
                img = img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32)
                h = int(rng.integers(20, 28))
                w = max(3, round(img.shape[1] * h / img.shape[0] * rng.uniform(0.7, 1.05)))
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                strip = np.zeros((HEIGHT, w), np.float32)
                top = (HEIGHT - h) // 2
                strip[top:top + h] = np.clip(img * 1.4, 0, 1)
                out.add(f"p{n % 60}", str(y[i]) if part == "digits" else chr(55 + y[i]), strip)
    for n in range(9000):
        c = '-/x=.,"():1-=x."1'[n % 17]
        out.add(f"p{n % 60}", c, drawn_sign(c))
    return out


def drawn_sign(c: str) -> np.ndarray:
    """One sign as a few curved strokes on a sheet three times as large, then shrunk."""
    m, big = HEIGHT / 2, np.zeros((HEIGHT * 3, 150), np.uint8)
    pen = int(rng.integers(3, 8))
    u = rng.uniform
    def stroke(*points):
        p = np.array(points, float) + rng.normal(0, 0.8, (len(points), 2))
        t = np.linspace(0, 1, 12)[:, None]
        if len(p) == 2:
            p = np.array([p[0], p.mean(0) + rng.normal(0, 0.8, 2), p[1]])
        curve = (1 - t) ** 2 * p[0] + 2 * t * (1 - t) * p[1] + t ** 2 * p[2]
        cv2.polylines(big, [np.round((curve + [6, 0]) * 3).astype(np.int32)], False, 255, pen, cv2.LINE_AA)
    if c == "-":
        w, style = u(8, 26), rng.random()
        stroke((0, m), (w, m + u(-2, 2)))
        if style < 0.6:                                         # an arrow: its head is a hook, or a bow like a bracket
            if style < 0.4:
                stroke((0, m + 5), (w, m + 5))
            gap = u(-3, 4)
            stroke((w + gap, m - u(4, 9)), (w + gap + u(5, 11), m + 2), (w + gap - u(0, 5), m + u(8, 13)))
    elif c == "=":
        w, d = u(8, 22), u(4, 8)
        stroke((0, m - d / 2), (w, m - d / 2)); stroke((0, m + d / 2), (w, m + d / 2))
    elif c == "/":
        stroke((u(3, 11), m - u(12, 18)), (0, m + u(12, 18)))
    elif c == "1":
        stroke((u(-1, 4), m - u(9, 14)), (0, m + u(9, 14)))
    elif c == "x":
        r = u(5, 9)
        stroke((0, m - r), (2 * r, m + r)); stroke((2 * r, m - r), (0, m + r))
    elif c == '"':
        h, d = u(4, 8), u(4, 9)
        stroke((1, m - h), (0, m + h)); stroke((d + 1, m - h), (d, m + h))
    elif c in "()":
        r, bow = u(9, 14), u(3, 7) * (1 if c == ")" else -1)
        stroke((4, m - r), (4 + 2 * bow, m), (4, m + r))
    else:
        low = m + u(0, 11)
        stroke((0, low), (u(-2, 0) if c == "," else u(0, 1.5), low + (u(3, 7) if c == "," else u(0, 1.5))))
        if c == ":":
            stroke((0, m - u(4, 9)), (1, m - u(3, 8)))
    small = cv2.resize(big, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    used = np.flatnonzero((small > 0.1).any(0))
    return small[:, used[0]:used[-1] + 1] if len(used) else small[:, :3]


def cut(net, lines: list) -> Pieces:
    """Pieces from the training lines. The net itself says where each sign lies; lines it does not follow surely are left alone."""
    import torch
    out = Pieces()
    net.eval()
    for sheet, ink, text in lines:
        flat = level(ink)
        with torch.no_grad():
            logp = net(torch.from_numpy(strokes(flat)[None])).log_softmax(2)[0].numpy()
        found = places(logp, [CODE[c] for c in text])
        if found is None:
            continue
        ink_in = flat.sum(0)
        cuts = [0]
        for (_, a), (b, _) in zip(found, found[1:]):            # the emptiest column between two signs
            a, b = a * STEP, max(b * STEP + 1, a * STEP + 1)
            cuts.append(a + int(np.argmin(ink_in[a:b] + 0.01 * np.abs(np.arange(a, b) - (a + b) / 2))))
        cuts.append(flat.shape[1])
        for i in range(len(text)):
            for n in range(1, 6):
                piece = text[i:i + n]
                if len(piece) < n or " " in (piece[0], piece[-1]):
                    continue
                a, b = cuts[i], cuts[i + n]
                used = np.flatnonzero(ink_in[a:b] > 0.3)
                if len(used) and used[-1] - used[0] < 60 * n:
                    out.add(sheet, piece, flat[:, a + used[0]:a + used[-1] + 1].copy())
    net.train()
    return out


def places(logp: np.ndarray, code: list[int]) -> list[tuple[int, int]] | None:
    """First and last step of every sign on the best path that spells the text; None when that path is unlikely."""
    s = np.zeros(2 * len(code) + 1, int)
    s[1::2] = code
    score, back = np.full(len(s), -1e9), np.zeros((len(logp), len(s)), int)
    score[:2] = logp[0, s[:2]]
    skip = np.r_[False, False, (s[2:] != 0) & (s[2:] != s[:-2])]
    for t in range(1, len(logp)):
        options = np.stack([score, np.r_[-1e9, score[:-1]], np.where(skip, np.r_[-1e9, -1e9, score[:-2]], -1e9)])
        back[t] = options.argmax(0)
        score = options.max(0) + logp[t, s]
    j = len(s) - 1 if score[-1] > score[-2] else len(s) - 2
    if score[j] < -1.0 * len(code):
        return None
    path = [j]
    for t in range(len(logp) - 1, 0, -1):
        j -= back[t, j]
        path.append(j)
    path = np.array(path[::-1])
    return [(int(np.flatnonzero(path == k)[0]), int(np.flatnonzero(path == k)[-1])) for k in range(1, len(s), 2)]


# ---- another hand, pen and phone -----------------------------------------------------------------------------------

def smooth_noise(w: int, every: float, size: float) -> np.ndarray:
    return cv2.resize(rng.normal(0, size, (1, max(3, int(w / every) + 2))).astype(np.float32), (w, 1), interpolation=cv2.INTER_CUBIC)[0]


def distort(ink: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """The whole line rewritten: signs grow wider and narrower, lean and climb differently along the line, the pen and the photo change."""
    h, w = ink.shape
    stretch = np.exp(rng.normal(0, 0.12) + smooth_noise(w, rng.uniform(15, 60), 0.13))
    place = np.cumsum(np.clip(stretch, 0.6, 1.6))               # where each column goes
    W = int(min(LIMIT, place[-1] + 8))
    x = np.interp(np.arange(W), place, np.arange(w), right=w + 50).astype(np.float32)
    H = h + 8
    tall = np.exp(rng.normal(0, 0.08) + smooth_noise(W, 40, 0.06))
    lean = rng.normal(0, 0.15) + smooth_noise(W, 50, 0.07)
    climb = rng.normal(0, 0.012) * (np.arange(W) - W / 2) + smooth_noise(W, 45, 1.2)
    y = (np.arange(H, dtype=np.float32) - H / 2)[:, None]
    mx = (x[None] + lean[None] * y).astype(np.float32)
    my = ((y - climb[None]) / tall[None] + h / 2).astype(np.float32)
    img = cv2.remap(ink, mx, my, cv2.INTER_LINEAR)
    if rng.random() < 0.6:                                      # a thicker or thinner pen: blur, then move the edge
        soft = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.1))
        edge = rng.uniform(0.12, 0.32)
        img = np.clip((soft - edge) / (0.75 - edge) + 0.3, 0, 1) * (soft > edge * 0.7)
    if rng.random() < 0.25:                                     # a photo from farther away
        f = rng.uniform(0.5, 0.85)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:                                      # a pen that runs dry in places
        # never quite gone: the net must not learn to guess
        fade = np.clip(1 + smooth_noise(W, rng.uniform(8, 50), 0.35), 0.5, 1.1)
        img = img * fade[None]
    if rng.random() < 0.35:                                     # the ruled line took a stroke along, or left pieces
        row = H // 2 + int(rng.integers(5, 17))
        for _ in range(int(rng.integers(1, 7))):
            a, n = int(rng.integers(0, W)), int(rng.integers(6, 60))
            if rng.random() < 0.5:
                img[row:row + int(rng.integers(1, 3)), a:a + n] *= rng.uniform(0, 0.5)
            else:
                img[row:row + 1, a:a + n] = np.maximum(img[row:row + 1, a:a + n], rng.uniform(0.15, 0.6))
    if others and rng.random() < 0.2:                           # ends of strokes from the line above or below, at the edge of the crop
        other = pick(others)
        n, a = min(W, other.shape[1]), int(rng.integers(3, 8))
        if rng.random() < 0.5:
            img[:a, :n] = np.maximum(img[:a, :n], other[-a:, :n][::1])
        else:
            img[-a:, :n] = np.maximum(img[-a:, :n], other[:a, :n])
    for _ in range(int(rng.integers(0, 4)) if rng.random() < 0.3 else 0):       # specks and small ticks
        a, b = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.line(img, (a, b), (a + int(rng.integers(-3, 4)), b + int(rng.integers(-4, 5))), float(rng.uniform(0.3, 0.9)), 1, cv2.LINE_AA)
    return np.clip(img + rng.normal(0, rng.uniform(0, 0.05), img.shape), 0, 1).astype(np.float32)


# ---- training ------------------------------------------------------------------------------------------------------

def train(fold: str, steps: int, minutes: float = 15) -> None:
    """Ends after so many steps or minutes, whichever comes first; the learning rate follows whichever is nearer its end."""
    import torch
    from torch import nn
    from tools.train_reader import FOLDS
    torch.set_num_threads(4)
    torch.set_flush_denormal(True)                              # numbers next to zero make a processor crawl
    cv2.setNumThreads(1)
    torch.manual_seed(77)
    public = fold == "public"
    WORK.mkdir(parents=True, exist_ok=True)
    log = open(WORK / f"{fold}.txt", "a", encoding="utf-8")
    def say(*a):
        print(*a, file=log, flush=True)
    net = make_net()
    held, lines = set(), []
    if not public:
        net.load_state_dict(torch.load(WORK / "public.pt"))
        held = set(FOLDS[fold])
        crops, labels = all_crops(), load_labels()
        for sheet in labels:
            if sheet not in held:
                lines += [(sheet, shrink(crop), text) for (_, crop), (_, text) in zip(crops[sheet], labels[sheet], strict=True) if text]
    say(fold, "held out:", *sorted(held), "| training lines", len(lines), "| parameters", sum(p.numel() for p in net.parameters()))
    others = [ink for _, ink, _ in lines]
    strangers, own = public_pieces(), None
    rate = 2.5e-3 if public else 1.5e-3
    opt = torch.optim.Adam(net.parameters(), rate, betas=(0.9, 0.98))
    ctc = nn.CTCLoss(zero_infinity=True)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    begin, losses, ready, cuts, done = time.time(), [], [], [1 / 8, 1 / 2], 0.0
    net.train()
    for step in range(1, steps + 1):
        if not public and cuts and done >= cuts[0]:
            cuts.pop(0)
            own = cut(net, lines)
            say("  pieces", sum(len(v) for h in own.of.values() for v in h.values()), "from", len(own.of), "sheets")
        if not ready:                                           # lines of like width go together: less padding to compute
            items = []
            while len(items) < 64:
                r = rng.random()
                if public or r < 0.12:
                    text = any_line()
                    ink = strangers.compose(text)
                elif own is not None and len(own.of) > 3 and r < 0.60:
                    text = any_line()
                    ink = own.compose(text)
                else:
                    _, ink, text = pick(lines)
                if ink is None:
                    continue
                x = strokes(level(distort(ink, others)))
                if x.shape[2] // STEP > len(text) * 1.5:
                    items.append((x, text))
            items.sort(key=lambda i: i[0].shape[2] + rng.normal(0, 40))
            ready = [items[k:k + 16] for k in rng.permutation(4) * 16]
        items = ready.pop()
        w = max(x.shape[2] for x, _ in items)
        batch = np.zeros((len(items), 2, HEIGHT, w), np.float32)
        for k, (x, _) in enumerate(items):
            batch[k, :, :, :x.shape[2]] = x
        target = torch.tensor([CODE[c] for _, t in items for c in t])
        # The padding counts as steps too (all blank): the backward LSTM would otherwise start in another state than at run time.
        out = net(torch.from_numpy(batch)).log_softmax(2).transpose(0, 1)
        loss = ctc(out, target, torch.full((len(items),), out.shape[0]), torch.tensor([len(t) for _, t in items]))
        for g in opt.param_groups:
            g["lr"] = rate * min(1, step / 150) * (0.02 + 0.98 * (1 + np.cos(np.pi * done)) / 2)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.detach()))
        d = min(0.997, step / (step + 15))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                average[k] = average[k] * d + v * (1 - d) if v.is_floating_point() else v.clone()
        if step % 100 == 0:
            say(f"  step {step} loss {np.mean(losses[-100:]):.3f} {time.time() - begin:.0f} s")
        done = max(step / steps, (time.time() - begin) / (60 * minutes))
        if done >= 1:
            break
    say("  steps", step)
    net.load_state_dict(average)
    torch.save(average, WORK / f"{fold}.pt")
    MODEL.parent.mkdir(exist_ok=True)
    export(net, MODEL if fold == "final" else WORK / f"{fold}.onnx")
    say("  done", f"{time.time() - begin:.0f} s")


# ---- held-out readings ---------------------------------------------------------------------------------------------

def predict(fold: str) -> None:
    """Reads the held-out sheets with the model of that fold and saves it as tools.train_reader does: FOLD.tsv."""
    from tools.train_reader import FOLDS
    model, crops, seconds = RecogniserB(WORK / f"{fold}.onnx"), all_crops(), []
    rows = ["# sheet\tindex\tkind\ttext\tconfidence per character"]
    for sheet in FOLDS[fold]:
        start = time.perf_counter()
        read = [model.read(crop) for _, crop in crops[sheet]]
        seconds.append(time.perf_counter() - start)
        for i, ((kind, _), t) in enumerate(zip(crops[sheet], read)):
            rows.append(f"{sheet}\t{i}\t{kind}\t{t.text}\t{' '.join(f'{c:.4f}' for c in t.confidence)}")
    (WORK / f"{fold}.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    with open(WORK / f"{fold}.txt", "a", encoding="utf-8") as log:
        print(f"  read {len(seconds)} sheets, {np.mean(seconds):.2f} s per sheet, slowest {max(seconds):.2f} s", file=log)


Read = "list[tuple[str, str, tuple[float, ...]]]"               # one sheet: kind, text, confidence of every line


def saved(file: Path) -> dict[str, Read]:
    out: dict[str, Read] = {}
    for row in file.read_text(encoding="utf-8").splitlines():
        if not row.startswith("#"):
            sheet, index, kind, text, sure = row.split("\t")
            assert int(index) == len(out.setdefault(sheet, []))
            out[sheet].append((kind, text, tuple(float(c) for c in sure.split())))
            assert len(text) == len(out[sheet][-1][2])
    return out


def digits(text: str, sure: tuple[float, ...]) -> tuple[str, tuple[float, ...]]:
    keep = [(t, c) for t, c in zip(text, sure) if t.isdigit()]
    return "".join(t for t, _ in keep), tuple(c for _, c in keep)


def against(truth: str, read: str, sure: tuple[float, ...]) -> list[tuple[str, float]]:
    """What was read at each digit of the truth, and before it: 2n + 1 places, "" for nothing. A missing digit is as sure as its neighbours."""
    n, m = len(truth), len(read)
    cost = np.zeros((n + 1, m + 1), int)
    cost[:, 0], cost[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (truth[i - 1] != read[j - 1]), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    out, i, j = [("", 1.0)] * (2 * n + 1), n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (truth[i - 1] != read[j - 1]):
            i, j = i - 1, j - 1
            out[2 * i + 1] = (read[j], sure[j])
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
            out[2 * i + 1] = ("", min([1.0, *sure[max(0, j - 1):j + 1]]))
        else:
            j -= 1
            text, low = out[2 * i]
            out[2 * i] = (read[j] + text, min(low, sure[j]))
    return out


def passes(sheet, k: int, text: str) -> bool:
    """Would the page still pass the checks when only line k is read wrong, as `text`? False too when the values come out right all the same."""
    from copy import deepcopy
    from packflow.checks import check
    from packflow.reader.parse import parse_line
    row, way = parse_line(text, sheet.rows[k - 1].size if k else "", sheet.rows[k].first)
    old = sheet.rows[k]
    if way and row.gross < row.net:
        row.gross, row.net = row.net, row.gross
    values = lambda r: (r.first, r.last, r.size, r.cartons, r.pieces, r.total, r.gross, r.net)
    if values(row) == values(old):
        return False
    page = deepcopy(sheet)
    page.rows[k] = row
    before = {(p.code, p.row) for p in check(sheet)}                # the writer's own slips
    return not {(p.code, p.row) for p in check(page)} - before


def compare() -> None:
    """A and B on lines neither has seen. Numbers only, no values from the sheets."""
    from packflow.checks import check
    from packflow.reader.join import join
    from packflow.reader.parse import Written, parse
    from tools.measure_reader import distance
    from tools.train_reader import FOLDS
    from tools.truth import load as load_truth
    labels, truth = load_labels(), load_truth()
    limits = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
    values = lambda s: [(r.first, r.last, r.size, r.cartons, r.pieces, r.total, r.gross, r.net) for r in s.rows]
    for group in ("sheets", "writer"):
        folds = [f for f in FOLDS if f.startswith(group)]
        total = {}
        def add(who, right, all_digits, whole, lines):
            total[who] = [x + y for x, y in zip(total.get(who, [0] * 4), (right, all_digits, whole, lines))]
        both = []                                                   # sheet, row, truth, A, B as (digits, confidence), text of A
        pages = {}
        print(f"=== {group} folds: digits right, carton lines fully right")
        for fold in folds:
            row = [f"  {fold:8}"]
            read = {}
            for who, folder in (("A", OF_A), ("B", WORK)):
                file = folder / f"{fold}.tsv"
                if not file.exists():
                    row.append(f"{who} missing".ljust(28))
                    continue
                read[who] = saved(file)
                assert set(read[who]) == set(FOLDS[fold])
                pairs = [(digits(t, (1.0,) * len(t))[0], digits(x[1], x[2])[0]) for s in read[who]
                         for (kind, t), x in zip(labels[s], read[who][s], strict=True) if kind == "carton"]
                n = sum(len(t) for t, _ in pairs)
                right, whole = n - sum(distance(t, r) for t, r in pairs), sum(t == r for t, r in pairs)
                add(who, right, n, whole, len(pairs))
                row.append(f"{who} {right / n:6.2%}  {whole:3} of {len(pairs):3}".ljust(28))
            print("  ".join(row))
            if len(read) < 2:
                continue
            for s in FOLDS[fold]:
                k = 0
                for (kind, t), a, b in zip(labels[s], read["A"][s], read["B"][s], strict=True):
                    if kind == "carton":
                        both.append((s, k, digits(t, (1.0,) * len(t))[0], digits(*a[1:]), digits(*b[1:]), a, b))
                        k += 1
                pages[s] = [parse([Written(*x) for x in read[who][s]]) for who in "AB"]
        for who, (right, n, whole, lines) in total.items():
            print(f"  {who} together: {right / n:.2%} of {n} digits, {whole} of {lines} lines ({whole / lines:.1%})")
        if not both:
            print("  nothing to compare yet")
            continue
        errors = {"A": 0, "B": 0}
        for _, _, t, a, b, _, _ in both:
            errors["A"] += t != a[0]
            errors["B"] += t != b[0]
        print(f"  on the {len(both)} lines both have read: A wrong {errors['A']}, B wrong {errors['B']}, "
              f"both wrong {sum(t != a[0] and t != b[0] for _, _, t, a, b, _, _ in both)}")
        print("  limit | lines agreed | agreed, right | AGREED, WRONG (pass the checks) | digits agreed |"
              " DIGITS AGREED, WRONG | sheets accepted (wrong)")
        for limit in limits:
            agreed = [x for x in both if x[3][0] == x[4][0] and min((1.0, *x[3][1], *x[4][1])) >= limit]
            wrong = [x for x in agreed if x[2] != x[3][0]]
            through = sum(any(passes(truth[s], k, text[1]) for text in (a, b)) for s, k, _, _, _, a, b in wrong)
            same = bad = 0
            for _, _, t, a, b, _, _ in both:
                for i, (x, y) in enumerate(zip(against(t, *a), against(t, *b))):
                    if x[0] == y[0] and min(x[1], y[1]) >= limit:
                        want = t[i // 2] if i % 2 else ""
                        same += i % 2 and x[0] == want
                        bad += x[0] != want
            accepted = false = 0
            for s, two in pages.items():
                sheet = join(two, limit)
                if not check(sheet):
                    accepted += 1
                    false += (values(sheet), sheet.order, sheet.total) != (values(truth[s]), truth[s].order, truth[s].total)
            print(f"  {limit:5.2f} | {len(agreed):12} | {len(agreed) - len(wrong):13} | {len(wrong):13} ({through:2})".ljust(70)
                  + f"| {same + bad:13} | {bad:20} | {accepted:3} of {len(pages)} ({false})")


if __name__ == "__main__":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)       # below normal: other work goes first
    count, minutes, mode = 2500, 15.0, "train"
    for arg in sys.argv[1:]:
        if arg.isdigit():
            count = int(arg)
        elif re.fullmatch(r"\d+m", arg):
            minutes = float(arg[:-1])
        elif arg in ("train", "predict"):
            mode = arg
        elif arg == "compare":
            compare()
        else:
            if mode == "train":
                train(arg, count, minutes)
            if arg not in ("public", "final"):
                predict(arg)
