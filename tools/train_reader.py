"""Trains our line recogniser. Runs in its own environment: data/work/train-venv/Scripts/python -m tools.train_reader FOLD ...
FOLD is `public` (first step, MNIST/EMNIST only), a held-out group from FOLDS, or `final` (all sheets, the model for users).
Each fold sees nothing of its held-out sheets: not the lines, not the cut-out signs, not the alignment. Results: data/work/folds."""
from __future__ import annotations

import gzip
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from packflow.reader.recognise import ALPHABET, HEIGHT, LIMIT, MODELS, Recogniser, decode, network_input
from tools.label_lines import load_labels, sheet_lines

WORK = Path("data/work/folds")
EMNIST = Path("data/work/emnist/gzip.zip")
SHEETS = [f"s{i:02}" for i in range(31)]
# Three hands, told apart by eye: A writes arrows, B dashes and =, C capitals such as "STYLE!".
WRITERS = {"C": ["s10", "s11", "s22"], "B": ["s01", "s02", "s03", "s16", "s17", "s18", "s20", "s23", "s28", "s29", "s30"]}
WRITERS["A"] = [s for s in SHEETS if s not in WRITERS["B"] + WRITERS["C"]]
FOLDS = {f"sheets{k}": SHEETS[k::5] for k in range(5)} | {f"writer{w}": s for w, s in WRITERS.items()} | {"final": []}
MINUTES = {"public": 60, "sheets0": 20, "writerB": 20, "final": 30}      # longest training time; 30 for the others
CODE = {c: i + 1 for i, c in enumerate(ALPHABET)}
rng = np.random.default_rng(1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def conv(a, b, k=3, s=1, p=1):
            return nn.Sequential(nn.Conv2d(a, b, k, s, p, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.eyes = nn.Sequential(conv(1, 24, s=2), conv(24, 48, s=2), conv(48, 48), conv(48, 88, s=(2, 1)), conv(88, 88),
                                  nn.Dropout2d(0.1), conv(88, 160, (7, 3), 1, (0, 1)))
        def along(d):
            return nn.Sequential(nn.Conv1d(160, 160, 3, padding=d, dilation=d, bias=False), nn.BatchNorm1d(160), nn.ReLU(inplace=True), nn.Dropout(0.15))
        self.along = nn.ModuleList(along(d) for d in (1, 2, 1, 2))
        self.out = nn.Conv1d(160, len(ALPHABET) + 1, 1)

    def forward(self, x):
        x = self.eyes(x).squeeze(2)
        for block in self.along:
            x = x + block(x)
        return self.out(x).transpose(1, 2)          # batch, steps, classes


class Export(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).softmax(2)


# ---- made-up lines -------------------------------------------------------------------------------------------------

def random_heading(r: random.Random) -> str:
    """A line above or below the table, as in docs/packing-list-format.html and in the ways people write it anyway. Every number and name is made up."""
    word = lambda n: "".join(r.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(n))
    number = lambda n: "".join(r.choice("0123456789") for _ in range(n))
    colon = r.choice([":", ":", ": ", " : ", "-", " - ", " ", "=", ""])
    one_box = lambda: r.choice(["x", "x", " x "]).join(str(r.choice([20, 25, 30, 35, 40, 40, 45, 50, 55, 60])) for _ in range(3))
    box = lambda: one_box() + r.choice(["", "", "", " CM"])
    colours = ("RED BLUE NAVY BLACK WHITE GREY GREEN PINK ECRU BEIGE BROWN LILAC ROSE YELLOW ORANGE MELANGE PRINTED STRIPE DARK LIGHT CREAM OLIVE KHAKI MINT MAROON SKY "
               "PURPLE PEACH SAND STONE OFF WINE AQUA CORAL MUSTARD CHECK DOTS").split()
    colour = lambda: r.choice(["-", " ", "/"]).join(r.choices(colours, k=r.choice([1, 1, 2, 2, 3])))
    style = lambda: f"{r.choice(['', '', '', 'S-'])}{word(1)}{number(2)}{r.choice('SSSAW')}{number(2)}-{word(r.choice([2, 3]))}-{word(r.randint(3, 7))}-{number(3)}"
    date = lambda: r.choice("-/.").join([f"{r.randint(1, 31):02}", f"{r.randint(1, 12):02}", r.choice(["26", "27", "2026", "2027"])])
    labels = lambda *words: r.choice(words) + colon
    return r.choice([
        lambda: labels("BOX", "BOX", "BOX", "BOX SIZE", "CARTON", "CTN SIZE", "BOX NO") + box() + (r.choice([", ", " , ", " / ", " - ", " "]) + box() if r.random() < 0.7 else ""),
        lambda: labels("SHIP", "SHIP", "SHIP", "SHIP MODE", "SHIPMENT", "MODE", "SHIP BY") + r.choice(["SEA", "AIR", "SEA", "AIR", "BY SEA", "BY AIR"]),
        lambda: r.choice(["SEA", "AIR", "BY SEA", "BY AIR", "SEA SHIPMENT", "AIR SHIPMENT"]),
        lambda: r.choice(["TOTAL", "TOTAL", "TOTAL", "TTL", "TOTAL PCS", "TOTAL PIECES", "GRAND TOTAL", ""]) + r.choice([" = ", "-", " ", ":", "="]) + str(r.randint(20, 4999)) + r.choice(["", "", "", " PCS", "PCS"]),
        lambda: r.choice(["CORRECTIONS", "CORRECTIONS", "CORRECTION", "CORRECTED"]) + r.choice(["", "", ":", " -"]),
        lambda: labels("COLOUR", "COLOUR", "COLOUR", "COLOR", "COL", "CLR") + colour(),
        colour,
        lambda: labels("STYLE NO", "STYLE NO", "STYLE", "STYLE NAME", "ST NO", "STYLE.NO") + style(),
        style,
        lambda: labels("ORDER NO", "ORDER NO", "ORD NO", "ORDER", "ORD.NO", "O.NO", "ORDER NUMBER") + r.choice([number(9), number(9), "13" + number(7), "14" + number(7), "61" + number(7)]),
        lambda: r.choice(["13", "14", "61"]) + number(7),
        lambda: labels("AR NO", "AR NO", "AR.NO", "A NO", "ART NO", "ART", "ARTICLE NO", "A.NO") + number(6),
        lambda: r.choice(["PACKING LIST", "DATE" + colon + date(), date(), f"PAGE {r.randint(1, 4)}", "CARTON NO SIZE PCS TOTAL", "GROSS NET", "NAME" + colon + word(5)])])().strip(" -:=")


def random_line() -> str:
    """The text of a line as the writers build it, with made-up numbers."""
    r = random.Random(int(rng.integers(1 << 30)))
    if r.random() < 0.25:
        return random_heading(r)
    kind = r.random()
    if kind < 0.08:
        return r.choice(["", "", "TOTAL = ", "TOTAL=", "TOTAL "]) + str(r.randint(100, 4999))
    if kind < 0.18:
        return r.choice(["ORD NO:", "ORDER NO:", "ORDER:", "A NO:", "AR.NO:", "ART:", "STYLE:"]) + r.choice(["", "13", "14", "61"]) + str(r.randint(100000, 9999999))
    arrows = r.random() < 0.55
    a, n = r.randint(1, 130), 1 if r.random() < 0.5 else r.randint(2, 17)
    b = a + n - 1
    cartons = str(a) if n == 1 else f"{a} TO {b}" if arrows and r.random() < 0.8 else f"{a}T{b}" if arrows else f"{a}{r.choice('--,')}{b}"
    size = r.choice([str(r.randrange(34, 60, 2)), "{0}/{1}".format(*(lambda s: (s, s + 2))(r.randrange(34, 66, 2))),
                     "{0}/{1}".format(*(lambda s: (s, s + 1))(r.randrange(16, 28))), '"', '"'])
    pieces = r.randint(1, 75)
    p, t = str(pieces), str(pieces * n)
    if pieces < 10 and r.random() < 0.3:
        p, t = p.zfill(2), t.zfill(2)
    net = r.randint(12, 120) / 10
    pair = [net, net + r.choice([1, 1, 0.7])]
    if arrows or r.random() < 0.7:                              # gross first, as docs/packing-list-format.html asks for
        pair.reverse()
    dot = "" if r.random() < 0.08 else "."
    form = r.choice(["{:.3f}"] * 8 + ["{:.2f}", "{:.1f}"])
    w = [form.format(v).replace(".", dot if r.random() < 0.9 else ".") for v in pair]
    if arrows:
        return f"{cartons}-{size}-{n}x{p}-{t}{r.choice(['-', '-', '-', ' '])}{w[0]} {w[1]}"
    e = r.choice("==-")
    return f"{cartons}-{size}-{n}x{p}{e}{t}{r.choice('==-')}{w[0]}-{w[1]}"


def piece(text: str) -> str:
    """Often only a part of the line: shorter pictures train faster and stop the net from learning the order of the values."""
    n = int(rng.integers(6, 22))
    if rng.random() < 0.2 or len(text) <= n:
        return text
    a = int(rng.integers(0, len(text) - n + 1))
    return text[a:a + n].strip()


class Bank:
    """Cut-out characters, as upright strips of the network input height, grouped by where they came from."""

    def __init__(self):
        self.of: dict[str, dict[str, list[np.ndarray]]] = {}

    def add(self, source: str, char: str, strip: np.ndarray) -> None:
        self.of.setdefault(source, {}).setdefault(char, []).append(strip)

    def compose(self, text: str) -> np.ndarray | None:
        """The text in one hand, borrowing signs that hand lacks from another."""
        names = list(self.of)
        mine = names[int(rng.integers(len(names)))]
        out = []
        tight = rng.random() < 0.3
        for c in text:
            if c == " ":
                out.append(np.zeros((HEIGHT, int(rng.integers(8, 45))), np.float32))
                continue
            pool = self.of[mine].get(c)
            if not pool or rng.random() < 0.05:
                have = [n for n in names if c in self.of[n]]
                if not have:
                    return None
                pool = self.of[have[int(rng.integers(len(have)))]][c]
            strip = pool[int(rng.integers(len(pool)))]
            if rng.random() < 0.5:
                strip = cv2.resize(strip, (max(2, round(strip.shape[1] * rng.uniform(0.85, 1.2))), HEIGHT))
            out.append(np.roll(strip, int(rng.integers(-2, 3)), 0))
            gap = int(rng.integers(0, 2 if tight else 7)) + (int(rng.integers(0, 16)) if c in '-="' else 0)
            out.append(np.zeros((HEIGHT, gap), np.float32))
        line = np.concatenate(out, 1)
        return line if line.shape[1] <= LIMIT else None


def public_bank() -> Bank:
    """MNIST-style digits and letters from NIST's EMNIST files, and signs drawn as crooked strokes."""
    bank = Bank()
    with zipfile.ZipFile(EMNIST) as z:
        def read(name):
            raw = gzip.decompress(z.read(f"gzip/{name}"))
            return raw
        for part, count in (("mnist", 24000), ("letters", 24000)):
            x = np.frombuffer(read(f"emnist-{part}-train-images-idx3-ubyte.gz"), np.uint8, offset=16).reshape(-1, 28, 28)
            y = np.frombuffer(read(f"emnist-{part}-train-labels-idx1-ubyte.gz"), np.uint8, offset=8)
            for i in rng.choice(len(x), count, replace=False):
                img = x[i].T                                    # the files are stored on their side
                ys, xs = np.flatnonzero(img.max(1) > 40), np.flatnonzero(img.max(0) > 40)
                img = img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32) / 255
                h = int(rng.integers(19, 29))
                w = max(3, round(img.shape[1] * h / img.shape[0]))
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                if rng.random() < 0.8:
                    img = cv2.erode(img, np.ones((2, 2), np.uint8))     # these files have thicker strokes than a pen
                strip = np.zeros((HEIGHT, w), np.float32)
                top = (HEIGHT - h) // 2 + int(rng.integers(-3, 4))
                strip[top:top + h] = img
                c = chr(48 + y[i]) if part == "mnist" else chr(64 + y[i])
                bank.add("hand%d" % (i % 40), c, strip)
    for i in range(6000):
        c = '-/x=.,"(): -=x"'.replace(" ", "")[i % 14]
        w = {"-": 22, "=": 18, "/": 12, "x": 17, ".": 5, ",": 6, '"': 12, "(": 8, ")": 8, ":": 5}[c] + int(rng.integers(-3, 6))
        w = max(4, w)
        s = np.zeros((HEIGHT, w), np.uint8)
        j = lambda v, d=2: int(v + rng.integers(-d, d + 1))
        line = lambda x0, y0, x1, y1: cv2.line(s, (j(x0, 1), j(y0)), (j(x1, 1), j(y1)), 255, int(rng.integers(1, 3)), cv2.LINE_AA)
        if c == "-":
            style = rng.random()
            if style < 0.5:                                     # an arrow: one or two dashes and a hook
                line(1, 29, w * 0.6, 29)
                if style < 0.25:
                    line(1, 34, w * 0.6, 34)
                line(w * 0.6, 21, w - 2, 29); line(w - 2, 29, w * 0.55, 39)
            else:
                line(1, 30, w - 2, 30)
        elif c == "=":
            line(1, 27, w - 2, 27); line(1, 34, w - 2, 34)
        elif c == "/":
            line(w - 2, 12, 1, 42)
        elif c == "x":
            line(1, 21, w - 2, 37); line(w - 2, 21, 1, 37)
        elif c in ".,:":
            y = 37 if c != ":" else 24
            line(2, y, 2, y + (6 if c == "," else 1))
            if c == ":":
                line(2, 36, 2, 37)
        elif c == '"':
            line(3, 22, 1, 31); line(w - 3, 22, w - 5, 31)
        else:
            bow = 1 if c == ")" else -1
            line(w / 2 - 2 * bow, 14, w / 2 + 2 * bow, 28); line(w / 2 + 2 * bow, 28, w / 2 - 2 * bow, 42)
        bank.add("hand%d" % (i % 40), c, s.astype(np.float32) / 255)
    return bank


# ---- wear and tear -------------------------------------------------------------------------------------------------

def spoil(line: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """One line as another hand, pen, phone or page would have given it."""
    h, w = line.shape
    sx, sy = rng.uniform(0.78, 1.25), rng.uniform(0.8, 1.15)
    slant, tilt = rng.normal(0, 0.16), rng.normal(0, 0.006)
    W = min(LIMIT, int(w * sx) + 16) // 8 * 8 + 8
    m = np.float32([[sx, -slant * sy, slant * sy * h / 2 + rng.uniform(1, 10)], [tilt, sy, h / 2 * (1 - sy) - tilt * w / 2 + rng.normal(0, 2)]])
    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    inv = cv2.invertAffineTransform(m)
    mx, my = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2], inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
    if rng.random() < 0.7:                                      # wobbly hand
        n = W // 14 + 2
        wave = lambda a: cv2.resize(rng.normal(0, a, (4, n)).astype(np.float32), (W, HEIGHT), interpolation=cv2.INTER_CUBIC)
        mx, my = mx + wave(1.3), my + wave(1.1)
    img = cv2.remap(line, mx, my, cv2.INTER_LINEAR)
    r = rng.random()
    if r < 0.2:
        img = 0.5 * img + 0.5 * cv2.dilate(img, np.ones((2, 2), np.uint8))
    elif r < 0.3:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    elif r < 0.45:
        img = 0.6 * img + 0.4 * cv2.erode(img, np.ones((2, 2), np.uint8))
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.1))
    img = np.clip(img * rng.uniform(0.65, 1.3), 0, 1) ** rng.uniform(0.75, 1.3)
    if rng.random() < 0.4:                                      # pieces of a ruled line, or a line that took strokes with it
        y0 = int(rng.integers(34, 48))
        for _ in range(int(rng.integers(1, 5))):
            a = int(rng.integers(0, W)); b = a + int(rng.integers(8, 90))
            if rng.random() < 0.6:
                img[y0:y0 + int(rng.integers(1, 3)), a:b] = np.maximum(img[y0:y0 + 1, a:b], rng.uniform(0.2, 0.7))
            else:
                img[y0:y0 + int(rng.integers(1, 4)), a:b] *= rng.uniform(0, 0.4)
    if others and rng.random() < 0.15:                          # writing showing through from the back
        back = others[int(rng.integers(len(others)))][:, ::-1]
        n = min(W, back.shape[1])
        img[:, :n] = np.maximum(img[:, :n], back[:, :n] * rng.uniform(0.15, 0.4))
    if others and rng.random() < 0.15:                          # tails of the line above or below
        other = others[int(rng.integers(len(others)))]
        n = min(W, other.shape[1])
        k = int(rng.integers(3, 9))
        ys, _ = np.nonzero(other > 0.5)
        if len(ys):
            if rng.random() < 0.5:
                img[:k, :n] = np.maximum(img[:k, :n], other[ys.max() - k + 1:ys.max() + 1, :n][:k] if ys.max() >= k else 0)
            else:
                img[-k:, :n] = np.maximum(img[-k:, :n], other[ys.min():ys.min() + k, :n] if ys.min() + k <= HEIGHT else 0)
    if rng.random() < 0.5:
        img = img + rng.normal(0, rng.uniform(0.01, 0.06), img.shape)
    if rng.random() < 0.2:                                      # a tick or speck
        a, b = int(rng.integers(0, W)), int(rng.integers(0, 16))
        cv2.line(img, (a, b), (a + int(rng.integers(-5, 6)), b + int(rng.integers(2, 9))), 0.7, 1)
    return np.clip(img, 0, 1).astype(np.float32)


# ---- training ------------------------------------------------------------------------------------------------------

def batch_of(items: list[tuple[np.ndarray, str]]):
    w = max(i.shape[1] for i, _ in items)
    x = np.zeros((len(items), 1, HEIGHT, w), np.float32)
    for k, (i, _) in enumerate(items):
        x[k, 0, :, :i.shape[1]] = i
    y = torch.tensor([CODE[c] for _, t in items for c in t])
    return torch.from_numpy(x), y, torch.tensor([i.shape[1] // 4 for i, _ in items]), torch.tensor([len(t) for _, t in items])


def read_all(net: Net, lines: list[np.ndarray]) -> list[np.ndarray]:
    net.eval()
    with torch.no_grad():
        out = [net(torch.from_numpy(x[None, None])).softmax(2)[0].numpy() for x in lines]
    net.train()
    return out


def cut_out(net: Net, lines: list[tuple[str, np.ndarray, str]]) -> Bank:
    """Characters cut from the training lines the net already reads right, at the emptiest column between two characters."""
    bank = Bank()
    for (sheet, img, text), prob in zip(lines, read_all(net, [x for _, x, _ in lines])):
        if decode(prob).text != text:
            continue
        best = prob.argmax(1)
        at = [t for t in range(len(best)) if best[t] and (t == 0 or best[t] != best[t - 1])]
        end = [next((u for u in range(t, len(best)) if best[u] != best[t]), len(best)) for t in at]
        middle = [int((a + b) / 2 * 4) for a, b in zip(at, end)]
        ink = img.sum(0)
        cuts = [0]
        for a, b in zip(middle, middle[1:]):
            part = ink[a:b + 1]
            low = np.flatnonzero(part <= part.min() + 0.05)
            cuts.append(a + int(low[len(low) // 2]))
        cuts.append(img.shape[1])
        for c, a, b in zip(text, cuts, cuts[1:]):
            used = np.flatnonzero(ink[a:b] > 0.3)
            if c != " " and len(used) and used[-1] - used[0] < 70:
                bank.add(sheet, c, img[:, a + used[0]:a + used[-1] + 1].copy())
    return bank


def train(fold: str, steps: int, start: Path | None, limit: float) -> None:
    torch.set_num_threads(4)
    torch.manual_seed(1)
    random.seed(1)
    public = fold == "public"
    WORK.mkdir(parents=True, exist_ok=True)
    log = open(WORK / f"{fold}.txt", "a", encoding="utf-8")
    def say(*a):
        print(*a, file=log, flush=True)
    net = Net().to(memory_format=torch.channels_last)
    if start:
        net.load_state_dict(torch.load(start))
    held = set() if public else set(FOLDS[fold])
    lines = []
    if not public:
        for sheet, labels in load_labels().items():
            if sheet not in held:
                lines += [(sheet, network_input(x.crop), text) for x, (_, text) in zip(sheet_lines(sheet), labels, strict=True) if text]
    say(fold, "held out:", *sorted(held), "| training lines", len(lines), "| parameters", sum(p.numel() for p in net.parameters()))
    others = [x for _, x, _ in lines]
    pub, own = public_bank(), None
    rate = 3e-3 if public else 1.2e-3
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.02)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    ctc = nn.CTCLoss(zero_infinity=True)
    begin, losses, cuts = time.time(), [], [1 / 6, 1 / 3, 1 / 2, 3 / 4]
    net.train()
    for step in range(1, steps + 1):
        done = max(step / steps, (time.time() - begin) / limit)       # a slow PC gets fewer steps but still the whole plan
        for group in opt.param_groups:
            group["lr"] = rate * (min(1, done / 0.08) if done < 0.08 else 0.5 + 0.5 * np.cos(np.pi * min(1, (done - 0.08) / 0.92)) + 1e-3)
        if not public and cuts and done >= cuts[0]:
            cuts.pop(0)
            own = cut_out(net, lines)
            say("  cut-outs", sum(len(v) for s in own.of.values() for v in s.values()), "from", len(own.of), "sheets")
        items = []
        while len(items) < 16:
            r = rng.random()
            if public or r < 0.10:
                text = piece(random_line())
                img = pub.compose(text)
            elif own is not None and len(own.of) > 3 and r < 0.55:
                text = piece(random_line())
                img = own.compose(text)
            else:
                _, img, text = lines[int(rng.integers(len(lines)))]
            if img is None:
                continue
            img = spoil(img, others)
            if img.shape[1] // 4 > len(text) * 1.3:
                items.append((img, text))
        x, y, nx, ny = batch_of(items)
        loss = ctc(net(x.contiguous(memory_format=torch.channels_last)).log_softmax(2).transpose(0, 1), y, nx, ny)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        losses.append(loss.item())
        with torch.no_grad():
            d = min(0.998, step / (step + 20))
            for k, v in net.state_dict().items():
                average[k] = average[k] * d + v * (1 - d) if v.is_floating_point() else v.clone()
        if step % 200 == 0:
            say(f"  step {step} loss {np.mean(losses[-200:]):.3f} {time.time() - begin:.0f} s")
            torch.save(average, WORK / f"{fold}.pt")
        if done >= 1 and step < steps:
            say(f"  time is up after {step} steps")
            break
    net.load_state_dict(average)
    torch.save(average, WORK / f"{fold}.pt")
    net.eval()
    torch.onnx.export(Export(net), torch.zeros(1, 1, HEIGHT, 640), str(WORK / f"{fold}.onnx"), input_names=["line"], output_names=["prob"],
                      dynamic_axes={"line": {0: "n", 3: "w"}, "prob": {0: "n", 1: "t"}}, opset_version=17, dynamo=False)
    if fold == "final":
        MODELS.mkdir(exist_ok=True)
        shutil.copyfile(WORK / "final.onnx", MODELS / "reader_a.onnx")
    if held:
        save_predictions(fold, sorted(held))
    say("  done", f"{time.time() - begin:.0f} s")


def save_predictions(fold: str, held: list[str]) -> None:
    """What the exported model reads on the sheets it never saw: sheet, line index, kind, text, confidence per character (tabs)."""
    model = Recogniser(WORK / f"{fold}.onnx")
    rows = ["# sheet\tindex\tkind\ttext\tconfidence per character"]
    for sheet in held:
        for i, line in enumerate(sheet_lines(sheet)):
            got = model.read(line.crop)
            rows.append(f"{sheet}\t{i}\t{line.kind}\t{got.text}\t{' '.join(f'{c:.4f}' for c in got.confidence)}")
    (WORK / f"{fold}.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)       # below normal: other work goes first
    steps = 3000
    for arg in sys.argv[1:]:
        if arg.isdigit():
            steps = int(arg)
            continue
        first = WORK / "public.pt"
        train(arg, steps, None if arg == "public" else first, 60 * MINUTES.get(arg, 30))
