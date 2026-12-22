"""Measures the photo reader on the private samples. Prints numbers only, no values from the sheets.
`python -m tools.measure_reader` does everything; add a, b, c or d for one part (upright, lines, ready-made recogniser, our own
recognisers on sheets they never saw, from the predictions that training left in data/work/folds and folds_b)."""
from __future__ import annotations

import ctypes
import re
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

from packflow.reader.lines import find_lines
from packflow.reader.prepare import PhotoError, judge, load, straighten
from tools.truth import KEY, LINE, load as load_truth

PHOTOS = KEY.parent / "photos"
MODELS = Path("data/models")
TURNED = {"s00": 270}       # degrees clockwise that make the sample upright; all others are upright already


def peak_memory_mb() -> float:
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "pagefile", "peak_pagefile")]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.peak / 2 ** 20


class Recogniser:
    """A PaddleOCR text line model (CTC) run with onnxruntime alone."""

    def __init__(self, folder: Path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(folder / "inference.onnx"), options, providers=["CPUExecutionProvider"])
        text = (folder / "inference.yml").read_text(encoding="utf-8").split("character_dict:")[1]
        chars = []
        for line in text.splitlines()[1:]:
            m = re.match(r"\s*- (.+)$", line)
            if not m:
                break
            c = m.group(1)
            chars.append(c[1:-1].replace("''", "'") if len(c) > 2 and c[0] == c[-1] == "'" else c)
        self.chars = [""] + chars + [" "]

    def log_probs(self, crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape
        img = cv2.resize(crop, (max(48, round(w * 48 / h)), 48), interpolation=cv2.INTER_AREA)
        x = np.repeat((img.astype(np.float32) / 127.5 - 1)[None, None], 3, axis=1)
        return np.log(self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0] + 1e-9)

    def read(self, crop: np.ndarray) -> str:
        best = self.log_probs(crop).argmax(1)
        return "".join(self.chars[c] for i, c in enumerate(best) if c and (i == 0 or c != best[i - 1]) and c < len(self.chars))


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def written_digits() -> dict[str, list[tuple[str, str]]]:
    """Per sheet and line: the digits as written, with the size a ditto mark stands for, and without it."""
    out: dict[str, list[tuple[str, str]]] = {}
    for line in KEY.read_text(encoding="utf-8").splitlines():
        if line.startswith("="):
            rows = out[line[1:].split("|")[0].strip()] = []
        elif m := LINE.match(line):
            a, b, size, n, p, t, w1, w2, _ = m.groups()
            ditto = size == '"'
            above = above if ditto else size
            only = lambda *parts: re.sub(r"\D", "", "".join(x or "" for x in parts))
            rows.append((only(a, b, above, n, p, t, w1, w2), only(a, b, "" if ditto else size, n, p, t, w1, w2)))
    return out


def upright(photos: dict[str, np.ndarray]) -> None:
    print("(a) upright direction")
    for extra in (0, 90, 180, 270):
        wrong = []
        for name, img in photos.items():
            turned = np.ascontiguousarray(np.rot90(img, -extra // 90))
            try:
                if straighten(turned).turned != (TURNED.get(name, 0) - extra) % 360:
                    wrong.append(name)
            except PhotoError:
                wrong.append(name)
        print(f"  sample turned by {extra:3}: {len(photos) - len(wrong)} of {len(photos)} right", *wrong)


def carton_lines(photos: dict[str, np.ndarray], show: bool) -> dict[str, list[np.ndarray]]:
    truth = load_truth()
    crops, seconds, refused = {}, [], []
    for name, img in photos.items():
        start = time.perf_counter()
        page = straighten(img)
        if reason := judge(page):
            refused.append(f"{name}: {reason}")
        lines = find_lines(page)
        seconds.append(time.perf_counter() - start)
        crops[name] = [x.crop for x in lines if x.kind == "carton"]
    if show:
        print("(b) carton lines found")
        differ = [f"{n} (found {len(crops[n])}, truth {len(truth[n].rows)})" for n in truth if len(crops[n]) != len(truth[n].rows)]
        print(f"  {len(truth) - len(differ)} of {len(truth)} sheets have the right number", *differ)
        print(f"  judge() accepts {len(truth) - len(refused)} of {len(truth)}", *refused)
        print(f"  straighten + judge + find lines: {np.mean(seconds):.2f} s per sheet, slowest {max(seconds):.2f} s")
        print(f"  peak memory {peak_memory_mb():.0f} MB (all photos are held in memory)")
    return crops


def recognise(crops: dict[str, list[np.ndarray]]) -> None:
    digits = written_digits()
    for folder in sorted(p for p in MODELS.glob("*rec_onnx") if (p / "inference.onnx").exists()):
        model = Recogniser(folder)
        print(f"(c) {folder.name}: digits right on the carton lines")
        print("  sheet  all    without ditto sizes  lines fully right  seconds")
        sums, whole, spent = np.zeros(4), [0, 0], []
        for name in crops:
            start = time.perf_counter()
            read = [re.sub(r"\D", "", model.read(c)) for c in crops[name]]
            spent.append(time.perf_counter() - start)
            read += [""] * (len(digits[name]) - len(read))
            pairs = list(zip(digits[name], read))
            part = np.array([sum(distance(t[0], r) for t, r in pairs), sum(len(t[0]) for t, _ in pairs),
                             sum(distance(t[1], r) for t, r in pairs), sum(len(t[1]) for t, _ in pairs)])
            right = sum(t[1] == r for t, r in pairs)
            sums, whole = sums + part, [whole[0] + right, whole[1] + len(pairs)]
            print(f"  {name}   {1 - part[0] / part[1]:6.1%}  {1 - part[2] / part[3]:6.1%}  {right:10} of {len(pairs):2}  {spent[-1]:12.2f}")
        print(f"  all   {1 - sums[0] / sums[1]:6.1%}  {1 - sums[2] / sums[3]:6.1%}  {whole[0]:9} of {whole[1]}  {np.mean(spent):12.2f} mean, {max(spent):.2f} slowest")
        print(f"  peak memory of the process {peak_memory_mb():.0f} MB")


def digits_with_confidence(text: str, confidence: list[float]) -> list[tuple[str, float]]:
    return [(c, p) for c, p in zip(text, confidence) if c.isdigit()]


def misread(truth: str, read: list[tuple[str, float]]) -> tuple[list[float], int]:
    """Confidence of each wrong or extra digit, and how many digits are missing, by the cheapest alignment."""
    n, m = len(truth), len(read)
    cost = np.zeros((n + 1, m + 1), int)
    cost[:, 0], cost[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j] + 1, cost[i, j - 1] + 1, cost[i - 1, j - 1] + (truth[i - 1] != read[j - 1][0]))
    wrong, missing, i, j = [], 0, n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (truth[i - 1] != read[j - 1][0]):
            if truth[i - 1] != read[j - 1][0]:
                wrong.append(read[j - 1][1])
            i, j = i - 1, j - 1
        elif j and cost[i, j] == cost[i, j - 1] + 1:
            wrong.append(read[j - 1][1])
            j -= 1
        else:
            missing, i = missing + 1, i - 1
    return wrong, missing


def unseen(folder: Path) -> None:
    """Our own recogniser, only on sheets held out of its training. A line counts as right when all its digits are."""
    from tools.label_lines import load_labels
    labels = load_labels()
    for scheme in ("sheets", "writer"):
        files = sorted(folder.glob(f"{scheme}?.tsv"))
        if not files:
            continue
        print(f"(d) {folder.name}: held out by {scheme.rstrip('s')} ({', '.join(f.stem for f in files)})")
        print("  fold      digits right  carton lines right  order numbers  totals   sheets fully right")
        wrong, missing, lines, total = [], 0, [], np.zeros(10, int)
        for file in files:
            part, whole = np.zeros(10, int), {}
            for row in file.read_text(encoding="utf-8").splitlines()[1:]:
                sheet, index, kind, text, sure = row.split("\t")
                as_written = labels[sheet][int(index)][1]
                order = kind == "header" and as_written.startswith("ORD")
                if kind == "header" and not order:
                    continue
                truth = re.sub(r"\D", "", as_written)
                read = digits_with_confidence(text, [float(c) for c in sure.split()])
                w, m = misread(truth, read)
                right = not w and not m
                whole[sheet] = whole.get(sheet, True) and right
                k = {"carton": 2, "header": 4, "total": 6}[kind]
                part[k:k + 2] += right, 1
                if kind == "carton":
                    part[:2] += len(truth) - min(len(truth), len(w) + m), len(truth)
                wrong, missing = wrong + w, missing + m
                lines.append((right, min((c for _, c in read), default=0.0)))
            part[8:] = sum(whole.values()), len(whole)
            total += part
            show(file.stem, part)
        show("all", total)
        print(f"  {len(wrong)} digits wrong or extra, {missing} missed out")
        for limit in (0.5, 0.8, 0.9, 0.95, 0.98, 0.99):
            sure = [r for r, c in lines if c >= limit]
            print(f"  limit {limit:4}: {sum(c >= limit for c in wrong):3} wrong digits pass; of {len(lines)} lines {len(sure)} pass, "
                  f"{sure.count(False)} of them wrong")


def show(name: str, n: np.ndarray) -> None:
    print(f"  {name:8} {n[0] / max(1, n[1]):8.1%}  {n[2]:10} of {n[3]:3} {n[4]:8} of {n[5]:2} {n[6]:5} of {n[7]:2} {n[8]:10} of {n[9]:2}")


def main() -> None:
    parts = set(sys.argv[1:]) or set("abcd")
    if "d" in parts:
        for folder in (Path("data/work/folds"), Path("data/work/folds_b")):
            unseen(folder)
    if not parts & set("abc"):
        return
    photos = {p.stem: load(p) for p in sorted(PHOTOS.glob("s*.jpg"))}
    if "a" in parts:
        upright(photos)
    if parts & set("bc"):
        crops = carton_lines(photos, "b" in parts)
    if "c" in parts:
        recognise(crops)


if __name__ == "__main__":
    main()
