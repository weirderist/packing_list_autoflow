"""Measures the photo reader on the private samples. Prints numbers only, no values from the sheets.
`python -m tools.measure_reader` does everything; add a, b or c for one part (upright, lines, ready-made recogniser)."""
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

    def read(self, crop: np.ndarray) -> str:
        h, w = crop.shape
        img = cv2.resize(crop, (max(48, round(w * 48 / h)), 48), interpolation=cv2.INTER_AREA)
        x = np.repeat((img.astype(np.float32) / 127.5 - 1)[None, None], 3, axis=1)
        best = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0].argmax(1)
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


def main() -> None:
    parts = set(sys.argv[1:]) or set("abc")
    photos = {p.stem: load(p) for p in sorted(PHOTOS.glob("s*.jpg"))}
    if "a" in parts:
        upright(photos)
    if parts & set("bc"):
        crops = carton_lines(photos, "b" in parts)
    if "c" in parts:
        recognise(crops)


if __name__ == "__main__":
    main()
