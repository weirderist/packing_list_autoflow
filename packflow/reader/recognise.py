"""Our own recogniser for one handwritten line (a small network run with onnxruntime)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/x=.,"(): '       # class 0 is "nothing here", then these in order
HEIGHT = 56             # of the network input
SCALE = 0.6             # crops are shrunk by this, never stretched to a height, so a digit always has its natural size
TALL = 96               # crop rows used at most
LIMIT = 1120            # widest input


class Later(Sequence):
    """`count` numbers that are only worked out when somebody asks for them."""

    def __init__(self, count: int, work: Callable[[], Sequence[float]]):
        self.count, self.work, self.made = count, work, None

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i):
        if self.made is None:
            self.made, self.work = self.work(), None
        return self.made[i]


@dataclass
class Text:
    text: str
    confidence: Sequence[float]     # per character, 0..1


def network_input(crop: np.ndarray) -> np.ndarray:
    """Gray crop (dark on white) -> HEIGHT x width floats, ink = 1, padded to a multiple of 8."""
    h, w = crop.shape
    if h > TALL and w > 4 * h:      # scraps of the lines above or below: keep the rows with the most ink, so the digits stay large
        ink = np.concatenate([[0], np.cumsum((255.0 - crop).sum(1))])
        top = int((ink[TALL:] - ink[:-TALL]).argmax())
        crop, h = crop[top:top + TALL], TALL
    s = min(SCALE, HEIGHT / h, LIMIT / w)
    small = cv2.resize(crop, (max(8, round(w * s)), max(4, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = small.shape
    out = np.zeros((HEIGHT, (w + 8 + 7) // 8 * 8), np.float32)
    top = (HEIGHT - h) // 2
    out[top:top + h, 4:4 + w] = 1 - small.astype(np.float32) / 255
    return out


def decode(prob: np.ndarray) -> Text:
    """Best character at each step, repeats joined. A character is as sure as its best step; an extra character that was nearly
    read beside it lowers it too."""
    best = prob.argmax(1)
    text: list[str] = []
    sure: list[float] = []
    place: list[int] = []
    last = 0
    for t, c in enumerate(best):
        p = float(prob[t, c])
        if c and c != last:
            text.append(ALPHABET[c - 1])
            sure.append(p)
            place.append(t)
        elif c:
            sure[-1] = max(sure[-1], p)
        last = c
    if text:
        for t in np.flatnonzero(best == 0):
            c = int(prob[t, 1:].argmax())
            i = int(np.abs(np.array(place) - t).argmin())
            near = {text[j] for j in (i - 1, i, i + 1) if 0 <= j < len(text)}
            if ALPHABET[c] not in near:         # a neighbour fading out is no doubt
                sure[i] = min(sure[i], 1 - float(prob[t, c + 1]))
    return Text("".join(text), sure)


class Recogniser:
    def __init__(self, model: Path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")        # the other threads have work to do
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    @staticmethod
    def prepare(crop: np.ndarray) -> np.ndarray:
        """What the network gets to see. Never for two lines at the same time: OpenCV divides such work among the processors, and does not when it is busy with
        another picture, and then the last digits are different."""
        return network_input(crop)[None, None]

    def run(self, ready: np.ndarray) -> np.ndarray:
        """Steps x (1 + ALPHABET), for what prepare() gives. Several threads may do this at the same time."""
        return self.session.run(None, {"line": ready})[0][0]

    def probabilities(self, crop: np.ndarray) -> np.ndarray:
        return self.run(self.prepare(crop))

    def read(self, crop: np.ndarray) -> Text:
        return decode(self.probabilities(crop))

    @staticmethod
    def text(table: np.ndarray) -> Text:
        return decode(table)


MODELS = Path(__file__).with_name("models")


class Reader:
    """One recogniser with two trainings: one for the lines with numbers and, when it is there, one for the heading."""

    def __init__(self, kind: type, lines: Path):
        heading = lines.with_name(f"{lines.stem}_heading.onnx")
        self.lines = kind(lines)
        self.heading = kind(heading) if heading.exists() else self.lines

    def look(self, crop: np.ndarray, kind: str = "carton", ready: np.ndarray | None = None) -> tuple[np.ndarray, Text]:
        """The table of probabilities, and the most probable text. `ready`: what prepare() of its recogniser made of the crop, when that is done already."""
        one = self.heading if kind in ("header", "note") else self.lines
        table = one.probabilities(crop) if ready is None else one.run(ready)
        return table, one.text(table)

    def read(self, crop: np.ndarray, kind: str = "carton") -> Text:
        return self.look(crop, kind)[1]


def load_recognisers(folder: Path = MODELS) -> list[Reader]:
    """The independent readers that must agree: ours (A) and, when its model is there, the second one (B). Then a bigger pair of the same two kinds,
    when it is there: it looks only at what is still unclear."""
    out = [Reader(Recogniser, folder / "reader_a.onnx")]
    if (folder / "reader_b.onnx").exists():
        from .recognise_b import RecogniserB
        out.append(Reader(RecogniserB, folder / "reader_b.onnx"))
        if (folder / "reader_a2.onnx").exists() and (folder / "reader_b2.onnx").exists():
            out += [Reader(Recogniser, folder / "reader_a2.onnx"), Reader(RecogniserB, folder / "reader_b2.onnx")]
    return out


_own: list[Reader] | None = None


def own_readers(folder: Path = MODELS) -> list[Reader]:
    """Two more independent readers, A and B, that have learned nothing but the boxes of our own printed table (forms.OURS). Loaded with the first such table. Empty when they
    are not there: then it is a form like all others."""
    global _own
    if _own is None:
        files = [folder / "reader_a_table.onnx", folder / "reader_b_table.onnx"]
        if all(file.exists() for file in files):
            from .recognise_b import RecogniserB
            _own = [Reader(kind, file) for kind, file in zip((Recogniser, RecogniserB), files)]
        else:
            _own = []
    return _own
