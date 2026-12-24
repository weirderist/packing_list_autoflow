"""Decoding of the line recogniser. All values are made up."""
from __future__ import annotations

import numpy as np

from packflow.reader.recognise import ALPHABET, HEIGHT, decode, network_input


def steps(*best: tuple[str, float]) -> np.ndarray:
    """One row per step: the character ("" = nothing) and its share; the rest goes to nothing."""
    prob = np.zeros((len(best), len(ALPHABET) + 1))
    for t, (c, p) in enumerate(best):
        prob[t, ALPHABET.index(c) + 1 if c else 0] = p
        prob[t, 0] += 1 - p if c else 0
    return prob


def test_repeats_join_and_a_gap_separates():
    got = decode(steps(("4", .9), ("4", .8), ("", 1), ("4", .7), ("-", .95)))
    assert got.text == "44-"
    assert got.confidence == [.9, .7, .95]


def test_a_nearly_read_extra_character_is_a_doubt():
    prob = steps(("1", .99), ("", 1), ("", 1), ("0", .99))
    prob[1, 0], prob[1, ALPHABET.index("7") + 1] = .6, .4
    got = decode(prob)
    assert got.text == "10"
    assert min(got.confidence) < .7


def test_empty_line():
    assert decode(steps(("", 1), ("", 1))).text == ""


def test_network_input_has_a_fixed_height_and_a_whole_number_of_steps():
    crop = np.full((70, 500), 255, np.uint8)
    crop[20:50, 100:104] = 0
    x = network_input(crop)
    assert x.shape[0] == HEIGHT and x.shape[1] % 8 == 0
    assert x.max() > .9 and x.min() == 0
