"""Transcript model for Voix. Pure Python + numpy, no Qt, so it can be tested directly.

A transcript is a fixed list of words, each with a time span. Editing only ever
toggles which word indices are deleted. Everything else (the audio that gets cut,
playback skipping, waveform shading, exported text) is derived from that one set,
and undo/redo is a stack of those sets.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

PAD = 0.03        # seconds of audio removed around a deleted word (never past half the gap)
MERGE_GAP = 0.3   # two deleted words closer than this are removed as one run, no sliver left between
FADE_S = 0.004    # short fade at every splice so cuts don't click
SKIP_EPS = 0.01  # a position within this of a cut's end counts as already past it
MIN_CUT = 0.02       # a cut edge can't be dragged closer than this to the other edge
REFINE_RADIUS = 0.15  # how far a word boundary may move to reach a measured speech edge

Span = Tuple[float, float]


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    seg: int = 0  # whisper segment index; a hard paragraph break


@dataclass(frozen=True)
class Paragraph:
    first: int  # inclusive word index
    last: int   # inclusive word index


# ----------------------------------------------------------------- parsing --

def _is_special(raw: str) -> bool:
    s = raw.strip()
    return not s or (s.startswith("[") and s.endswith("]"))


def _words_from_tokens(tokens: list) -> List[Tuple[str, float, float]]:
    """whisper.cpp -ojf emits sub-word BPE tokens. A token that begins with
    whitespace starts a new word; anything else (word pieces, trailing
    punctuation) is glued onto the previous word."""
    out: List[list] = []
    for tok in tokens:
        raw = str(tok.get("text", ""))
        if _is_special(raw):
            continue
        off = tok.get("offsets") or {}
        if off.get("from") is None or off.get("to") is None:
            continue
        s = float(off["from"]) / 1000.0
        e = float(off["to"]) / 1000.0
        if not out or raw[:1].isspace():
            out.append([raw.strip(), s, e])
        else:
            out[-1][0] += raw
            out[-1][2] = e
    return [(t, s, max(e, s)) for t, s, e in out if t]


def _words_from_segment_text(seg: dict) -> List[Tuple[str, float, float]]:
    """Fallback for whisper builds that don't emit tokens: spread the segment's
    words evenly across its time span. Approximate, but better than nothing."""
    words = str(seg.get("text", "")).split()
    if not words:
        return []
    off = seg.get("offsets") or {}
    if off.get("from") is not None and off.get("to") is not None:
        s, e = float(off["from"]) / 1000.0, float(off["to"]) / 1000.0
    elif seg.get("start") is not None and seg.get("end") is not None:
        s, e = float(seg["start"]), float(seg["end"])
    else:
        return []
    step = max(0.0, e - s) / len(words)
    return [(w, s + i * step, s + (i + 1) * step) for i, w in enumerate(words)]


def words_from_whisper_json(j: dict) -> List[Word]:
    segs = j.get("transcription")
    if not isinstance(segs, list):
        segs = j.get("segments") or []
    words: List[Word] = []
    for si, seg in enumerate(segs):
        triples = _words_from_tokens(seg.get("tokens") or []) or _words_from_segment_text(seg)
        words.extend(Word(t, s, e, si) for t, s, e in triples)
    return words


MAX_PARAGRAPH_CHARS = 200  # a whisper segment longer than this is split at its longest silence


def _split_long(words: Sequence[Word], first: int, last: int, out: List[Paragraph]) -> None:
    length = sum(len(words[k].text) + 1 for k in range(first, last + 1))
    if length <= MAX_PARAGRAPH_CHARS or first >= last:
        out.append(Paragraph(first, last))
        return
    cut = max(range(first, last), key=lambda k: words[k + 1].start - words[k].end)
    _split_long(words, first, cut, out)
    _split_long(words, cut + 1, last, out)


def paragraphs_from_words(words: Sequence[Word]) -> List[Paragraph]:
    """One paragraph per whisper segment, which already follows its own phrasing.
    Only a segment that runs past MAX_PARAGRAPH_CHARS gets split, at its longest
    silence, so no paragraph turns into a wall of text. Layout only: it never
    changes which words exist."""
    out: List[Paragraph] = []
    if not words:
        return out
    start = 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i].seg != words[start].seg:
            _split_long(words, start, i - 1, out)
            start = i
    return out


def kept_text(words: Sequence[Word], paragraphs: Sequence[Paragraph], deleted: Set[int]) -> str:
    blocks = []
    for p in paragraphs:
        ws = [words[i].text for i in range(p.first, p.last + 1) if i not in deleted]
        if ws:
            blocks.append(" ".join(ws))
    return "\n\n".join(blocks) + "\n"


# ----------------------------------------------------------------- audio --

def envelope(samples: np.ndarray, sr: int, n_points: int = 8000):
    """Min/max per bucket, for drawing a filled waveform. Works on views (no copy
    of the whole array), so it's cheap even for long recordings."""
    n = len(samples)
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z
    step = max(1, -(-n // n_points))
    full = (n // step) * step
    mins, maxs = [], []
    if full:
        blocks = samples[:full].reshape(-1, step)
        mins.append(blocks.min(axis=1))
        maxs.append(blocks.max(axis=1))
    if full < n:
        tail = samples[full:]
        mins.append(np.array([tail.min()], dtype=np.float32))
        maxs.append(np.array([tail.max()], dtype=np.float32))
    mn = np.concatenate(mins)
    mx = np.concatenate(maxs)
    t = (np.arange(len(mn)) * step + step / 2) / sr
    return t, mn, mx


def render_kept(samples: np.ndarray, sr: int, spans: Iterable[Span]) -> np.ndarray:
    """Concatenate the kept spans, with a tiny fade at each splice."""
    fade = int(sr * FADE_S)
    pieces = []
    for a, b in spans:
        i0 = max(0, int(a * sr))
        i1 = min(len(samples), int(round(b * sr)))
        if i1 <= i0:
            continue
        p = np.array(samples[i0:i1], dtype=np.float32, copy=True)
        if fade > 0 and len(p) > 2 * fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            p[:fade] *= ramp
            p[-fade:] *= ramp[::-1]
        pieces.append(p)
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pieces)


def _nearest(times: np.ndarray, t: float, radius: float, default: float) -> float:
    if times.size == 0:
        return default
    i = int(np.searchsorted(times, t))
    cands = [times[j] for j in (i - 1, i) if 0 <= j < times.size]
    best = min(cands, key=lambda c: abs(c - t))
    return float(best) if abs(best - t) <= radius else default


def refine_word_times(words: Sequence[Word], samples: np.ndarray, sr: int,
                      radius: float = REFINE_RADIUS) -> List[Word]:
    """Snap each word's start to the nearest measured speech onset and its end to the
    nearest offset, using a 10 ms energy envelope. whisper's timestamps jitter by
    tens of milliseconds per word; this moves them onto the actual speech. A boundary
    with no clear edge within the radius keeps whisper's time."""
    if not words or len(samples) == 0:
        return list(words)
    fr = max(1, int(sr * 0.01))
    n = len(samples) // fr
    if n < 4:
        return list(words)
    rms = np.sqrt((samples[: n * fr].reshape(n, fr).astype(np.float64) ** 2).mean(axis=1))
    db = 20 * np.log10(rms + 1e-6)
    lo, hi = float(np.percentile(db, 10)), float(np.percentile(db, 90))
    if hi - lo < 6:
        return list(words)  # no real contrast between speech and silence
    active = db > lo + min(12.0, 0.5 * (hi - lo))
    onsets = (np.flatnonzero(active[1:] & ~active[:-1]) + 1) * 0.01
    offsets = (np.flatnonzero(~active[1:] & active[:-1]) + 1) * 0.01

    out: List[Word] = []
    prev_end = 0.0
    for w in words:
        s = _nearest(onsets, w.start, radius, w.start)
        e = _nearest(offsets, w.end, radius, w.end)
        s = max(s, prev_end)
        e = max(e, s + 0.02)
        out.append(Word(w.text, s, e, w.seg))
        prev_end = e
    return out


# ------------------------------------------------------------- transcript --

class Transcript:
    """Deleted words form runs of consecutive indices. Each run has a left and a right
    edge in audio time. By default those come from the words (plus a small pad); the
    user can drag either edge, which stores an override keyed ("L", first_word) or
    ("R", last_word)."""

    def __init__(self, words: Iterable[Word] = (), deleted: Iterable[int] = (),
                 edges: Optional[Dict[Tuple[str, int], float]] = None):
        self.words: List[Word] = list(words)
        self.deleted: Set[int] = {i for i in deleted if 0 <= i < len(self.words)}
        self.edges: Dict[Tuple[str, int], float] = dict(edges or {})
        self._starts = [w.start for w in self.words]
        self._undo: List[tuple] = []
        self._redo: List[tuple] = []
        self._cache: Optional[Tuple[List[Span], List[float]]] = None
        self._prune_edges()

    def __len__(self) -> int:
        return len(self.words)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # -- runs and their edges --------------------------------------------------

    def _runs(self) -> List[Tuple[int, int]]:
        runs: List[List[int]] = []
        for i in sorted(self.deleted):
            if runs and runs[-1][1] == i - 1:
                runs[-1][1] = i
            else:
                runs.append([i, i])
        return [(a, b) for a, b in runs]

    def _default_left(self, i: int) -> float:
        w = self.words[i]
        prev_end = self.words[i - 1].end if i > 0 else 0.0
        gap = max(0.0, w.start - prev_end)
        return max(0.0, w.start - min(PAD, gap / 2))

    def _default_right(self, j: int) -> float:
        w = self.words[j]
        nxt = self.words[j + 1].start if j + 1 < len(self.words) else w.end + PAD
        gap = max(0.0, nxt - w.end)
        return w.end + min(PAD, gap / 2)

    def _bounds(self) -> List[Tuple[int, int, float, float]]:
        out = []
        for i, j in self._runs():
            a = self.edges.get(("L", i), self._default_left(i))
            b = self.edges.get(("R", j), self._default_right(j))
            out.append((i, j, a, max(a, b)))
        return out

    def _prune_edges(self) -> None:
        """Drop overrides whose word is no longer a run's first or last word."""
        valid = set()
        for i, j in self._runs():
            valid.add(("L", i))
            valid.add(("R", j))
        self.edges = {k: v for k, v in self.edges.items() if k in valid}

    def handles(self) -> List[Tuple[Tuple[str, int], float]]:
        """(edge key, time) for every draggable cut border."""
        out = []
        for i, j, a, b in self._bounds():
            out.append((("L", i), a))
            out.append((("R", j), b))
        return out

    def set_edge(self, key: Tuple[str, int], t: float, duration: float) -> bool:
        side, idx = key
        target = None
        for i, j, a, b in self._bounds():
            if (side == "L" and i == idx) or (side == "R" and j == idx):
                target = (a, b)
                break
        if target is None:
            return False
        a, b = target
        if side == "L":
            t = min(max(0.0, t), b - MIN_CUT)
        else:
            t = min(max(a + MIN_CUT, t), duration)
        cur = a if side == "L" else b
        if abs(cur - t) < 1e-4:
            return False
        self._push()
        self.edges[key] = t
        self._cache = None
        return True

    # -- edits -----------------------------------------------------------------

    def toggle(self, idxs: Iterable[int]) -> Set[int]:
        """If every given word is already deleted, restore them all; otherwise
        delete them all. Returns the set of indices whose state changed."""
        idxs = {i for i in idxs if 0 <= i < len(self.words)}
        if not idxs:
            return set()
        new = self.deleted - idxs if idxs <= self.deleted else self.deleted | idxs
        changed = self.deleted ^ new
        if changed:
            self._push()
            self.deleted = set(new)
            self._prune_edges()
            self._cache = None
        return changed

    def _snapshot(self) -> tuple:
        return (frozenset(self.deleted), dict(self.edges))

    def _restore(self, state: tuple) -> None:
        self.deleted = set(state[0])
        self.edges = dict(state[1])
        self._cache = None

    def _push(self) -> None:
        self._undo.append(self._snapshot())
        self._redo.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        return True

    # -- derived audio spans ---------------------------------------------------

    def _spans(self) -> Tuple[List[Span], List[float]]:
        if self._cache is None:
            spans: List[Span] = []
            for _, _, a, b in self._bounds():
                if spans and a - spans[-1][1] <= MERGE_GAP:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], b))
                else:
                    spans.append((a, b))
            self._cache = (spans, [a for a, _ in spans])
        return self._cache

    def removed_spans(self) -> List[Span]:
        return list(self._spans()[0])

    def kept_spans(self, duration: float) -> List[Span]:
        out: List[Span] = []
        cur = 0.0
        for a, b in self._spans()[0]:
            if a > cur:
                out.append((cur, a))
            cur = max(cur, b)
        if cur < duration:
            out.append((cur, duration))
        return out

    def kept_duration(self, duration: float) -> float:
        return sum(b - a for a, b in self.kept_spans(duration))

    def skip_target(self, t: float) -> Optional[float]:
        """If t sits inside a removed span, return where playback should resume."""
        spans, starts = self._spans()
        if not spans:
            return None
        i = bisect_right(starts, t) - 1
        if i >= 0 and t < spans[i][1] - SKIP_EPS:
            return spans[i][1]
        return None

    # -- lookups by time -------------------------------------------------------

    def word_at(self, t: float) -> int:
        """Word whose start is the latest one <= t (clamped to the first word)."""
        if not self.words:
            return -1
        return max(0, bisect_right(self._starts, t) - 1)

    def word_covering(self, t: float, slack: float = 0.05) -> int:
        i = bisect_right(self._starts, t) - 1
        if i >= 0 and t <= self.words[i].end + slack:
            return i
        return -1

    def words_in_range(self, a: float, b: float) -> Set[int]:
        if not self.words or b <= a:
            return set()
        out: Set[int] = set()
        for i in range(max(0, bisect_right(self._starts, a) - 1), len(self.words)):
            w = self.words[i]
            if w.start >= b:
                break
            if w.end > a:
                out.add(i)
        return out

    # -- persistence -----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "words": [{"text": w.text, "start": w.start, "end": w.end, "seg": w.seg} for w in self.words],
            "deleted": sorted(self.deleted),
            "edges": [[side, idx, t] for (side, idx), t in self.edges.items()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        words = [Word(str(w["text"]), float(w["start"]), float(w["end"]), int(w.get("seg", 0)))
                 for w in d.get("words", [])]
        edges = {(str(s), int(i)): float(t) for s, i, t in d.get("edges", [])}
        return cls(words, d.get("deleted", []), edges)
