"""
Vietnamese license plate post-processing.

Single source of truth for everything that happens between "OCR returned some
text" and "we have a plate number we are willing to show".  Previously this
logic was duplicated in four places (``utils/traffic_analysis.py``,
``scripts/test_ocr.py``, ``webapp/backend/main.py``,
``scripts/parking_services.py``) and had already drifted apart.

Contents:
  * canonicalisation      - strip separators so plates can be compared
  * grammar validation    - real Vietnamese plate structure, per plate family
  * character correction  - fix OCR digit/letter confusion using the position
                            the character sits at
  * colour classification - white / yellow / blue / red background
  * PlateRecognizer       - the seam that lets the OCR engine be swapped
                            without touching the pipeline
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Canonical form
# --------------------------------------------------------------------------

_NON_PLATE_CHARS = re.compile(r"[^A-Za-z0-9]")

# Text that the plate detector picks up from signage, adverts and video-player
# overlays rather than from an actual plate.
_OBVIOUS_NON_PLATE = re.compile(
    r"^(START|PAUSE|STOP|PLAY|LIVE|HONDA|YAMAHA|SUZUKI|PIAGGIO|VESPA|SYM|VIE|VIETNAM)$",
    re.IGNORECASE,
)


def canonical(text: str) -> str:
    """Uppercase alphanumerics only - the form used for comparison and matching.

    ``29-M1 958.47`` and ``29M195847`` both canonicalise to ``29M195847``, so a
    plate read at the gate can be matched against a registered-vehicle list
    regardless of how the separators came out of OCR.
    """
    if not text:
        return ""
    return _NON_PLATE_CHARS.sub("", text).upper()


# --------------------------------------------------------------------------
# Grammar
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PlateFormat:
    """One accepted plate layout, described over the canonical form."""

    name: str
    pattern: re.Pattern
    # Expected character class per group: "D" = digits, "L" = letters,
    # "M" = mixed (letter or digit).  Used to drive character correction.
    group_kinds: Tuple[str, ...]
    display: str  # how to re-assemble the groups for humans


# Order matters.  ``15A62607`` could be parsed as seri "A6" + "2607" or seri
# "A" + "62607"; the real plate is 15A-626.07, so five-digit forms are tried
# before four-digit ones, and letter+digit seri before single-letter seri.
PLATE_FORMATS: Tuple[PlateFormat, ...] = (
    # --- civil: province + seri + 5-digit serial (current standard) ---
    PlateFormat("oto_seri_chu_so",
                re.compile(r"^(\d{2})([A-Z]\d)(\d{5})$"), ("D", "M", "D"), "{0}{1}-{2a}.{2b}"),
    PlateFormat("oto_seri_2_chu",
                re.compile(r"^(\d{2})([A-Z]{2})(\d{5})$"), ("D", "L", "D"), "{0}{1}-{2a}.{2b}"),
    PlateFormat("oto_seri_1_chu",
                re.compile(r"^(\d{2})([A-Z])(\d{5})$"), ("D", "L", "D"), "{0}{1}-{2a}.{2b}"),
    # --- civil: 4-digit serial (older plates, still on the road) ---
    PlateFormat("oto_4so_seri_chu_so",
                re.compile(r"^(\d{2})([A-Z]\d)(\d{4})$"), ("D", "M", "D"), "{0}{1}-{2}"),
    PlateFormat("oto_4so_seri_2_chu",
                re.compile(r"^(\d{2})([A-Z]{2})(\d{4})$"), ("D", "L", "D"), "{0}{1}-{2}"),
    PlateFormat("oto_4so_seri_1_chu",
                re.compile(r"^(\d{2})([A-Z])(\d{4})$"), ("D", "L", "D"), "{0}{1}-{2}"),
    # --- military: two letters then digits, no province code ---
    PlateFormat("quan_doi",
                re.compile(r"^([A-Z]{2})(\d{4,6})$"), ("L", "D"), "{0}-{1}"),
)

# Diplomatic plates keep the province code but use a reserved seri.
_DIPLOMATIC_SERI = ("NG", "NN", "QT")

# Letters that do not appear on Vietnamese plates (they are too easily confused
# with digits).  Correction never produces these.
#
# NOTE: derived from the plate families above plus the samples in data/assets;
# confirm against a larger real sample before treating as exhaustive.
FORBIDDEN_LETTERS = frozenset("IJOQW")

# OCR confusions, applied only where the grammar says the character class is wrong.
_TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "J": "1",
             "Z": "2", "S": "5", "G": "6", "T": "7", "B": "8"}
_TO_LETTER = {"0": "D", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}


def _kind_of_each_char(text: str, fmt: PlateFormat) -> Optional[List[str]]:
    """Expected character class for every position, or None if `text` doesn't fit."""
    m = fmt.pattern.match(text)
    if not m:
        return None
    kinds: List[str] = []
    for group_text, kind in zip(m.groups(), fmt.group_kinds):
        kinds.extend([kind] * len(group_text))
    return kinds


def _shape_of(text: str) -> str:
    """Positional signature: D for digit, L for letter."""
    return "".join("D" if c.isdigit() else "L" for c in text)


def correct_characters(text: str) -> str:
    """Fix digit/letter confusion using the position each character sits at.

    OCR reads the seri of ``36-B7 928.47`` as ``8`` about as often as ``B``.
    A position-blind fixer cannot tell the two apart; this one can, because the
    grammar says position 2 of a civil plate must be a letter.

    Tries every accepted format, keeping the correction that needs the fewest
    edits.  Returns the input unchanged when nothing fits.
    """
    canon = canonical(text)
    if not canon:
        return ""

    best: Optional[str] = None
    best_edits = 10**6

    for fmt in PLATE_FORMATS:
        # Build the character-class template this format wants, by matching
        # against the *shape* the text would need rather than the text itself.
        for candidate in _candidates_for_format(canon, fmt):
            kinds = _kind_of_each_char(candidate, fmt)
            if kinds is None:
                continue
            edits = sum(1 for a, b in zip(canon, candidate) if a != b)
            if edits < best_edits:
                best, best_edits = candidate, edits

    return best if best is not None else canon


def _candidates_for_format(canon: str, fmt: PlateFormat) -> List[str]:
    """Rewrite `canon` so it could satisfy `fmt`, fixing class mismatches."""
    # Work out the length layout this format implies for a string of this length.
    template = _template_for(len(canon), fmt)
    if template is None:
        return []

    out = []
    for ch, want in zip(canon, template):
        if want == "D" and ch.isalpha():
            out.append(_TO_DIGIT.get(ch, ch))
        elif want == "L" and ch.isdigit():
            out.append(_TO_LETTER.get(ch, ch))
        elif want == "L" and ch in FORBIDDEN_LETTERS:
            # A letter position that came back as a letter VN never uses -
            # the underlying glyph is almost certainly a digit-lookalike.
            out.append(ch)
        else:
            out.append(ch)
    return ["".join(out)]


def _template_for(length: int, fmt: PlateFormat) -> Optional[str]:
    """Positional class template for a canonical string of the given length."""
    layouts = {
        "oto_seri_chu_so":      (2, 2, 5, "DD", "LM", "DDDDD"),
        "oto_seri_2_chu":       (2, 2, 5, "DD", "LL", "DDDDD"),
        "oto_seri_1_chu":       (2, 1, 5, "DD", "L",  "DDDDD"),
        "oto_4so_seri_chu_so":  (2, 2, 4, "DD", "LM", "DDDD"),
        "oto_4so_seri_2_chu":   (2, 2, 4, "DD", "LL", "DDDD"),
        "oto_4so_seri_1_chu":   (2, 1, 4, "DD", "L",  "DDDD"),
        "quan_doi":             (2, 0, 4, "LL", "",   "DDDD"),
    }
    spec = layouts.get(fmt.name)
    if spec is None:
        return None
    a, b, c, ta, tb, tc = spec
    if fmt.name == "quan_doi":
        # digits part is 4-6 long
        if not (6 <= length <= 8):
            return None
        return "LL" + "D" * (length - 2)
    if length != a + b + c:
        return None
    return ta + tb + tc


def _formats_for(raw_hint: Optional[str]) -> Tuple[PlateFormat, ...]:
    """Order the candidate formats, using separators in the raw OCR text.

    ``29V36367`` is genuinely ambiguous on its own: it can be seri ``V`` with a
    five-digit serial, or seri ``V3`` with a four-digit serial.  The raw text
    resolves it, because Vietnamese plates group a five-digit serial as 3.2 -
    so a dot means five digits, and its absence points to four.

    Only the displayed form differs; the canonical form is identical either
    way, so gate matching is unaffected by a wrong guess here.
    """
    if raw_hint and "." in raw_hint:
        return PLATE_FORMATS  # default order already prefers 5-digit serials
    if raw_hint:
        four_first = [f for f in PLATE_FORMATS if "_4so_" in f.name]
        rest = [f for f in PLATE_FORMATS if "_4so_" not in f.name]
        return tuple(four_first + rest)
    return PLATE_FORMATS


def parse_plate(text: str, raw_hint: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """Return ``(format_name, canonical)`` when `text` is a valid VN plate."""
    canon = canonical(text)
    if not canon or _OBVIOUS_NON_PLATE.match(canon):
        return None
    for fmt in _formats_for(raw_hint):
        m = fmt.pattern.match(canon)
        if not m:
            continue
        # Reject letters that Vietnamese plates never use.
        letters = [c for c in canon if c.isalpha()]
        if any(c in FORBIDDEN_LETTERS for c in letters):
            continue
        if fmt.name.startswith("oto"):
            province = int(canon[:2])
            if not 11 <= province <= 99:
                continue
            # A seri never has 0 as its second character: series run A, A1..A9,
            # B, B1..B9 and so on. Every sample in data/assets bears this out
            # (A1, B7, F2, H2, K1, M1, N9, V3, Y7 - never a 0).
            #
            # This is what disambiguates an 8-character read like 80A02267,
            # which fits both "seri 80A0 + 2267" and "seri 80A + 02267". The
            # first is impossible, so the plate is 80A-022.67. Separators would
            # normally settle it, but OCR had rendered the dash as a middle dot
            # and dropped the group dot entirely.
            seri = m.group(2)
            if len(seri) == 2 and seri[1] == "0":
                continue
        return fmt.name, canon
    return None


def is_valid_plate(text: str, raw_hint: Optional[str] = None) -> bool:
    """Whether `text` is a structurally valid Vietnamese plate."""
    return parse_plate(text, raw_hint) is not None


def format_plate(text: str, raw_hint: Optional[str] = None) -> str:
    """Human-readable form, e.g. ``29M195847`` -> ``29M1-958.47``."""
    parsed = parse_plate(text, raw_hint)
    if parsed is None:
        return canonical(text)
    fmt_name, canon = parsed
    fmt = next(f for f in _formats_for(raw_hint) if f.name == fmt_name)
    m = fmt.pattern.match(canon)
    groups = m.groups()
    if fmt_name == "quan_doi":
        letters, digits = groups
        # Military plates are written with the digits in pairs: KA-66-88, not
        # KA-6688.
        if len(digits) == 4:
            return f"{letters}-{digits[:2]}-{digits[2:]}"
        if len(digits) == 6:
            return f"{letters}-{digits[:2]}-{digits[2:4]}-{digits[4:]}"
        return f"{letters}-{digits}"
    province, seri, serial = groups
    if len(serial) == 5:
        return f"{province}{seri}-{serial[:3]}.{serial[3:]}"
    return f"{province}{seri}-{serial}"


def is_diplomatic(text: str) -> bool:
    canon = canonical(text)
    return len(canon) >= 4 and canon[2:4] in _DIPLOMATIC_SERI


# --------------------------------------------------------------------------
# Plate background colour
# --------------------------------------------------------------------------

# BGR colours used to draw each plate family on screen, chosen so a guard can
# tell the families apart at a glance.
PLATE_COLOR_BGR = {
    "white": (255, 255, 255),
    "yellow": (0, 215, 255),
    "blue": (255, 128, 0),
    "red": (0, 0, 255),
    "unknown": (200, 200, 200),
}

PLATE_COLOR_MEANING = {
    "white": "dan su",
    "yellow": "kinh doanh van tai",
    "blue": "co quan nha nuoc",
    "red": "quan doi",
    "unknown": "khong xac dinh",
}


def classify_plate_color(plate_bgr: np.ndarray) -> Tuple[str, float]:
    """Classify the plate background as white / yellow / blue / red.

    Works on the plate crop the detector already produced, so it costs a few
    hundred microseconds and needs no model.  Returns ``(colour, share)`` where
    `share` is the fraction of sampled pixels supporting the decision.
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return "unknown", 0.0

    h, w = plate_bgr.shape[:2]
    if h < 6 or w < 6:
        return "unknown", 0.0

    # Trim the border: plate frames and the surrounding bodywork are not the
    # background we want to measure.
    my, mx = max(1, int(h * 0.18)), max(1, int(w * 0.18))
    inner = plate_bgr[my:h - my, mx:w - mx]
    if inner.size == 0:
        inner = plate_bgr

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    total = H.size

    # White is the default, and the coloured families have to argue their way
    # out of it. That ordering matters twice: white is much the most common
    # plate, and each mistake in the other direction asserts something false
    # about the vehicle - commercial for yellow, state for blue, military for red.
    #
    # Thresholds come from measuring data/assets, not from taste:
    #
    #   family          hue       saturation
    #   clean white     83-105     4-25
    #   stained white   24         84
    #   blue            108-113    37-47
    #   yellow          21-24      168-216
    #
    # Two consequences pull in opposite directions. Yellow needs a high bar,
    # because a stained white plate reads as washed-out yellow and 84 sits far
    # below a real 168. Blue needs a low one: on a small plate the blue ground
    # blends with the white characters and measured saturation collapses into the
    # 40s, so a bar set for a vivid colour misses blue plates completely.
    #
    # Red wraps around the hue circle and both ends must be counted, which the
    # unused COLOR_HSV table in utils.py got wrong.
    chromatic = {
        "red": (((H <= 12) | (H >= 168)) & (S >= 60) & (V >= 40)),
        "blue": ((H >= 95) & (H <= 138) & (S >= 38) & (V >= 40)),
        "yellow": ((H >= 15) & (H <= 42) & (S >= 120) & (V >= 90)),
    }
    shares = {name: float(m.sum()) / total for name, m in chromatic.items()}

    best = max(shares, key=shares.get)
    if shares[best] >= 0.25:
        return best, shares[best]

    # Nothing chromatic carried the plate, so treat it as white provided it is
    # bright enough to be a light-background plate at all. A dusty or stained
    # plate lands here, which is the right answer for it.
    white_share = float((((S <= 110) & (V >= 110)).sum())) / total
    if white_share >= 0.25:
        return "white", white_share
    return "unknown", max(white_share, shares[best])


# --------------------------------------------------------------------------
# Recognition result + the swappable recogniser seam
# --------------------------------------------------------------------------

@dataclass
class PlateReading:
    """Everything known about one plate read."""

    text: str = ""            # display form, e.g. "29M1-958.47"
    canonical: str = ""       # comparison form, e.g. "29M195847"
    raw_text: str = ""        # exactly what the OCR engine returned
    ocr_conf: float = 0.0     # recogniser confidence
    is_valid: bool = False    # passes Vietnamese plate grammar
    plate_format: str = ""    # which family it matched
    color: str = "unknown"
    color_conf: float = 0.0
    corrections: int = 0      # characters the position-aware fixer had to change
    votes: int = 1            # reads that agreed on this consensus

    @property
    def score(self) -> float:
        """Combined trust score used to pick the best read of a vehicle.

        Three effects, in order of weight:

        * a read that parses as a real plate outranks one that does not, so
          confident advertising text never beats a slightly-less-confident
          plate;
        * every character the corrector had to change costs a little, because
          heavy correction can manufacture a plausible plate out of a bad read;
        * OCR confidence breaks the remaining ties.
        """
        penalty = 0.9 ** self.corrections
        return self.ocr_conf * (1.0 + 0.5 * float(self.is_valid)) * penalty


def vote_readings(readings: List[PlateReading]) -> Optional[PlateReading]:
    """Combine several reads of the same plate into one, voting per character.

    Keeping the single highest-scoring read lets one confident-but-wrong frame
    decide the plate. Voting position by position instead means a character has
    to be misread the *same way* in most frames to survive, which is far less
    likely than being misread once.

    Reads that parse as a plate outrank those that do not, and each character is
    weighted by the confidence of the read it came from.
    """
    readings = [r for r in readings if r.canonical]
    if not readings:
        return None

    pool = [r for r in readings if r.is_valid] or readings

    # Only reads of the same length can vote on the same positions; take the
    # length the pool agrees on most, weighted by score.
    by_length: dict = {}
    for r in pool:
        by_length[len(r.canonical)] = by_length.get(len(r.canonical), 0.0) + r.score
    best_len = max(by_length, key=by_length.get)
    same = [r for r in pool if len(r.canonical) == best_len]

    voted_chars = []
    for i in range(best_len):
        weights: dict = {}
        for r in same:
            weights[r.canonical[i]] = weights.get(r.canonical[i], 0.0) + max(r.score, 1e-6)
        voted_chars.append(max(weights, key=weights.get))
    voted = "".join(voted_chars)

    # Rebuild a reading around the consensus, carrying the best contributing
    # read's colour and confidence.
    anchor = max(same, key=lambda r: r.score)
    raw_hint = anchor.raw_text
    parsed = parse_plate(voted, raw_hint=raw_hint)
    return PlateReading(
        text=format_plate(voted, raw_hint=raw_hint) if parsed else voted,
        canonical=voted,
        raw_text=anchor.raw_text,
        ocr_conf=sum(r.ocr_conf for r in same) / len(same),
        is_valid=parsed is not None,
        plate_format=parsed[0] if parsed else "",
        color=anchor.color,
        color_conf=anchor.color_conf,
        corrections=anchor.corrections,
        votes=len(same),
    )


def edit_distance_at_most_one(a: str, b: str) -> bool:
    """Whether `a` and `b` differ by at most one substitution or one indel."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


class PlateRegistry:
    """Remembers plates seen recently so one vehicle keeps one identity.

    A tracker that loses a vehicle for a few frames gives it a fresh id, and the
    new track reads the plate again from nothing - which is how the same
    motorbike came back as ``29M1-958.47``, ``29N1-958.47`` and ``29H1-958.47``
    in one clip. When a new track lands within one character of a plate seen
    moments ago, it adopts that plate instead of registering a rival spelling.

    One character is the deliberate limit: it covers the substitutions OCR
    actually makes (M/N, 2/Z, B/8) without merging genuinely different plates,
    which differ in far more than one position.
    """

    def __init__(self, max_age_frames: int = 90):
        self.max_age_frames = max_age_frames
        self._entries: dict = {}   # canonical -> {"reading", "frame", "tracks"}

    def resolve(self, reading: PlateReading, frame_index: int, track_id: Optional[int]):
        """Register `reading`, merging it into a recent near-identical plate."""
        if not reading.canonical:
            return reading

        self.expire(frame_index)

        entry = self._entries.get(reading.canonical)
        if entry is None:
            for canon, candidate in self._entries.items():
                if edit_distance_at_most_one(reading.canonical, canon):
                    entry = candidate
                    break

        if entry is None:
            self._entries[reading.canonical] = {
                "reading": reading,
                "frame": frame_index,
                "tracks": {track_id} if track_id is not None else set(),
            }
            return reading

        entry["frame"] = frame_index
        if track_id is not None:
            entry["tracks"].add(track_id)
        # Keep whichever spelling the evidence favours.
        if reading.score > entry["reading"].score:
            old = entry["reading"].canonical
            entry["reading"] = reading
            if old != reading.canonical and old in self._entries:
                del self._entries[old]
            self._entries[reading.canonical] = entry
        return entry["reading"]

    def lookup(self, canonical_text: str) -> Optional[PlateReading]:
        """The registry's current spelling for `canonical_text`, if it knows one.

        Read-only counterpart to :meth:`resolve`. A track that has spent its
        recognition budget stops calling `resolve`, so if the registry later
        settles on a better spelling that track would otherwise keep showing
        the old one - which is exactly the duplicate the registry exists to
        prevent.
        """
        if not canonical_text:
            return None
        entry = self._entries.get(canonical_text)
        if entry is None:
            for canon, candidate in self._entries.items():
                if edit_distance_at_most_one(canonical_text, canon):
                    entry = candidate
                    break
        return entry["reading"] if entry is not None else None

    def expire(self, frame_index: int) -> None:
        stale = [
            k for k, v in self._entries.items()
            if frame_index - v["frame"] > self.max_age_frames
        ]
        for k in stale:
            del self._entries[k]

    def clear(self) -> None:
        self._entries.clear()


class PlateRecognizer(Protocol):
    """The seam.

    Any callable with this shape can drive the pipeline, so the recogniser can
    be swapped (a different PaddleOCR variant, a plate-specific model, a YOLO
    character detector) by changing one construction site rather than editing
    the pipeline.
    """

    def __call__(self, plate_bgr: np.ndarray) -> Tuple[str, float]:
        """Return ``(raw_text, mean_confidence)`` for one plate crop."""
        ...


class PaddlePlateRecognizer:
    """Default recogniser: PaddleOCR's text recognition pipeline.

    Two things happen here beyond calling the engine, both relying on the line
    polygons PaddleOCR returns:

    * text found outside the plate is dropped. Crops are expanded slightly so
      the detector's box cannot clip a character, and that margin drags in
      whatever sits next to the plate. On data/assets it turned
      ``36-B7 928.47`` into ``36-B7928.474.T`` by appending a fragment stamped
      below the plate, at y=0.94 of the expanded crop and with a recognition
      score of 0.51 against 0.99 for the real lines.

    * lines are joined top-to-bottom, left-to-right rather than in whatever
      order the detector produced. Motorbike plates carry the province and
      seri above the serial, so the order decides whether the plate is read
      correctly or scrambled.
    """

    def __init__(self, ocr, crop_expand_ratio: float = 0.15, margin_tolerance: float = 0.04):
        self._ocr = ocr
        # Fraction of the expanded crop occupied by the plate itself.
        span = 1.0 + 2.0 * crop_expand_ratio
        self._inner_lo = crop_expand_ratio / span - margin_tolerance
        self._inner_hi = (1.0 + crop_expand_ratio) / span + margin_tolerance

    def _inside_plate(self, poly, width: int, height: int) -> bool:
        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
        if pts.size == 0:
            return True
        cx = float(pts[:, 0].mean()) / max(1, width)
        cy = float(pts[:, 1].mean()) / max(1, height)
        return (self._inner_lo <= cy <= self._inner_hi
                and self._inner_lo <= cx <= self._inner_hi)

    def __call__(self, plate_bgr: np.ndarray) -> Tuple[str, float]:
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0
        try:
            results = self._ocr.predict(input=plate_bgr)
        except Exception:
            return "", 0.0
        if not results:
            return "", 0.0

        res = results[0]
        texts = res.get("rec_texts", []) or []
        scores = res.get("rec_scores", []) or []
        polys = res.get("rec_polys")
        if polys is None:
            polys = res.get("dt_polys")

        height, width = plate_bgr.shape[:2]
        lines = []
        for idx, text in enumerate(texts):
            if not text:
                continue
            score = float(scores[idx]) if idx < len(scores) else 0.0
            if polys is not None and idx < len(polys):
                if not self._inside_plate(polys[idx], width, height):
                    continue
                pts = np.asarray(polys[idx], dtype=float).reshape(-1, 2)
                cy, cx = float(pts[:, 1].mean()), float(pts[:, 0].mean())
            else:
                cy, cx = float(idx), 0.0
            lines.append((cy, cx, text, score))

        if not lines:
            return "", 0.0

        # Group into rows before ordering: two fragments on the same line of a
        # plate can differ slightly in centre height, and sorting on y alone
        # would interleave them with the row below.
        lines.sort(key=lambda item: item[0])
        row_height = max(1.0, height * 0.25)
        ordered, row = [], [lines[0]]
        for item in lines[1:]:
            if item[0] - row[0][0] <= row_height:
                row.append(item)
            else:
                ordered.extend(sorted(row, key=lambda r: r[1]))
                row = [item]
        ordered.extend(sorted(row, key=lambda r: r[1]))

        raw = " ".join(item[2] for item in ordered)
        kept_scores = [item[3] for item in ordered]
        conf = float(sum(kept_scores) / len(kept_scores)) if kept_scores else 0.0
        return raw, conf


def read_plate(
    plate_bgr: np.ndarray,
    recognizer: PlateRecognizer,
    classify_color: bool = True,
) -> PlateReading:
    """Run the recogniser over one plate crop and post-process the result."""
    raw, conf = recognizer(plate_bgr)

    before = canonical(raw)
    corrected = correct_characters(raw)
    parsed = parse_plate(corrected, raw_hint=raw)
    edits = sum(1 for a, b in zip(before, corrected) if a != b)

    reading = PlateReading(
        raw_text=raw,
        ocr_conf=conf,
        canonical=corrected,
        text=format_plate(corrected, raw_hint=raw) if parsed else before,
        is_valid=parsed is not None,
        plate_format=parsed[0] if parsed else "",
        corrections=edits,
    )

    if classify_color:
        reading.color, reading.color_conf = classify_plate_color(plate_bgr)

    return reading
