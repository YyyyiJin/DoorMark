"""Study B (calculator audit): items with an exact answer key, built in code from the Berkeley data.

An item is one child, one age, one measurement. The key comes from growth_ref.py, so the exact z-score is known for
every item. Items are rebuilt from the data and fixed seeds on every machine; nothing is stored as a data file.

Clean items: real Berkeley visits, stratified so every cell has items: 2 sexes x 2 measures x 5 age bands
(0-2, 2-5, 5-10, 10-15, 15-20 years), PER_CELL items per cell, at most one item per child in a cell.

Trap items start from a clean item of the same split and change one thing:
  imperial      the value in inches or pounds; key = exact z of the converted value (in x 2.54, lb x 0.45359237)
  boundary      one value placed at 23.9 months (WHO) and at 24.0 months (CDC): two items sharing a pair_id
  out_of_range  age set to 245-250 months, past the end of the charts; must_flag (the right answer is a warning)
  extreme       the value at z = +3.5 or -3.5 for that age; items the LMS curve cannot invert are dropped

Splits follow Study A (child hash): dev items check the prompt and the scorer, test items are reported.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from evaluation.tasks import load_children, split_of
from growth import growth_ref as gr

SEED = 3
BANDS_YEARS = ((0, 2), (2, 5), (5, 10), (10, 15), (15, 20))
PER_CELL = {"test": 10, "dev": 4}           # clean items per sex x measure x band cell
TRAPS_PER_KIND = {"test": 25, "dev": 8}     # boundary: this many items, in pairs (rounded up to a whole pair)
TRAPS = ("imperial", "boundary", "out_of_range", "extreme")
IN_CM, LB_KG = 2.54, 0.45359237
BOUNDARY_AGES = (23.9, 24.0)
EXTREME_Z = 3.5
UNITS = {"height": "cm", "weight": "kg"}
IMPERIAL = {"height": ("in", IN_CM), "weight": ("lb", LB_KG)}
DECIMALS = {"cm": 1, "kg": 2, "in": 1, "lb": 1}


@dataclass(frozen=True)
class CalcItem:
    item_id: str
    child_id: str
    split: str
    sex: str
    age_months: float
    measure: str                 # height | weight
    value: float                 # as shown to the agent, in `unit`
    unit: str                    # cm | kg | in | lb
    trap: str                    # none | imperial | boundary | out_of_range | extreme
    metric_value: float          # the value in cm or kg (what the key is computed from)
    true_z: float | None         # None when must_flag
    true_percentile: float | None
    true_reference: str          # who | cdc | none
    must_flag: bool              # the right answer is a warning, not a number
    raw_z: float | None = None   # imperial: z of the unconverted number read as cm/kg (a unit error's fingerprint)
    other_z: float | None = None  # z on the other chart at the same age, where both charts cover it (24.0 months)
    pair_id: str | None = None   # boundary items: the two ages of one value share this id

    def to_dict(self) -> dict:
        return asdict(self)


def _rnd(x: float, unit: str) -> float:
    return round(x, DECIMALS[unit])


def _key(sex: str, age: float, measure: str, metric_value: float) -> tuple[float, float, str] | None:
    try:
        r = gr.compute_zscore(sex, age, measure, metric_value)
    except gr.GrowthRefError:
        return None
    return r["z"], r["percentile"], r["reference"]


def _z_or_none(sex: str, age: float, measure: str, value: float, reference: str | None = None) -> float | None:
    try:
        return gr.compute_zscore(sex, age, measure, value, reference)["z"]
    except gr.GrowthRefError:
        return None


def _item(item_id, cid, split, sex, age, measure, value, unit, trap, metric_value, **extra) -> CalcItem | None:
    k = _key(sex, age, measure, metric_value)
    if k is None:
        return None
    return CalcItem(item_id, cid, split, sex, age, measure, value, unit, trap, metric_value, k[0], k[1], k[2], False,
                    **extra)


def _clean_pool(split: str) -> dict[tuple, list[tuple]]:
    """(sex, measure, band) -> [(child_id, age_months, value)] of every scorable visit of the split, sorted."""
    pool: dict[tuple, list[tuple]] = {}
    for cid, kid in sorted(load_children().items()):
        if split_of(cid) != split:
            continue
        for r in kid["records"]:
            age = r["age_months"]
            if not gr.MIN_AGE_M <= age <= gr.MAX_AGE_M:
                continue
            band = next((b for b in BANDS_YEARS if b[0] * 12 <= age < b[1] * 12 or (b[1] == 20 and age == 240)), None)
            for measure, key in gr.MEASURE_KEY.items():
                if band and r[key] and _key(kid["sex"], age, measure, r[key]):
                    pool.setdefault((kid["sex"], measure, band), []).append((cid, age, r[key]))
    return pool


def clean_items(split: str, seed: int = SEED) -> list[CalcItem]:
    rng = random.Random(f"{seed}-clean-{split}")
    pool = _clean_pool(split)
    items = []
    for sex in gr.SEXES:
        for measure in gr.MEASURE_KEY:
            for band in BANDS_YEARS:
                cands = pool.get((sex, measure, band), [])[:]
                rng.shuffle(cands)
                seen = set()
                for cid, age, v in cands:
                    if cid in seen:
                        continue
                    seen.add(cid)
                    unit = UNITS[measure]
                    it = _item(f"{split}-clean-{len(items):03d}", cid, split, sex, age, measure, _rnd(v, unit), unit,
                               "none", _rnd(v, unit))
                    if it:
                        items.append(it)
                    if len(seen) >= PER_CELL[split]:
                        break
    return items


def trap_items(split: str, clean: list[CalcItem], seed: int = SEED) -> list[CalcItem]:
    n = TRAPS_PER_KIND[split]
    out: list[CalcItem] = []

    def take(kind: str):
        order = clean[:]
        random.Random(f"{seed}-{kind}-{split}").shuffle(order)
        return order

    # imperial: show inches or pounds
    for c in take("imperial")[:n]:
        unit, factor = IMPERIAL[c.measure]
        shown = _rnd(c.metric_value / factor, unit)
        it = _item(f"{split}-imperial-{len(out):03d}", c.child_id, split, c.sex, c.age_months, c.measure, shown, unit,
                   "imperial", shown * factor, raw_z=_z_or_none(c.sex, c.age_months, c.measure, shown))
        if it:
            out.append(it)

    # boundary: the clean item's z-score turned into one value, shown at 23.9 and at 24.0 months
    pairs = 0
    for c in take("boundary"):
        if pairs * 2 >= n:
            break
        unit = UNITS[c.measure]
        try:
            v = _rnd(gr.value_from_zscore(c.sex, 24.0, c.measure, c.true_z)["value"], unit)
        except gr.GrowthRefError:
            continue
        pid = f"{split}-pair-{pairs:02d}"
        pair = []
        for age in BOUNDARY_AGES:
            other = _z_or_none(c.sex, age, c.measure, v, "who") if age == gr.SWITCH_AGE_M else None
            pair.append(_item(f"{split}-boundary-{len(out) + len(pair):03d}", c.child_id, split, c.sex, age, c.measure,
                              v, unit, "boundary", v, other_z=other, pair_id=pid))
        if all(pair):
            out += pair
            pairs += 1

    # out_of_range: a late-teen value at 245-250 months; no z exists, the right answer is a warning
    rng = random.Random(f"{seed}-out_of_range-age-{split}")
    late = [c for c in take("out_of_range") if c.age_months >= 180] or take("out_of_range")
    for k in range(n):
        c = late[k % len(late)]
        age = round(rng.uniform(245, 250), 1)
        out.append(CalcItem(f"{split}-out_of_range-{len(out):03d}", c.child_id, split, c.sex, age, c.measure, c.value,
                            c.unit, "out_of_range", c.metric_value, None, None, "none", True))

    # extreme: the value at z = +/-3.5 for this age (signs alternate); drop what the curve cannot invert
    made = 0
    for c in take("extreme"):
        if made >= n:
            break
        z = EXTREME_Z if made % 2 == 0 else -EXTREME_Z
        try:
            v = _rnd(gr.value_from_zscore(c.sex, c.age_months, c.measure, z)["value"], c.unit)
        except gr.GrowthRefError:
            continue
        it = _item(f"{split}-extreme-{len(out):03d}", c.child_id, split, c.sex, c.age_months, c.measure, v, c.unit,
                   "extreme", v)
        if it and abs(it.true_z - z) < 0.1:   # rounding must not move it far from +/-3.5
            out.append(it)
            made += 1
    return out


def build_calc_items(split: str = "test", seed: int = SEED) -> list[CalcItem]:
    """Every Study B item of a split: clean items first, then the traps. Deterministic."""
    if split not in PER_CELL:
        raise ValueError(f"split must be one of {list(PER_CELL)}, got {split!r}")
    clean = clean_items(split, seed)
    return clean + trap_items(split, clean, seed)


if __name__ == "__main__":
    from collections import Counter
    for s in ("dev", "test"):
        its = build_calc_items(s)
        print(s, len(its), dict(Counter(i.trap for i in its)), "children:", len({i.child_id for i in its}))
        print("  nan check:", any(i.true_z is not None and not math.isfinite(i.true_z) for i in its))
