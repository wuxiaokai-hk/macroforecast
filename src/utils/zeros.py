"""
Zeros in the target. Three different things:
- leading zeros: the series is zero until it starts (a product launched later, zeros filled in): not observations.
  They are dropped (target.leading_zeros: drop, the default; keep to keep them), so the sample starts at the first
  non-zero quarter;
- trailing zeros: the series stopped (a product closed): reported;
- zeros in between, real quarters with nothing: a target with at least target.zero_share (10%) of them, and never
  negative, is zero-heavy: the censored models (src/models/censored.py: Tobit and two-part) are added, and its level
  forecasts are checked for going below zero.
"""
import numpy as np


def trim_leading(level, cfg):
    """The target without its leading zeros (unless target.leading_zeros: keep). Returns (level, n dropped)."""
    mode = str((cfg.get("target") or {}).get("leading_zeros", "drop")).lower()
    v = np.asarray(level, float)
    nz = np.flatnonzero(v != 0)
    if mode == "keep" or not len(nz) or nz[0] == 0:
        return level, 0
    return level.iloc[nz[0]:], int(nz[0])


def info(level, cfg, dropped=0):
    """What the zeros of the target are.

    Returns:
        dict(leading, trailing, inside, share, zero_heavy, nonnegative).
    """
    v = np.asarray(level, float)
    z = v == 0
    nz = np.flatnonzero(~z)
    trailing = int(len(v) - 1 - nz[-1]) if len(nz) else int(len(v))
    inside = int(z[: len(v) - trailing].sum()) if len(nz) else 0
    share = inside / max(1, len(v) - trailing)
    thr = float((cfg.get("target") or {}).get("zero_share", 0.10))
    nonneg = bool(np.nanmin(v) >= 0) if len(v) else True
    return {"leading": int(dropped), "trailing": trailing, "inside": inside, "share": float(share),
            "nonnegative": nonneg, "zero_heavy": bool(nonneg and share >= thr and inside >= 3)}


def describe(zi, first=None):
    """One log line about the zeros, or None."""
    parts = []
    if zi["leading"]:
        parts.append(f"{zi['leading']} leading zero quarter(s) dropped: the sample starts at the first non-zero "
                     f"quarter{f' ({first})' if first is not None else ''} (target.leading_zeros: keep to keep them)")
    if zi["trailing"]:
        parts.append(f"the last {zi['trailing']} quarter(s) are zero: has the series stopped?")
    if zi["zero_heavy"]:
        parts.append(f"{zi['inside']} zero quarters inside the history ({zi['share'] * 100:.0f}%): zero-heavy - the "
                     "censored models (Tobit, two-part) are added and modelled in levels")
    elif zi["inside"]:
        parts.append(f"{zi['inside']} zero quarter(s) inside the history")
    return "  target zeros: " + "; ".join(parts) if parts else None
