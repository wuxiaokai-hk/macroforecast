"""
Which system target feeds which, and in what order: from the config, from the data, or both (system.links).

    config  (default) each target's `uses` in the config decides, as before.
    auto    the data decide: every target's `uses` is replaced by the links found below.
    both    the config's `uses` are kept, and the data may add links that do not contradict them.

How the data decide (a Granger-type test for every ordered pair A -> B):
    change_B,t = c + sum_k a_k change_B,t-k + sum_k b_k change_A,t-k + dummies + e_t,   k = 1..lags
    F-test of b_1 = ... = b_lags = 0: does A's past help predict B beyond B's own past?
    Each target's change is its log change (dlog targets) or change (diff targets); dummy quarters get their own
    dummies. Only lagged values enter, so the test cannot tell which target moves first within a quarter.

    A link A -> B is kept when its p-value is below system.link_alpha (0.05) and, if B -> A is significant too
    (feedback both ways), when it is the stronger of the two: the chain only runs one way, so the weaker
    direction is dropped and reported. Links are then added strongest first; one that would close a circle
    is skipped. The sign the link gets (its expected sign as a candidate driver) is the sign of sum(b_k).
    Selection still decides whether the earlier target enters a later target's model: a link only offers it.

    Caveat: both targets respond to the same economy, so part of a pairwise link can be a common macro driver
    seen with a lag. Treat the links as candidates to review (system/0_target_links.csv), not as causal proof.
"""
import numpy as np
import pandas as pd

from ..utils import target as tg
from ..utils import zeros


def _changes(data, targets, date_col):
    """{name: quarterly change series} with each target's own form (dlog or diff)."""
    out = {}
    for t in targets:
        s = data[t["column"]].dropna().astype(float)
        s, _ = zeros.trim_leading(s, {"target": t.get("target") or {}})   # zeros before the series starts
        tg.set_form(tg.spec(t.get("transform", "auto"), s))
        g = tg.growth(s)
        out[t["name"]] = g
    return out


def _granger(yb, ya, lags, dummy_q):
    """p-value and sign of 'A's past helps predict B'. yb, ya: aligned quarterly change series."""
    import statsmodels.api as sm
    df = pd.DataFrame({"y": yb})
    for k in range(1, lags + 1):
        df[f"b{k}"] = yb.shift(k)
    for k in range(1, lags + 1):
        df[f"a{k}"] = ya.shift(k)
    for q in dummy_q:
        if q in df.index:
            df[f"D_{q}"] = (df.index == q).astype(float)
    df = df.dropna()
    df = df.loc[:, (df.std() > 0) | (df.columns == "y")]
    a_cols = [c for c in df if c.startswith("a")]
    if len(df) < 4 * lags + 10 or not a_cols:
        return np.nan, 0, len(df)
    res = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit()
    R = np.zeros((len(a_cols), len(res.params)))
    for i, c in enumerate(a_cols):
        R[i, list(res.params.index).index(c)] = 1.0
    p = float(res.f_test(R).pvalue)
    return p, int(np.sign(res.params[a_cols].sum())), len(df)


def _reaches(edges, start, goal):
    """True if goal can be reached from start following edges {a: {b, ...}} (a -> b)."""
    seen, todo = set(), [start]
    while todo:
        n = todo.pop()
        if n == goal:
            return True
        if n in seen:
            continue
        seen.add(n)
        todo += list(edges.get(n, ()))
    return False


def resolve(scfg, data, dummy_quarters=(), log=print):
    """Set every target's `uses` from the config, the data or both (system.links).

    Args:
        scfg: system settings (its targets are updated in place for 'auto' and 'both').
        data: the system data, indexed by quarter (one column per target).
        dummy_quarters: quarters with their own dummy in the tests.

    Returns:
        DataFrame: one row per ordered pair: p-value, sign, decision and source (empty in 'config' mode).
    """
    mode = str(scfg.get("links", "config")).lower()
    targets = scfg["targets"]
    if mode == "config" or len(targets) < 2:
        return pd.DataFrame()
    if mode not in ("auto", "both"):
        raise ValueError(f"system.links must be config, auto or both, not '{mode}'")
    lags = int(scfg.get("link_lags", 2))
    alpha = float(scfg.get("link_alpha", 0.05))
    d = data.copy()
    d.index = pd.PeriodIndex(d.index.astype(str), freq="Q")
    G = _changes(d, targets, scfg.get("date_column", "date"))
    dq = [pd.Period(str(q), freq="Q") for q in (dummy_quarters or [])]
    names = [t["name"] for t in targets]

    tests = {}
    for a in names:
        for b in names:
            if a != b:
                ya, yb = G[a].align(G[b], join="inner")
                tests[(a, b)] = _granger(yb, ya, lags, dq)

    edges, rows = {}, []
    fixed = {}
    if mode == "both":                                # the config's links are kept as given
        for t in targets:
            for u in t.get("uses") or []:
                edges.setdefault(u["target"], set()).add(t["name"])
                fixed[(u["target"], t["name"])] = u
    cand = []
    for (a, b), (p, sg, n) in tests.items():
        if (a, b) in fixed:
            continue
        pb = tests[(b, a)][0]
        if not (p == p and p < alpha):
            why = "not significant" if p == p else "too little data"
        elif pb == pb and pb < alpha and pb < p:
            why = f"feedback both ways; {b} -> {a} is stronger (p {pb:.3f}), and the chain runs one way"
        else:
            cand.append((p, a, b, sg))
            continue
        rows.append({"from": a, "to": b, "p_value": p, "sign": sg, "obs": n, "link": "no", "source": "data",
                     "reason": why})
    for p, a, b, sg in sorted(cand):                  # strongest first; skip a link that closes a circle
        if _reaches(edges, b, a):
            rows.append({"from": a, "to": b, "p_value": p, "sign": sg, "obs": tests[(a, b)][2], "link": "no",
                         "source": "data", "reason": "would close a circle with stronger or configured links"})
            continue
        edges.setdefault(a, set()).add(b)
        rows.append({"from": a, "to": b, "p_value": p, "sign": sg, "obs": tests[(a, b)][2], "link": "yes",
                     "source": "data", "reason": f"{a}'s past helps predict {b} (p {p:.3f})"})
    for (a, b), u in fixed.items():
        p, sg, n = tests.get((a, b), (np.nan, 0, 0))
        rows.append({"from": a, "to": b, "p_value": p, "sign": int(u.get("sign", 0)), "obs": n, "link": "yes",
                     "source": "config", "reason": "given in the config" +
                     (f" (data: p {p:.3f})" if p == p else "")})

    for t in targets:                                 # write the links into each target's `uses`
        keep = list(t.get("uses") or []) if mode == "both" else []
        have = {u["target"] for u in keep}
        for r in rows:
            if r["link"] == "yes" and r["source"] == "data" and r["to"] == t["name"] and r["from"] not in have:
                keep.append({"target": r["from"], "sign": int(r["sign"]), "from_data": True})
        t["uses"] = keep
    T = pd.DataFrame(rows).sort_values(["link", "p_value"], ascending=[False, True]).reset_index(drop=True)
    log(f"System links ({mode}, Granger test with {lags} lags, alpha {alpha}): " +
        (", ".join(f"{r['from']} -> {r['to']}" + (" [config]" if r["source"] == "config" else f" (p {r['p_value']:.3f})")
                   for _, r in T[T["link"] == "yes"].iterrows()) or "no links"))
    return T
