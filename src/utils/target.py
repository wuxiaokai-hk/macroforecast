"""How the target series is modelled: one place for the transform, the rebuilt level and the error measure.

Forms (config: target.transform):

    dlog   y_t = ln(L_t) - ln(L_{t-1})                 balances, deposits, investment, prices: anything > 0
           level after h quarters: L_0 * exp(sum of y)  error: forecast level / actual level - 1   (a fraction)
    diff   y_t = L_t - L_{t-1}                         interest rates, spreads, rates of change, anything that
           level after h quarters: L_0 + sum of y         can be zero or negative
           error: (forecast level - actual level) / 100 (so that "x 100" gives the error in the target's units,
           e.g. percentage points for a rate; the *_pct columns then hold units, not percent)
    probit y_t = z_t - z_{t-1},  z = Phi^-1(p)          a rate between 0 and 1 (default, delinquency, charge-off
           (normal)                                      rates, utilisation, shares): p = L, or L / 100 when the
    logit  y_t = z_t - z_{t-1},  z = ln(p / (1 - p))    data is in percent (any value above 1). Forecasts stay
           (logistic)                                    inside 0-100%; a shock moves a high rate more than a low
           level after h quarters: Phi(z_0 + sum of y)   one (the Vasicek one-factor form for credit losses).
           error: forecast rate - actual rate as a fraction (x 100 = percentage points), whatever the data's
           units. Exact 0 or 1 are moved inside by target.bound_eps (see also the fractional response model).
    auto   dlog when every value is positive, else diff  (set diff, probit or logit yourself for a rate)

The pipeline uses one target per process, so the form is held here once Context has read the data.
Every function works on numpy arrays or pandas objects.
"""
import numpy as np

FORMS = ("dlog", "diff", "probit", "logit")
BOUNDED = ("probit", "logit")
NAMES = {"dlog": "log growth", "diff": "change", "probit": "probit (inverse normal)",
         "logit": "logit (inverse logistic)"}
_state = {"form": "dlog", "scale": 1.0, "eps": 1e-4, "s_ref": 0.0}


class Form(str):
    """A target form ('dlog', 'probit', ...) that also carries a rate's units and its 0/1 adjustment, so that
    switching between targets (a system, a panel) restores everything with set_form(form). Compares as a string."""

    def __new__(cls, form, scale=1.0, eps=1e-4):
        o = super().__new__(cls, str(form))
        o.scale, o.eps = float(scale), float(eps)
        return o

    def __reduce__(self):                          # pickles across worker processes
        return (Form, (str(self), self.scale, self.eps))


try:                                               # written to YAML configs as plain text ('probit')
    import yaml as _yaml
    for _d in (_yaml.SafeDumper, _yaml.Dumper):
        _d.add_representer(Form, lambda d, v: d.represent_str(str(v)))
except ImportError:                                # pragma: no cover
    pass


def set_form(form, scale=None, eps=None):
    """Set the target form for this run.

    Args:
        form: one of FORMS (a Form also sets its scale and eps). scale: probit/logit only - 100 when the data is
        in percent, 1 for fractions. eps: probit/logit only - how far exact 0 and 1 are moved inside (a fraction).
    """
    if form not in FORMS:
        raise ValueError(f"target.transform must be one of {FORMS} or auto, not {form!r}")
    _state["form"] = str(form)
    scale = getattr(form, "scale", None) if scale is None else scale
    eps = getattr(form, "eps", None) if eps is None else eps
    if scale is not None:
        _state["scale"] = float(scale)
    if eps is not None:
        _state["eps"] = float(eps)


def form():
    """The current target form (a Form: a string that also carries the rate's scale and eps)."""
    return Form(_state["form"], _state["scale"], _state["eps"])


def spec(requested, level, eps=1e-4):
    """resolve() plus the settings a probit/logit target needs, as one Form (use it wherever a target's form is
    stored for later, e.g. in a system or a panel)."""
    f = resolve(requested, level)
    return Form(f, rate_scale(level) if f in BOUNDED else 1.0, eps)


def is_log():
    """True for dlog targets (levels in logs, errors in percent)."""
    return _state["form"] == "dlog"


def is_bounded():
    """True for probit and logit targets (a rate between 0 and 1, modelled on the z scale)."""
    return _state["form"] in BOUNDED


def scale():
    """100 when a probit/logit target is in percent, else 1."""
    return _state["scale"]


def rate_scale(level):
    """The units of a rate: 1 when every value is within 0-1, 100 when within 0-100 (percent).

    Raises:
        ValueError: a negative value, or a value above 100.
    """
    v = np.asarray(level, float)
    v = v[np.isfinite(v)]
    lo, hi = (float(v.min()), float(v.max())) if len(v) else (0.0, 0.0)
    if lo < 0 or hi > 100:
        raise ValueError(f"probit and logit need a rate between 0 and 1 (or 0 and 100 in percent); the target "
                         f"ranges from {lo:g} to {hi:g}. Use dlog for a balance, or the log of a ratio above 1")
    return 1.0 if hi <= 1 else 100.0


def resolve(requested, level):
    """The form to use: 'dlog', 'diff', 'probit', 'logit', or auto (dlog if every value is positive).

    Args:
        requested: config value (dlog, diff, probit, logit, auto or None). level: the target series.
    """
    r = (requested or "auto").lower()
    r = {"normal": "probit", "inverse_normal": "probit", "logistic": "logit"}.get(r, r)
    if r == "auto":
        return "dlog" if float(np.nanmin(np.asarray(level, float))) > 0 else "diff"
    if r == "dlog" and float(np.nanmin(np.asarray(level, float))) <= 0:
        raise ValueError("target.transform is dlog but the target has values <= 0: use diff")
    if r in BOUNDED:
        rate_scale(level)                          # checks the range
    return r


def _z(p):
    """Rate (fraction) -> z, with exact 0 and 1 moved inside by eps."""
    e = _state["eps"]
    p = np.clip(p, e, 1 - e)
    if _state["form"] == "probit":
        from scipy.special import ndtri
        return ndtri(p)
    return np.log(p / (1 - p))


def _p(z):
    """z -> rate (fraction)."""
    if _state["form"] == "probit":
        from scipy.special import ndtr
        return ndtr(z)
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def growth(level):
    """Quarterly change of the target in the model's form (pandas Series in, Series out)."""
    if is_bounded():
        return state(level).diff()
    return np.log(level).diff() if is_log() else level.diff()


def change(new, old):
    """One quarter's change from old to new (used to remove inorganic events)."""
    if is_bounded():
        return state(new) - state(old)
    return np.log(new / old) if is_log() else new - old


def state(level):
    """The level in the space where changes add up: ln(L) for dlog, L for diff, z for probit/logit."""
    if is_bounded():
        z = _z(np.asarray(level, float) / _state["scale"])
        if hasattr(level, "index"):
            import pandas as pd
            return pd.Series(z, index=level.index, name=getattr(level, "name", None))
        return z
    return np.log(level) if is_log() else level


def from_state(s):
    """Inverse of state()."""
    if is_bounded():
        v = _p(np.asarray(s, float)) * _state["scale"]
        if hasattr(s, "index"):
            import pandas as pd
            return pd.Series(v, index=s.index, name=getattr(s, "name", None))
        return v
    return np.exp(s) if is_log() else s


def set_reference(s_ref):
    """The state at the end of history: the starting point when an error is asked for without one."""
    _state["s_ref"] = float(s_ref)


def path(L0, changes):
    """Level after each quarter, starting from L0 and adding up the changes."""
    c = np.cumsum(np.asarray(changes, float))
    if is_bounded():
        return from_state(state(np.asarray(L0, float)) + c)
    return L0 * np.exp(c) if is_log() else L0 + c


def level_after(L0, total_change):
    """Level after a total change (scalar or array)."""
    if is_bounded():
        return from_state(state(np.asarray(L0, float)) + total_change)
    return L0 * np.exp(total_change) if is_log() else L0 + total_change


def error(cum_forecast, cum_actual, s0=None):
    """Level error from cumulated changes: a fraction for dlog, units / 100 for diff (see the module note).

    probit/logit: the rate's error as a fraction (x 100 = percentage points), from the starting state s0
    (the z of the level at the forecast origin; the end of history when not given).
    """
    d = np.asarray(cum_forecast, float) - np.asarray(cum_actual, float)
    if is_bounded():
        z0 = _state["s_ref"] if s0 is None else np.asarray(s0, float)
        return _p(z0 + np.asarray(cum_forecast, float)) - _p(z0 + np.asarray(cum_actual, float))
    return np.exp(d) - 1 if is_log() else d / 100.0


def step_formula():
    """How the level follows from the modelled change g(t), as one line for formula pages."""
    f = _state["form"]
    if f == "dlog":
        return "L(t) = L(t-1) × exp(g(t))"
    if f == "diff":
        return "L(t) = L(t-1) + g(t)"
    back = "Φ(z(t))" if f == "probit" else "1 / (1 + exp(-z(t)))"
    return f"z(t) = z(t-1) + g(t),  L(t) = {back}{' × 100' if _state['scale'] == 100 else ''}"


def g_definition():
    """What g(t) is, for symbol notes."""
    f = _state["form"]
    if f == "dlog":
        return "g(t) = ln(L(t) / L(t-1)), quarterly growth of the target (log)"
    if f == "diff":
        return "g(t) = L(t) - L(t-1), quarterly change of the target, in its own units"
    return (f"g(t) = z(t) - z(t-1), z = {state_name()}: the quarterly change of the target's "
            f"{'inverse-normal' if f == 'probit' else 'logit'} value (the rate stays within 0-100%)")


def state_name(L="L"):
    """How the modelled level is written: ln L, L, Phi^-1(L) or logit(L)."""
    f = _state["form"]
    p = L if _state["scale"] == 1 else f"{L}/100"
    return {"dlog": f"ln {L}", "diff": L, "probit": f"Φ⁻¹({p})", "logit": f"logit({p})"}[f]


def pct(g):
    """A quarter's change for display: % for dlog, units for diff."""
    return (np.exp(g) - 1) * 100 if is_log() else g


def annualised(g):
    """Four quarters of the same change: % a year for dlog, units a year for diff."""
    return (np.exp(4 * g) - 1) * 100 if is_log() else 4 * g


def growth_display(g):
    """A change in the model's form as shown in tables: log points x 100 for dlog, units for diff."""
    return np.asarray(g, float) * 100 if is_log() else np.asarray(g, float)


def units():
    """What the *_pct error columns and growth columns hold."""
    if is_bounded():
        return "percentage points"
    return "%" if is_log() else "target units"


def describe():
    """One line for logs and reports."""
    if is_bounded():
        z = state_name("L_t")
        return (f"{NAMES[form()]}: z_t = {z}, modelled as z_t - z_t-1; the rate stays within 0-"
                f"{'100%' if scale() == 100 else '1'}; errors in percentage points of the rate")
    return ("log growth: ln(L_t) - ln(L_t-1); errors in % of the level" if is_log() else
            "change: L_t - L_t-1; errors in the target's units (e.g. percentage points)")


def from_display(v):
    """Inverse of growth_display()."""
    return np.asarray(v, float) / 100 if is_log() else np.asarray(v, float)


def per_year(mean_change):
    """Average quarterly change -> per year: percentage points of growth for dlog, units for diff."""
    return mean_change * 400 if is_log() else mean_change * 4


def target_deflator(mdf, deflator, index):
    """ln(price index) used to put the target in real terms in long-run relations (ECM, levels ARDL).

    A diff target (a rate) is not deflated: the column is 0, so the long run is in the target's own units.
    """
    import pandas as pd
    if not is_log() or not deflator or deflator not in mdf.columns:
        return pd.Series(0.0, index=index)
    return np.log(mdf[deflator]).reindex(index)
