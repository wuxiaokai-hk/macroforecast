"""
The process story of a system run: how several related targets were forecast together, as an HTML page and a
PowerPoint deck (the same writers and themes as the single-target story, src/reporting/process_story.py).

It reads outputs/<run>/system/ (and the system config for the targets' history) and tells: the targets, how they
are linked, each target's own model (the chain), the system models compared, the joint backtest, the overall
recommendation (src/system/recommend.py), the scenarios of every target under the recommended model, the ratios
and the limits. Each target's own story (selection, drivers, diagnostics) is built from its own folder,
outputs/<run>/targets/<name>/, as for a single target.
"""
import os

import numpy as np
import pandas as pd

from . import process_story as PS
from .process_story import C, plt

METHOD_ORDER = ["Chain", "Chain, reconciled", "SUR chain", "Selected structure (SUR)", "BVARX", "BVARX (all targets)",
                "VECM", "Chain, actual inputs"]


class SystemStory:
    """Reads a system run and builds its sections.

    Args:
        raw: the system config (as written). out: the run's folder (outputs/<run>). charts: folder for the PNGs.
    """

    def __init__(self, raw, out, charts):
        self.raw, self.out, self.sd, self.charts = raw, out, os.path.join(out, "system"), charts
        os.makedirs(charts, exist_ok=True)
        PS._style()
        self.sections, self.warnings = [], []

    add = PS.Story.add
    fig = PS.Story.fig
    save = PS.Story.save

    def read(self, name):
        f = os.path.join(self.sd, name)
        return pd.read_csv(f) if os.path.exists(f) and os.path.getsize(f) else pd.DataFrame()

    # ------------------------------------------------------------------------------------------------ reading
    def load(self):
        from ..system import recommend as R
        from ..utils.io import read_table, to_quarters
        sc = self.raw["system"]
        self.T = [t for t in sc.get("targets") or []]
        self.names = [t["name"] for t in self.T]
        self.label = {t["name"]: t.get("label") or t["name"].replace("_", " ") for t in self.T}
        self.form = {t["name"]: t.get("transform") or t.get("form") or "dlog" for t in self.T}
        self.chain = self.read("0_chain.csv")
        if len(self.chain):
            self.form.update(dict(zip(self.chain["target"], self.chain["form"])))
            self.names = list(self.chain["target"]) + [n for n in self.names if n not in set(self.chain["target"])]
        self.unit = {n: ("pp" if self.form.get(n) == "diff" else "%") for n in self.names}
        self.LB = self.read("1_system_leaderboard.csv")
        self.col = self.LB["ranked_on"].iloc[0] if len(self.LB) else "avg_1_8"
        self.HM = int(self.col.split("_")[-1])
        self.rec_t, self.rec = R.load(self.sd, self.raw)
        self.REC = self.rec.get("recommended", "Chain")
        self.paths = self.read("4_scenario_paths.csv")
        self.hist = {}
        try:
            proj = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            for root in (os.getcwd(), proj, self.raw.get("_dir") or proj):
                f = os.path.join(root, sc["data"])
                if os.path.exists(f):
                    d = read_table(f)
                    q = to_quarters(d[sc.get("date_column", "date")])
                    for t in self.T:
                        if t.get("column") in d:
                            s = pd.Series(pd.to_numeric(d[t["column"]], errors="coerce").values, index=q).dropna()
                            self.hist[t["name"]] = s
                    break
        except Exception as e:
            self.warnings.append(f"history: {e}")

    def build(self):
        self.load()
        for f in (self.s_title, self.s_question, self.s_targets, self.s_links, self.s_chain, self.s_chain_equations,
                  self.s_methods, self.s_backtest, self.s_by_target, self.s_overall, self.s_joint_equations,
                  self.s_financial,
                  self.s_by_horizon, self.s_oos,
                  self.s_structure, self.s_sur, self.s_vecm, self.s_scenarios, self.s_fan, self.s_ratios,
                  self.s_reconcile, self.s_limits, self.s_next):
            try:
                f()
            except Exception as e:                    # one missing table never stops the story
                self.warnings.append(f"{f.__name__[2:]}: {type(e).__name__}: {e}")
        return self.sections

    def e(self, v, t):
        return "-" if v is None or v != v else f"{v:.2f}{'%' if self.unit.get(t) == '%' else ' pp'}"

    # ------------------------------------------------------------------------------------------------ sections
    def s_title(self):
        h = [s for s in self.hist.values() if len(s)]
        span = f"{min(s.index[0] for s in h)} to {max(s.index[-1] for s in h)}" if h else "-"
        self.add("", f"How the {len(self.names)} related targets were forecast together",
                 f"System run '{self.raw.get('run_name', '')}': "
                 + ", ".join(self.label[n] for n in self.names) + ".", kind="title",
                 numbers=[("Targets", str(len(self.names))), ("History", span),
                          ("System models compared", str(self.LB["method"].nunique()) if len(self.LB) else "-"),
                          ("Recommended", self.REC)])

    def s_question(self):
        self.add("1. The question", "Why forecast them together",
                 "The targets move together: a forecast of each on its own can be inconsistent with the others.",
                 what=["Each target is a series of the same institution (balances, rates). Some drive others: a "
                       "higher mortgage rate slows mortgage growth, new loans create deposits."],
                 why=["Forecast separately, the targets can tell incompatible stories (deposits growing while the "
                      "loans that create them shrink). A system makes the scenarios consistent and lets each target "
                      "use what is known about the others."],
                 result=[f"{len(self.names)} targets; {self.LB['method'].nunique() if len(self.LB) else 0} ways of "
                         "forecasting them together were compared on the same backtest; one is recommended for all."])

    def s_targets(self):
        n = len(self.names)
        if not self.hist:
            return
        cols = 2 if n > 1 else 1
        rows_ = int(np.ceil(n / cols))
        f, axs = plt.subplots(rows_, cols, figsize=(10, 2.6 * rows_), squeeze=False)
        for ax, t in zip(axs.flat, self.names):
            s = self.hist.get(t)
            if s is None:
                ax.axis("off")
                continue
            ax.plot(s.index.astype(str), s.values, color=C["navy"], lw=1.6)
            ax.set_title(self.label[t], loc="left", fontsize=10)
            ax.set_xticks(range(0, len(s), max(1, len(s) // 5)))
            ax.tick_params(axis="x", labelsize=7, rotation=0)
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        p = os.path.join(self.charts, "system_targets.png")
        tab = pd.DataFrame([{"Target": self.label[t], "Modelled as": "quarterly change (pp)" if self.form.get(t) == "diff"
                             else "quarterly log growth (%)",
                             "History": f"{self.hist[t].index[0]} to {self.hist[t].index[-1]}" if t in self.hist else "-",
                             "Last value": f"{self.hist[t].iloc[-1]:,.2f}" if t in self.hist else "-"}
                            for t in self.names])
        self.add("2. The targets", f"{n} targets, each with its own history",
                 "Balances are modelled as growth (errors in %), rates as changes (errors in percentage points).",
                 what=["Each target keeps its own form: log growth for balances, quarterly change for rates."],
                 read="One panel per target: its actual history.", chart=self.save(f, p), table=tab)

    def s_links(self):
        L = self.read("0_target_links.csv")
        mode = self.raw["system"].get("links", "config")
        if L.empty:
            uses = [(t["name"], u.get("target")) for t in self.T for u in t.get("uses") or []]
            if not uses:
                return
            self.add("3. Links", "Which target feeds which: set in the configuration",
                     f"{len(uses)} link(s) given in the system config.",
                     result=[f"{b} -> {a}" for a, b in uses])
            return
        yes = L[L["link"] == "yes"]
        tab = L.assign(p_value=L["p_value"].round(3)).rename(columns={"from": "From", "to": "To", "p_value": "p",
                                                                       "sign": "Sign", "link": "Kept", "source": "Source"})
        self.add("3. Links", f"Which target feeds which: {len(yes)} link(s) found",
                 "A target is offered as a driver of another when its past changes help predict the other's.",
                 what=[f"Mode: {mode}. For every pair, an F-test of the other target's lagged changes "
                       f"(lags 1-{self.raw['system'].get('link_lags', 2)}); a link needs p below "
                       f"{self.raw['system'].get('link_alpha', 0.05)}. The stronger direction is kept; circles are cut."],
                 why=["The order of the chain follows the links: a target comes after the ones it uses."],
                 result=[f"{r['from']} -> {r['to']} (p {r['p_value']:.3f})" for _, r in yes.iterrows()] or ["No link."],
                 read="These are predictive links, not proof of causation: review them.",
                 table=tab[[c for c in ("From", "To", "p", "Sign", "Kept", "Source") if c in tab]].head(20))

    def s_chain(self):
        if self.chain.empty:
            return
        tab = self.chain.rename(columns={"order": "#", "target": "Target", "form": "Form", "uses": "Uses",
                                         "best_model": "Its recommended model", "drivers": "Drivers"})
        tab["Uses"] = tab["Uses"].fillna("-")
        tab["Drivers"] = tab["Drivers"].fillna("").map(lambda x: x if len(str(x)) < 90 else str(x)[:87] + "...")
        lk = self.read("6_links.csv")
        self.add("4. Each target's own model", "The chain: every target's own recommended model, in order",
                 "Each target runs the complete single-target process; earlier targets are candidate drivers.",
                 what=["Each target selects its drivers from the macro data (and the earlier targets it may use), "
                       "compares its models and recommends one, exactly as a single target does.",
                       "Forecasting the chain: the first target from the macro scenario, the next ones with the "
                       "earlier targets' forecasts as inputs."],
                 result=list(lk["reading"].map(lambda x: str(x)[:220])) if len(lk) else [],
                 read="Each target's own story (drivers, tests, diagnostics) is in its folder targets/<name>/.",
                 table=tab)

    # ---------------------------------------------------------------------------------------- the equations
    def _formula(self, name):
        """A target's recommended formula from targets/<name>/formula/: (model, equation lines, notes, terms)."""
        d = os.path.join(self.out, "targets", name, "formula")
        f = os.path.join(d, "formula.md")
        if not os.path.exists(f):
            return None
        md = open(f, encoding="utf-8").read()
        head = next((ln for ln in md.splitlines() if ln.startswith("# ")), "")
        model = head.split(":", 1)[1].strip() if ":" in head else head.lstrip("# ").strip()
        eq = md.split("```")[1].strip().splitlines() if md.count("```") >= 2 else []
        est = next((ln.strip() for ln in md.splitlines() if ln.strip().startswith("Estimated on")), "")
        terms = pd.DataFrame()
        tf = os.path.join(d, "1_terms.csv")
        if os.path.exists(tf) and os.path.getsize(tf):
            t = pd.read_csv(tf)
            cols = [c for c in ("symbol", "coefficient", "definition", "meaning") if c in t]
            terms = t[cols].copy()
            if "coefficient" in terms:
                terms["coefficient"] = terms["coefficient"].map(lambda v: f"{v:.4g}" if isinstance(v, (int, float)) else v)
            terms = terms.rename(columns={"symbol": "Symbol", "coefficient": "Coefficient", "definition": "Definition",
                                          "meaning": "Meaning"})
        return {"model": model, "eq": [ln.strip() for ln in eq if ln.strip()], "est": est, "terms": terms}

    def s_chain_equations(self):
        """One slide per target: the equation of its own recommended model, as used in the chain."""
        tdir = os.path.join(self.out, "targets")
        if not os.path.isdir(tdir):
            return
        names = [n for n in self.names if os.path.isdir(os.path.join(tdir, n))] + \
                [n for n in sorted(os.listdir(tdir)) if n not in self.names and os.path.isdir(os.path.join(tdir, n))]
        chain_model = dict(zip(self.chain["target"], self.chain["best_model"])) if len(self.chain) else {}
        for i, n in enumerate(names):
            F = self._formula(n)
            if not F or not F["eq"]:
                continue
            notes = []
            cm = chain_model.get(n)
            if cm and cm != F["model"]:
                notes.append(f"The chain uses {cm}, which has no written formula; this is the best model that "
                             "has one.")
            if any("SYS." in str(v) for v in F["terms"].astype(str).values.ravel()) if len(F["terms"]) else False:
                notes.append("SYS.<name> terms are other targets of the system: in the chain they are those "
                             "targets' forecasts.")
            tot = n not in set(self.chain["target"]) if len(self.chain) else False
            self.add("4. Each target's own model",
                     f"{self.label.get(n, n)}: the estimated equation" + (" (a total)" if tot else ""),
                     F["model"],
                     what=[f"Model: {F['model']}."],
                     result=F["eq"] + ([F["est"]] if F["est"] else []) + notes,
                     read="g(t) is the quarterly change in the model's form (log growth for balances, the change for "
                          "rates); L(t) the level. Each symbol is defined in the table. The live version is "
                          f"targets/{n}/formula/recommended_model_calculator.xlsx.",
                     table=F["terms"][[c for c in ("Symbol", "Coefficient", "Meaning") if c in F["terms"]]]
                     if len(F["terms"]) else None)

    JOINT = {"SUR chain": ("7b_sur_coefficients.csv", "estimated jointly (SUR)"),
             "Selected structure (SUR)": ("7g_structure_coefficients.csv", "the selected structure, estimated jointly"),
             "VECM": ("7d_vecm_coefficients.csv", "a vector error-correction model"),
             "BVARX": ("7_bvarx_coefficients.csv", "a Bayesian VAR with the macro drivers"),
             "BVARX (all targets)": ("7_bvarx_coefficients.csv", "a Bayesian VAR with the macro drivers")}

    def s_joint_equations(self):
        """When a joint model is recommended: its estimated equations, one slide per target."""
        rec = str(self.REC).replace(", reconciled", "")
        if rec not in self.JOINT:
            return
        f, what = self.JOINT[rec]
        K = self.read(f)
        if K.empty or "equation" not in K:
            return
        cc = "coef" if "coef" in K else "coefficient"
        for n, g in K.groupby("equation", sort=False):
            g = g.copy()
            g["_abs"] = g[cc].abs() * (g["term"].astype(str) != "constant")
            const = g.loc[g["term"].astype(str) == "constant", cc]
            rest = g[g["term"].astype(str) != "constant"].sort_values("_abs", ascending=False)
            dummy = rest["term"].astype(str).str.match(r"^D_\d{4}Q[1-4]$")   # one-quarter dummies: named at the end
            nd = int(dummy.sum())
            rest = rest[~dummy]
            form = self.form.get(n, "dlog")
            lhs = "Δln L(t)" if form == "dlog" else "ΔL(t)"
            parts = [f"{float(const.iloc[0]):.4g}"] if len(const) else []
            for _, r in rest.head(8).iterrows():
                c = float(r[cc])
                parts.append(f"{'-' if c < 0 else '+'} {abs(c):.4g}·[{r['term']}]")
            eq = f"{lhs} = " + " ".join(parts).lstrip("+ ") + (" + ..." if len(rest) > 8 else "") + \
                (f" + {nd} one-quarter dummies (D_2020Q2 ...)" if nd else "")
            tab = g.drop(columns=["_abs"])
            keep = [c for c in ("term", cc, "std_err", "t") if c in tab]
            tab = tab[keep].rename(columns={"term": "Term", cc: "Coefficient", "std_err": "Std. error", "t": "t"})
            for c in ("Coefficient", "Std. error", "t"):
                if c in tab:
                    tab[c] = tab[c].map(lambda v: f"{v:.4g}" if isinstance(v, (int, float)) and v == v else "")
            smp = g["sample"].iloc[0] if "sample" in g else ""
            self.add("7. Results", f"{self.label.get(n, n)}: its equation in the recommended {rec}",
                     f"The recommended system model is {what}.",
                     result=[eq] + ([f"Estimated on {smp}."] if smp else []) +
                            ([f"{len(rest) - 8} smaller terms are in the table and in system/{f}."] if len(rest) > 8 else []),
                     read="Each [term] is a series in a stationary form (its name says the transform and the lag); "
                          "SYS.<name> is another target. The largest terms are written in the equation; all are in "
                          f"the table and in system/{f}.",
                     table=tab)

    def s_financial(self):
        """What the financial variables add, target by target (system/9_financial_value.csv)."""
        F = self.read("9_financial_value.csv")
        if F.empty:
            return
        cols = sorted({c.strip() for v in F["financial_variables"].fillna("") for c in str(v).split(",") if c.strip()})
        ch = pd.to_numeric(F["change_pct"], errors="coerce")
        helped = F.loc[ch < -2, "target"].tolist()
        hurt = F.loc[ch > 2, "target"].tolist()
        head = (f"Your financial variables help {len(helped)} of {len(F)} targets" if helped else
                "Your financial variables add little to any target")
        tab = pd.DataFrame({
            "Target": F["target"].map(lambda n: self.label.get(n, n)),
            "Macro drivers": [f"{v:.3f}{u}" if v == v else "-" for v, u in zip(F["macro_direct"], F["units"])],
            "+ financial": [f"{v:.3f}{u}" if v == v else "-" for v, u in zip(F["macro_plus_financial"], F["units"])],
            "Financial only": [f"{v:.3f}{u}" if v == v else "-" for v, u in zip(F["financial_only"], F["units"])],
            "Change": [f"{v:+.1f}%" if v == v else "-" for v in ch]})
        if "selected" in F:
            tab.insert(1, "Selected", F["selected"].fillna("").astype(str).str.replace(r" \([^)]*\)", "", regex=True))
        f, ax, p = self.fig("system_financial_value", 8, 0.9 + 0.3 * len(F))
        y = np.arange(len(F))
        ax.barh(y, ch.fillna(0).values, color=[C["green"] if v < -2 else C["red"] if v > 2 else C["grey"]
                                                for v in ch.fillna(0).values])
        ax.set_yticks(y)
        ax.set_yticklabels(tab["Target"], fontsize=9)
        ax.axvline(0, color=C["ink"], lw=0.8)
        ax.invert_yaxis()
        ax.set_xlabel("change in error with the financial variables (%): below 0 = more accurate", fontsize=9)
        self.add("7. Results", head,
                 "Each target's direct model with and without your financial variables: the difference is what they "
                 "add beyond the macro data.",
                 what=[f"Financial variables: {', '.join(cols)} (never a target's own series); for each target "
                       "and horizon they are selected like the macro drivers (screen, best form, clusters) and all that "
                       "are significant together are kept.",
                       "For every target, three benchmark models: its macro drivers alone, with the financial "
                       "variables, and the financial variables alone (one regression per horizon, the financial "
                       "variables' values at the forecast origin, so the backtest is honest)."],
                 result=([f"More accurate with them: {', '.join(self.label.get(n, n) for n in helped)}."] if helped else [])
                        + ([f"Less accurate with them: {', '.join(self.label.get(n, n) for n in hurt)}."] if hurt else [])
                        + ["They stay out of the recommended models: they have no scenario paths. Where they help, "
                           "consider making them targets of the system, so they get a forecast in every scenario."],
                 read="Errors are the direct models' average backtest errors over the horizon (% for balances, pp for "
                      "rates). Each target's details: targets/<name>/comparison/15_financial_value.csv.",
                 chart=self.save(f, p), table=tab)

    def s_methods(self):
        from ..system.recommend import DESCRIBE
        ms = [m for m in METHOD_ORDER if len(self.LB) and m in set(self.LB["method"])] + \
             [m for m in (self.LB["method"].unique() if len(self.LB) else []) if m not in METHOD_ORDER]
        tab = pd.DataFrame([{"System model": m, "What it does": DESCRIBE.get(m, "the forecast of a total, on its own"
                                                                             if m == "Total model" else
                                                                             "the chain with the earlier targets' actual "
                                                                             "values (a check, not a forecast)"
                                                                             if m == "Chain, actual inputs" else "")}
                            for m in ms])
        self.add("5. System models", f"{len(ms)} ways of forecasting the targets together",
                 "From the simplest (the chain) to models estimated jointly.",
                 why=["Joint estimation can use the correlation of the targets' surprises (SUR), shared dynamics "
                      "(VAR) or long-run relations between their levels (VECM). Each adds structure; the backtest "
                      "shows whether it pays."], table=tab)

    def s_backtest(self):
        self.add("6. Testing", "The joint backtest: every system model from the same origins",
                 f"At each origin, every model forecasts every target 1 to {self.HM} quarters ahead; the error is "
                 "compared with what happened.",
                 what=["Coefficients are re-estimated at each refit origin; the drivers were chosen on all history "
                       "(as in each target's own backtest), so the errors are somewhat optimistic for every model.",
                       f"Error: average absolute error over 1 to {self.HM} quarters, in % of the balance for balances "
                       "and in percentage points for rates; one-off quarters left out."])

    def _ratio_frame(self):
        if self.rec_t is None or self.rec_t.empty:
            return pd.DataFrame()
        cols = [c for c in self.rec_t.columns if c.startswith("ratio_")]
        R = self.rec_t.set_index("method")[cols]
        R.columns = [c[len("ratio_"):] for c in cols]
        return R

    def s_by_target(self):
        R = self._ratio_frame()
        if R.empty:
            return
        R = R.drop(index=[m for m in ("Chain, actual inputs",) if m in R.index])
        ms = [m for m in METHOD_ORDER if m in R.index] + [m for m in R.index if m not in METHOD_ORDER]
        tg = list(R.columns)
        f, ax, p = self.fig("system_ratios", 10, 4.6)
        w = 0.8 / max(1, len(ms))
        x = np.arange(len(tg))
        pal = [C["navy"], C["teal"], C["gold"], C["green"], C["purple"], C["red"], C["orange"], C["grey"]]
        for i, m in enumerate(ms):
            ax.bar(x + i * w - 0.4 + w / 2, R.loc[m, tg].values, w, label=m, color=pal[i % len(pal)],
                   edgecolor=C["ink"] if m == self.REC else "none", linewidth=1.2 if m == self.REC else 0)
        ax.axhline(1, color=C["ink"], lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([self.label.get(t, t) for t in tg], fontsize=8.5)
        ax.set_ylabel("error / Chain's error")
        ax.set_title("Each system model's error on each target, relative to the Chain (below 1 = better)", loc="left")
        ax.legend(fontsize=7.5, ncol=3)
        W = self.LB[(self.LB["test"] == "backtest") & self.LB["target"].isin(tg)].pivot_table(
            index="method", columns="target", values=self.col, aggfunc="first").reindex(ms)
        tab = W.reset_index().rename(columns={"method": "System model"})
        for t in tg:
            if t in tab:
                tab[t] = [self.e(v, t) for v in tab[t]]
        best = self.rec.get("best_per_target", {})
        self.add("7. Results", "Accuracy on each target",
                 "No single system model is best on every target: that is why the choice is made overall.",
                 result=[f"Most accurate on {self.label.get(t, t)}: {m}" for t, m in best.items()],
                 read="Bars below the line beat the Chain on that target; the outlined bars are the recommended model.",
                 chart=self.save(f, p), table=tab,
                 table_note=f"Average error over 1-{self.HM} quarters (backtest).")

    def s_overall(self):
        if self.rec_t is None or self.rec_t.empty:
            return
        T = self.rec_t.copy()
        tab = pd.DataFrame({"Rank": T["rank"], "System model": T["method"],
                            "Overall vs Chain": T["overall_vs_chain"].map(lambda v: f"{v:.3f}"),
                            "Better on": [f"{b} of {len(self.rec['targets'])}" for b in T["better_than_chain_on"]],
                            "Worst target": [f"{w} ({r:.2f})" if w and isinstance(w, str) else "-"
                                             for w, r in zip(T["worst_target"].fillna(""), T["worst_ratio"])],
                            "Candidate": ["yes" if e else f"no: {r}" for e, r in zip(T["eligible"], T["reason"].fillna(""))]})
        f, ax, p = self.fig("system_overall", 9, 3.8)
        t2 = T[T["method"] != "Chain, actual inputs"].iloc[::-1]
        ax.barh(t2["method"], t2["overall_vs_chain"],
                color=[C["green"] if m == self.REC else (C["teal"] if e else C["grey"])
                       for m, e in zip(t2["method"], t2["eligible"])])
        ax.axvline(1, color=C["ink"], lw=1)
        ax.axvline(1 - self.rec.get("tolerance", 0.02), color=C["gold"], lw=1, ls="--")
        ax.set_title("Overall: geometric mean of the error ratios across targets (below 1 = better than the Chain)",
                     loc="left", fontsize=10)
        self.add("7. Results", f"Recommended for the whole system: {self.REC}", self.rec.get("why", ""),
                 what=["Each model's error on a target is divided by the Chain's error on that target, so balances "
                       "(%) and rates (pp) are comparable; the overall score is the geometric mean across targets "
                       + ("(weights: " + ", ".join(f"{k} {v:g}" for k, v in self.rec["weights"].items()) + ")"
                          if len(set(self.rec.get("weights", {}).values())) > 1 else "(equal weights)") + "."],
                 why=["One model forecasts all targets: mixing models target by target would break the links and "
                      "totals between them.",
                      f"A challenger must beat the Chain overall by more than {self.rec.get('tolerance', 0.02) * 100:.0f}% "
                      f"and be at most {self.rec.get('max_worse', 0.25) * 100:.0f}% worse on any target; otherwise "
                      "the Chain, the simplest, is kept."],
                 numbers=[("Recommended", self.REC), ("Basis", "joint backtest")],
                 read="Green: recommended; grey: not a candidate (see the table); dashed line: the tolerance.",
                 chart=self.save(f, p), table=tab)

    def s_by_horizon(self):
        B = self.read("2_by_horizon.csv")
        if B.empty:
            return
        B = B[B["test"] == "backtest"]
        ms = [m for m in dict.fromkeys(["Chain", self.REC]) if m in set(B["method"])]
        n = len(self.names)
        cols = 2 if n > 1 else 1
        rows_ = int(np.ceil(n / cols))
        f, axs = plt.subplots(rows_, cols, figsize=(10, 2.5 * rows_), squeeze=False)
        for ax, t in zip(axs.flat, self.names):
            for m, c in zip(ms, (C["grey"], C["green"])):
                d = B[(B["target"] == t) & (B["method"] == m)].sort_values("horizon_q")
                ax.plot(d["horizon_q"], d["MAPE_exCOVID"], marker="o", ms=3, color=c, label=m)
            ax.set_title(f"{self.label.get(t, t)} ({self.unit.get(t)})", loc="left", fontsize=9.5)
            ax.tick_params(labelsize=7.5)
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=7.5)
        p = os.path.join(self.charts, "system_by_horizon.png")
        self.add("7. Results", "Error by horizon", "Errors grow with the horizon; the gap between models can change sign.",
                 read="Average absolute error at each horizon (backtest), the recommended model against the Chain.",
                 chart=self.save(f, p))

    def s_oos(self):
        g = self.rec.get("chain_oos_vs_backtest") or {}
        if not g:
            self.add("7. Results", "Out-of-sample test: not run",
                     "The system's out-of-sample test re-selects every target at every origin; it was not run.",
                     read="Run the system with the out-of-sample test for an honest error of the chain.")
            return
        self.add("7. Results", "Out-of-sample: the chain with drivers re-chosen at every origin",
                 "The honest error, against the backtest's optimistic one.",
                 result=[f"{self.label.get(t, t)}: out-of-sample error {v:.2f}x the backtest's" for t, v in g.items()],
                 read="A ratio well above 1 means the backtest flatters the chosen drivers.")

    def s_structure(self):
        X = self.read("7h_structure_cross_target_effects.csv")
        if X.empty:
            return
        X = X.assign(coef=X["coef"].round(4), t=X["t"].round(2)).rename(columns={"equation": "Target", "term": "Driver"})
        self.add("8. How the targets affect each other", "Selected structure: the other targets' past values chosen",
                 "Each target chose drivers among the macro data and the other targets' past values.",
                 result=[f"{r['Target']}: {r['Driver']} (coef {r['coef']}, t {r['t']})" for _, r in X.iterrows()][:8],
                 read="SYS.<name> is another target's level; only past quarters are used, so feedback both ways is "
                      "allowed and the targets are forecast together, quarter by quarter.",
                 table=X[["Target", "Driver", "coef", "t"]])

    def s_sur(self):
        Cm = self.read("7c_sur_residual_correlation.csv")
        if Cm.empty:
            return
        M = Cm.set_index(Cm.columns[0])
        f, ax, p = self.fig("system_sur_corr", 6.5, 5)
        im = ax.imshow(M.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels(M.columns, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(M.index)))
        ax.set_yticklabels(M.index, fontsize=8)
        for i in range(len(M.index)):
            for j in range(len(M.columns)):
                ax.text(j, i, f"{float(M.values[i, j]):.2f}", ha="center", va="center", fontsize=7.5)
        ax.grid(False)
        f.colorbar(im, ax=ax, fraction=0.04)
        ax.set_title("Correlation of the targets' surprises", loc="left")
        off = M.values[~np.eye(len(M), dtype=bool)].astype(float)
        self.add("8. How the targets affect each other", "Surprises move together (SUR)",
                 f"Largest correlation between two targets' surprises: {np.nanmax(np.abs(off)):.2f}." if len(off) else "",
                 what=["The SUR chain estimates the chain's equations jointly; the fan charts draw the targets' "
                       "surprises together, with this correlation."],
                 read="Near 0: the targets' unexpected moves are unrelated; joint estimation then changes little.",
                 chart=self.save(f, p))

    def s_vecm(self):
        K = self.read("7e_cointegration.csv")
        if K.empty:
            return
        res = []
        for _, r in K.iterrows():
            if r["test"] == "ADF on the relation":
                res.append(f"{r['relation']}: {'stationary: a long-run anchor' if r['stationary_5pct'] else 'not stationary at 5%'} "
                           f"(ADF {r['statistic']:.2f}, 5% critical {r['crit_5pct']:.2f})")
        self.add("8. How the targets affect each other", "Long-run relations (VECM)",
                 "Whether the targets' levels are tied together in the long run.", result=res)

    def s_scenarios(self):
        P = self.paths
        if P.empty:
            return
        m = self.REC if self.REC in set(P["method"]) else "Chain"
        Pm = P[P["method"] == m]
        scen = list(dict.fromkeys(Pm["scenario"]))
        n = len(self.names)
        cols = 2 if n > 1 else 1
        rows_ = int(np.ceil(n / cols))
        f, axs = plt.subplots(rows_, cols, figsize=(10, 2.8 * rows_), squeeze=False)
        pal = PS.SCEN_COL
        tab_rows = []
        for ax, t in zip(axs.flat, self.names):
            h = self.hist.get(t)
            d = Pm[Pm["target"] == t]
            if h is not None and len(h):
                hh = h.iloc[-12:]
                ax.plot(hh.index.astype(str), hh.values, color=C["ink"], lw=1.8, label="history")
            for i, s in enumerate(scen):
                ds = d[d["scenario"] == s]
                ax.plot(ds["date"].astype(str), ds["level"], color=pal[i % len(pal)], lw=1.4, label=s)
                if len(ds):
                    last = float(ds["level"].iloc[-1])
                    start = float(h.iloc[-1]) if h is not None and len(h) else np.nan
                    chg = (last - start) if self.form.get(t) == "diff" else (last / start - 1) * 100
                    tab_rows.append({"Target": self.label.get(t, t), "Scenario": s, "End": ds["date"].iloc[-1],
                                     "Level": f"{last:,.2f}",
                                     "Change from last actual": f"{chg:+.2f} pp" if self.form.get(t) == "diff"
                                     else f"{chg:+.1f}%"})
            ax.set_title(self.label.get(t, t), loc="left", fontsize=9.5)
            ax.set_xticks([])
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=7)
        p = os.path.join(self.charts, "system_scenarios_story.png")
        self.add("9. Scenarios", f"Every target under each scenario ({m})",
                 "The targets are forecast together, so each scenario tells one consistent story for all of them.",
                 read="Last 3 years of history, then each scenario's path.", chart=self.save(f, p),
                 table=pd.DataFrame(tab_rows))

    def s_fan(self):
        f = os.path.join(self.sd, "system_fan.png")
        if os.path.exists(f):
            self.add("9. Scenarios", "Uncertainty: fan charts from joint draws",
                     "The SUR chain draws the targets' surprises together, so the bands are consistent across targets.",
                     read="Bands: 5-95% and 25-75% of the simulated paths under the base scenario.", chart=f)

    def s_ratios(self):
        R = self.read("5_ratios.csv")
        if R.empty:
            return
        m = self.REC if self.REC in set(R.get("method", pd.Series(dtype=str))) else (R["method"].iloc[0] if "method" in R else None)
        Rm = R[R["method"] == m] if m is not None and "method" in R else R
        out = Rm[Rm["outside_history"]]
        f, ax, p = self.fig("system_ratio_paths", 9, 3.8)
        for i, (k, g) in enumerate(Rm.groupby(["ratio", "scenario"])):
            ax.plot(g["date"].astype(str), g["value"], color=PS.SCEN_COL[i % len(PS.SCEN_COL)], lw=1.4, label=" · ".join(k))
        if len(Rm):
            ax.axhspan(Rm["hist_min"].min(), Rm["hist_max"].max(), color=C["light"], alpha=0.6, zorder=0)
        ax.set_xticks([])
        ax.legend(fontsize=7)
        ax.set_title("Ratios by scenario (shaded: historical range)", loc="left")
        self.add("9. Scenarios", "Ratios: are the scenarios plausible together?",
                 f"{len(out)} scenario quarter(s) outside the historical range.",
                 read="A ratio leaving its historical range is a warning that the targets' forecasts may not fit "
                      "together.", chart=self.save(f, p))

    def s_reconcile(self):
        Rc = self.read("8_reconciliation.csv")
        if Rc.empty:
            return
        self.add("9. Scenarios", "Totals and their parts reconciled",
                 "The totals were forecast on their own and with their parts; the two are combined so they add up.",
                 table=Rc.round(3).head(12))

    def s_limits(self):
        self.add("10. Limits", "What to keep in mind",
                 what=["The backtest uses drivers chosen on all history: every model's errors are somewhat optimistic.",
                       "The links between targets are predictive, not causal.",
                       "With few targets and a short history, the joint models have many parameters for the data."],
                 result=[("The out-of-sample test was not run: the chain's honest error is unknown."
                          if not self.rec.get("chain_oos_vs_backtest") else
                          "The out-of-sample test covers the chain only.")])

    def s_next(self):
        self.add("11. Next", "Each target's own story",
                 "Every target has its complete single-target story (selection, drivers, diagnostics, scenarios).",
                 result=[f"{self.label.get(t, t)}: targets/{t}/" for t in self.names], kind="closing")


def make(config_path, out_dir=None, fmt="both", theme=None, log=print):
    """Build the system story. Returns {html, pptx, sections, warnings}."""
    import yaml
    from . import story_html, story_pptx
    from . import themes as TH
    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["_dir"] = os.path.dirname(os.path.abspath(config_path))
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run = out_dir or os.path.join(here, "outputs", raw.get("run_name", "system"))
    theme = theme or ((raw.get("process_story") or {}).get("theme")) or TH.DEFAULT
    out = os.path.join(run, "system", "story")
    PS.apply_theme(theme)
    st = SystemStory(raw, run, os.path.join(out, "charts"))
    secs = st.build()
    title = f"How the {len(st.names)} related targets were forecast together"
    res = {"sections": len(secs), "warnings": st.warnings}
    if fmt in ("html", "both"):
        res["html"] = story_html.build(secs, os.path.join(out, "system_story.html"), title, theme=theme)
    if fmt in ("pptx", "both"):
        res["pptx"] = story_pptx.build(secs, os.path.join(out, "system_story.pptx"),
                                       f"System forecast · run {raw.get('run_name', '')}", theme=theme)
    for w in st.warnings:
        log(f"  section skipped: {w}")
    PS.apply_theme(TH.DEFAULT)
    log(f"System story ({theme}): {len(secs)} sections -> " + ", ".join(res[k] for k in ("html", "pptx") if k in res))
    return res
