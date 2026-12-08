"""Validation of the explanations: are they true statements about the model that produced them?

 1. Additivity   : factor effects + typical-day forecast = forecast (exact).
 2. Interventions: for every effect an explanation cites, actually re-run the model with that
                   factor (a) switched back to typical, (b) moved half-way back, (c) switched on
                   alone from a typical day, and compare with the claimed size.
 3. Ignored      : for factors the text says a model ignores, wildly change the input and
                   verify the forecast does not move.
 4. Reality check: do the explained differences resemble what actually happened?
 5. Language     : no internal feature names in any operator-facing text.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .explain import find_banned


def _texts_of(out):
    t = [out["day"]["headline"], out["day"].get("ignored_text") or ""] + [r["text"] for r in out["day"]["reasons"]]
    for p in out["peaks"]:
        t += [p["summary"], p["rhythm_text"]] + [r["text"] for r in p["reasons"]]
    t += [out["reliability"]["text"], out["recommendation"]["text"]]
    return [x for x in t if x]


def validate_explanations(S, keys=("lgbm", "prophet", "baseline"), days=None) -> tuple[dict, pd.DataFrame]:
    days = S.days if days is None else days
    claims, summary = [], {}
    for key in keys:
        banned, add_err, reality = [], 0.0, []
        for day in days:
            model = S.model_for(key, day)
            out = S.explain(key, day)
            add_err = max(add_err, out["additivity_error"])
            for t in _texts_of(out):
                banned += find_banned(t)
            X = S.E.day_rows(day).drop(columns="y")
            R = S.E.reference_rows(day).drop(columns="y", errors="ignore")
            groups = S.E.group_columns(X)
            base = model.predict(X)
            ref = model.predict(R)

            def probe(g, hours):
                cols = groups[g]
                Xr = X.copy(); Xr[cols] = R[cols].to_numpy()
                Xh = X.copy(); Xh[cols] = (X[cols].to_numpy() + R[cols].to_numpy()) / 2.0
                Xa = R.copy(); Xa[cols] = X[cols].to_numpy()
                return (float((base - model.predict(Xr))[hours].sum()),           # remove the factor
                        float((base - model.predict(Xh))[hours].sum()),           # remove half of it
                        float((model.predict(Xa) - ref)[hours].sum()))            # add it alone to a typical day

            for r in out["day"]["reasons"]:
                rm, half, add = probe(r["key"], slice(0, 24))
                claims.append(dict(model=key, day=str(day.date()), scope="day", hour=-1, factor=r["key"],
                                   claimed=r["effect"], remove_all=rm, remove_half=half, add_alone=add))
            for p in out["peaks"]:
                for r in p["reasons"]:
                    rm, half, add = probe(r["key"], [p["hour"]])
                    claims.append(dict(model=key, day=str(day.date()), scope="peak_hour", hour=p["hour"], factor=r["key"],
                                       claimed=r["effect"], remove_all=rm, remove_half=half, add_alone=add))
            typ_actual = np.median(out["day"]["recent_same_weekday_totals"])
            reality.append((out["day"]["forecast_total"] - out["day"]["typical_total"],
                            float(S.actuals(day).sum()) - typ_actual, out["day"]["forecast_total"], float(S.actuals(day).sum())))

        df = pd.DataFrame([c for c in claims if c["model"] == key])
        entry = dict(n_days=len(days), max_additivity_error=float(add_err), banned_term_hits=len(banned))
        if len(df):
            big = df[df["claimed"].abs() >= 20]
            entry.update(
                n_claims=int(len(df)), n_claims_ge20=int(len(big)),
                sign_agree_remove_all=float((np.sign(big["claimed"]) == np.sign(big["remove_all"])).mean()),
                sign_agree_remove_half=float((np.sign(big["claimed"]) == np.sign(big["remove_half"])).mean()),
                sign_agree_add_alone=float((np.sign(big["claimed"]) == np.sign(big["add_alone"])).mean()),
                median_abs_rel_gap_remove_all=float((np.abs(big["claimed"] - big["remove_all"]) / big["claimed"].abs()).median()),
                share_within_25pct_of_either=float(((np.abs(big["claimed"] - big["remove_all"]) <= 0.25 * big["claimed"].abs())
                                                    | (np.abs(big["claimed"] - big["add_alone"]) <= 0.25 * big["claimed"].abs())).mean()),
                share_between_two_experiments=float(((big["claimed"] >= np.minimum(big["remove_all"], big["add_alone"]) - 0.25 * big["claimed"].abs())
                                                     & (big["claimed"] <= np.maximum(big["remove_all"], big["add_alone"]) + 0.25 * big["claimed"].abs())).mean()),
            )
        rl = np.array(reality)
        entry["reality_corr_explained_vs_actual_gap"] = float(np.corrcoef(rl[:, 0], rl[:, 1])[0, 1]) if len(rl) > 2 else None
        entry["reality_sign_agreement"] = float((np.sign(rl[:, 0]) == np.sign(rl[:, 1])).mean())
        summary[key] = entry

    # ---- ignored-factor check (independent big perturbations, not the engine's own probe)
    ign = {}
    for key in keys:
        day = days[len(days) // 2]
        model = S.model_for(key, day)
        out = S.explain(key, day)
        X = S.E.day_rows(day).drop(columns="y")
        groups = S.E.group_columns(X)
        rng = np.random.default_rng(3)
        res = {}
        for g in out["day"]["ignored"]:
            Xp = X.copy()
            for c in groups[g]:
                Xp[c] = rng.uniform(0.0, 1.0, len(X)) if c not in ("holiday", "workingday", "near_holiday", "weathersit") else rng.integers(0, 2 if c != "weathersit" else 4, len(X))
                if c == "weathersit":
                    Xp[c] = Xp[c] + 1
            res[g] = float(np.max(np.abs(model.predict(Xp) - model.predict(X))))
        ign[key] = dict(stated_ignored=out["day"]["ignored"], max_forecast_change_when_perturbed=res)
    return dict(per_model=summary, ignored_factor_check=ign), pd.DataFrame(claims)
