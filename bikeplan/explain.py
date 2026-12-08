"""Plain-language explanations that are DERIVED FROM THE MODEL being shown.

Method (model-agnostic, "grouped counterfactual Shapley"):
 1. Reference = a *typical comparable day*: for each hour, the median input values seen on
    the previous four same weekdays (all before the forecast origin).
 2. Inputs are grouped into operator-meaningful factors: day type / holiday, temperature,
    rain-or-cloud, humidity & wind, recent days' demand, same weekday in past weeks.
 3. For every combination of factors we call the real model twice-over: factors in the
    combination take TODAY's values, the others take the typical-day values. Exact Shapley
    values over the 6 factors (64 model calls per hour) split the gap
        forecast - typical-day forecast
    into one number per factor. They add up exactly, by construction.
 4. Factors a model ignores (probed by really changing them) are reported as ignored.
Because step 3 re-runs the selected model, switching model changes the explanation."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from . import config as C
from .features import GROUPS

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SKY = {1: "clear or partly cloudy", 2: "misty or cloudy", 3: "light rain or snow", 4: "heavy rain or snow"}
DISCRETE = ["workingday", "holiday", "near_holiday", "weathersit"]
GROUP_LABEL = {
    "daytype": "Holiday / type of day", "temp": "Temperature", "sky": "Rain, snow or cloud",
    "air": "Humidity and wind", "level": "How busy the last few days were",
    "pattern": "Same weekday in recent weeks",
}
IGNORED_PHRASE = {
    "daytype": "holidays and special days", "temp": "temperature", "sky": "rain, snow or cloud",
    "air": "humidity and wind", "level": "how busy yesterday and the last few days were",
    "pattern": "what happened on this weekday in earlier weeks",
}
BANNED = [r"\blag_\d+", r"\bhum\b", r"\batemp\b", r"\bwindspeed\b", r"\bweathersit\b", r"same_hr_mean",
          r"prev_day", r"prev_7d", r"\bnear_holiday\b", r"\bworkingday\b", r"\bshap\b", r"\bfeature"]


def hour_label(h: int) -> str:
    return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"


def _step(x: float) -> int:
    x = abs(x)
    return 5 if x < 100 else (10 if x < 1000 else 50)


def rnd(x: float) -> int:
    s = _step(x)
    return int(round(x / s) * s)


def n_fmt(x: float) -> str:
    return f"{rnd(x):,}"


def _shapley_weights(k):
    w = {}
    for s in range(k):
        w[s] = math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k)
    return w


class Explainer:
    def __init__(self, F: pd.DataFrame):
        """F: feature table (weather = FORECAST). F['y'] is only ever read for dates before the origin."""
        self.F = F
        self.daily = F["y"].groupby(F.index.normalize()).sum()
        self.dates_hol = F["holiday"].groupby(F.index.normalize()).max()

    # ------------------------------------------------------------------ inputs
    def day_rows(self, day) -> pd.DataFrame:
        day = pd.Timestamp(day).normalize()
        return self.F.loc[day: day + pd.Timedelta(hours=23)].copy()

    def reference_rows(self, day) -> pd.DataFrame:
        """Typical comparable day: median of the previous 4 same weekdays, hour by hour."""
        day = pd.Timestamp(day).normalize()
        rows = [self.F.loc[day - pd.Timedelta(days=7 * j): day - pd.Timedelta(days=7 * j) + pd.Timedelta(hours=23)]
                for j in range(1, 5)]
        arr = np.stack([r.drop(columns=["y"]).to_numpy(float) for r in rows])
        med = np.nanmedian(arr, axis=0)
        ref = pd.DataFrame(med, columns=[c for c in self.F.columns if c != "y"], index=self.day_rows(day).index)
        for c in DISCRETE:
            if c in ref:
                ref[c] = np.round(ref[c])
        # calendar identity of the day stays the same as today's day (same weekday / hour / month)
        for c in ["hr", "weekday", "month"]:
            ref[c] = self.F.loc[ref.index, c].to_numpy()
        return ref

    def _hist_total(self, date, origin):
        date = pd.Timestamp(date).normalize()
        assert date < origin, "explanation tried to read data from the future"
        return float(self.daily.get(date, np.nan))

    # -------------------------------------------------------------- shapley
    def group_columns(self, X):
        return {g: [c for c in cols if c in X.columns] for g, cols in GROUPS.items() if any(c in X.columns for c in cols)}

    def shapley(self, model, X_day, X_ref):
        groups = self.group_columns(X_day)
        names = list(groups)
        k = len(names)
        n = len(X_day)
        frames = []
        for mask in range(2 ** k):
            X = X_ref.copy()
            for gi, g in enumerate(names):
                if (mask >> gi) & 1:
                    X[groups[g]] = X_day[groups[g]].to_numpy()
            frames.append(X)
        big = pd.concat(frames)
        v = np.asarray(model.predict(big), float).reshape(2 ** k, n)
        w = _shapley_weights(k)
        phi = np.zeros((n, k))
        for gi in range(k):
            for mask in range(2 ** k):
                if (mask >> gi) & 1:
                    continue
                s = bin(mask).count("1")
                phi[:, gi] += w[s] * (v[mask | (1 << gi)] - v[mask])
        return names, phi, v[0], v[-1]

    # ---- which factors does this model actually respond to? (real perturbations)
    def used_groups(self, model, X_day):
        scen = {
            "daytype": [dict(holiday=1, workingday=0, near_holiday=1), dict(holiday=0, workingday=1, near_holiday=0)],
            "temp": [dict(temp=("add", -0.25), atemp=("add", -0.25)), dict(temp=("add", 0.25), atemp=("add", 0.25))],
            "sky": [dict(weathersit=3), dict(weathersit=1)],
            "air": [dict(hum=0.95, windspeed=("add", 0.3)), dict(hum=0.3, windspeed=0.0)],
            "level": [dict(**{c: ("mul", 0.4) for c in GROUPS["level"]}), dict(**{c: ("mul", 1.6) for c in GROUPS["level"]})],
            "pattern": [dict(**{c: ("mul", 0.4) for c in GROUPS["pattern"]}), dict(**{c: ("mul", 1.6) for c in GROUPS["pattern"]})],
        }
        base = np.asarray(model.predict(X_day), float)
        used = set()
        for g, variants in scen.items():
            best = 0.0
            for var in variants:
                X = X_day.copy()
                for c, spec in var.items():
                    if c not in X:
                        continue
                    if isinstance(spec, tuple):
                        X[c] = X[c] + spec[1] if spec[0] == "add" else X[c] * spec[1]
                    else:
                        X[c] = spec
                best = max(best, float(np.mean(np.abs(np.asarray(model.predict(X), float) - base))))
            if best >= 1.0:
                used.add(g)
        return used

    # ------------------------------------------------------------ descriptions
    def _context(self, day, X_day, X_ref):
        origin = day
        wd = WEEKDAYS[day.dayofweek]
        prev_wd = WEEKDAYS[(day - pd.Timedelta(days=1)).dayofweek]
        y_prev = self._hist_total(day - pd.Timedelta(days=1), origin)
        typ_prev = float(np.median([self._hist_total(day - pd.Timedelta(days=1 + 7 * j), origin) for j in range(1, 5)]))
        y_lw = self._hist_total(day - pd.Timedelta(days=7), origin)
        typ_lw = float(np.median([self._hist_total(day - pd.Timedelta(days=7 + 7 * j), origin) for j in range(1, 5)]))
        same_wd_totals = [self._hist_total(day - pd.Timedelta(days=7 * j), origin) for j in range(1, 5)]
        return dict(day=day, wd=wd, prev_wd=prev_wd, y_prev=y_prev, typ_prev=typ_prev, y_lw=y_lw, typ_lw=typ_lw,
                    same_wd_totals=same_wd_totals)

    @staticmethod
    def _cmp(a, b, hi, lo, tol):
        return hi if a > b * (1 + tol) else (lo if a < b * (1 - tol) else None)

    def _what(self, g, scope, h, ctx, Xd, Xr):
        """Describe the INPUT behind a factor (no effect size). scope: 'day' or 'hour'."""
        wd = ctx["wd"]
        if scope == "hour":
            xd, xr = Xd.iloc[h], Xr.iloc[h]
            t_d, t_r = xd["temp"] * C.TEMP_MAX_C if "temp" in Xd else None, xr["temp"] * C.TEMP_MAX_C if "temp" in Xr else None
            sky_d, sky_r = (int(xd["weathersit"]), int(xr["weathersit"])) if "weathersit" in Xd else (None, None)
            w_d, w_r = (xd["windspeed"] * C.WIND_MAX, xr["windspeed"] * C.WIND_MAX) if "windspeed" in Xd else (None, None)
            h_d, h_r = (xd["hum"] * 100, xr["hum"] * 100) if "hum" in Xd else (None, None)
            when = f"At {hour_label(h)} "
        else:
            t_d, t_r = (Xd["temp"].mean() * C.TEMP_MAX_C, Xr["temp"].mean() * C.TEMP_MAX_C) if "temp" in Xd else (None, None)
            sky_d = int(Xd["weathersit"].mode().iloc[0]) if "weathersit" in Xd else None
            sky_r = int(Xr["weathersit"].mode().iloc[0]) if "weathersit" in Xr else None
            w_d, w_r = (Xd["windspeed"].mean() * C.WIND_MAX, Xr["windspeed"].mean() * C.WIND_MAX) if "windspeed" in Xd else (None, None)
            h_d, h_r = (Xd["hum"].mean() * 100, Xr["hum"].mean() * 100) if "hum" in Xd else (None, None)
            when = "The day "
        if g == "daytype":
            x = Xd.iloc[0]
            if x["holiday"] == 1:
                return "It is a public holiday, and people ride very differently on holidays than on a normal " + wd
            if x["near_holiday"] == 1:
                return "The day is right next to a public holiday, when travel habits change"
            return f"It is an ordinary {wd}, like the recent ones"
        if g == "temp":
            d = t_d - t_r
            if abs(d) < 1:
                return f"Forecast temperature ({t_d:.0f}°C) is about the same as recent {wd}s ({t_r:.0f}°C)"
            return (f"{'Forecast temperature' if scope == 'day' else when + 'the forecast is'} {t_d:.0f}°C, "
                    f"{abs(d):.0f}°C {'warmer' if d > 0 else 'colder'} than recent {wd}s ({t_r:.0f}°C)")
        if g == "sky":
            if sky_d == sky_r:
                return f"The sky is forecast {SKY[sky_d]}, as on recent {wd}s"
            return f"The forecast shows {SKY[sky_d]}, whereas recent {wd}s were mostly {SKY[sky_r]}"
        if g == "air":
            dw, dh = w_d - w_r, h_d - h_r
            wtxt = (f"{'stronger' if dw > 0 else 'lighter'} than usual ({w_d:.0f} vs {w_r:.0f} km/h)" if abs(dw) >= 2 else "about normal")
            htxt = (f"{'higher' if dh > 0 else 'lower'} than usual ({h_d:.0f}% vs {h_r:.0f}%)" if abs(dh) >= 6 else "about normal")
            return f"Forecast wind is {wtxt} and humidity is {htxt}"
        if g == "level":
            yp, tp = ctx["y_prev"], ctx["typ_prev"]
            rel = self._cmp(yp, tp, "busier", "quieter", 0.08)
            if rel is None:
                return f"Yesterday's demand ({n_fmt(yp)} rentals) was in line with a typical {ctx['prev_wd']} ({n_fmt(tp)})"
            return f"Yesterday was {rel} than usual: {n_fmt(yp)} rentals vs about {n_fmt(tp)} on a typical {ctx['prev_wd']}"
        if g == "pattern":
            yl, tl = ctx["y_lw"], ctx["typ_lw"]
            rel = self._cmp(yl, tl, "busier", "quieter", 0.08)
            if rel is None:
                return f"Last {wd} ({n_fmt(yl)} rentals) was in line with the {wd}s before it"
            return f"Last {wd} was {rel} than the {wd}s before it: {n_fmt(yl)} rentals vs about {n_fmt(tl)}"
        raise KeyError(g)

    @staticmethod
    def _effect_text(eff):
        n = f"{abs(rnd(eff)):,}"
        return f"adds about {n} rentals" if eff > 0 else f"removes about {n} rentals"

    # ----------------------------------------------------------------- main
    def explain(self, model, day, X_day=None, X_ref=None, assess=None, interval_factory=None, model_name=None):
        day = pd.Timestamp(day).normalize()
        X_day = self.day_rows(day) if X_day is None else X_day
        X_ref = self.reference_rows(day) if X_ref is None else X_ref
        feats = X_day.drop(columns=["y"], errors="ignore")
        refs = X_ref.drop(columns=["y"], errors="ignore")
        names, phi, v_ref, v_day = self.shapley(model, feats, refs)
        used = self.used_groups(model, feats)
        ctx = self._context(day, feats, refs)
        wd = ctx["wd"]
        total_f, total_ref = float(v_day.sum()), float(v_ref.sum())
        day_phi = phi.sum(axis=0)

        # ---- day-level reasons (only factors the model uses and that matter)
        thr = max(50.0, 0.02 * total_ref)
        reasons = []
        for gi, g in sorted(enumerate(names), key=lambda t: -abs(day_phi[t[0]])):
            if g not in used or abs(day_phi[gi]) < thr:
                continue
            what = self._what(g, "day", None, ctx, feats, refs)
            reasons.append(dict(key=g, label=GROUP_LABEL[g], effect=float(day_phi[gi]),
                                what=what, text=f"{what}{_interaction_note(what) if len(used) > 1 else ''} — this {self._effect_text(day_phi[gi])}."))
        ignored = [g for g in names if g not in used]
        delta = total_f - total_ref
        if abs(delta) < max(100.0, 0.03 * total_ref):
            head = (f"Expected about {n_fmt(total_f)} rentals, close to a typical {wd} "
                    f"(about {n_fmt(total_ref)}).")
        else:
            head = (f"Expected about {n_fmt(total_f)} rentals — about {n_fmt(abs(delta))} "
                    f"{'more' if delta > 0 else 'fewer'} than a typical {wd} (about {n_fmt(total_ref)}).")
        ignored_text = None
        if ignored:
            if set(used) == {"pattern"}:
                ignored_text = ("This method simply repeats the same hour from the same weekday last week. It does not look at "
                                + _join([IGNORED_PHRASE[g] for g in ignored]) + ", so it cannot react to them.")
            else:
                ignored_text = ("This method does not look at " + _join([IGNORED_PHRASE[g] for g in ignored]) +
                                ", so it cannot react to them.")

        # ---- reliability (forecast-time information only) and prediction band
        rel = assess(day, feats, used, ctx) if assess is not None else None
        interval_fn = interval_factory(rel["level"]) if (interval_factory and rel) else None

        # ---- peak hours
        order = np.argsort(-v_day)[:3]
        rhythm = v_ref - v_ref.mean()
        peaks = []
        for h in order:
            h = int(h)
            pr = []
            for gi, g in sorted(enumerate(names), key=lambda t: -abs(phi[h, t[0]])):
                if g not in used or abs(phi[h, gi]) < max(8.0, 0.03 * v_day[h]):
                    continue
                what = self._what(g, "hour", h, ctx, feats, refs)
                pr.append(dict(key=g, label=GROUP_LABEL[g], effect=float(phi[h, gi]), what=what,
                               text=f"{what}{_interaction_note(what) if len(used) > 1 else ''} — {self._effect_text(phi[h, gi])}."))
            pr = pr[:3]
            work = int(feats["workingday"].iloc[h]) == 1
            tag = _rhythm_tag(h, int(refs['workingday'].iloc[h]) == 1)
            rhythm_txt = (f"A typical {wd} at {hour_label(h)} sees about {n_fmt(v_ref[h])} rentals"
                          + (f" ({tag}; about {n_fmt(rhythm[h])} above an average hour of that day)." if rhythm[h] > 20 else "."))
            if interval_fn:
                lo_a, hi_a = interval_fn(np.array([v_day[h]]))
                lo, hi = float(lo_a[0]), float(hi_a[0])
            else:
                lo = hi = None
            d_h = v_day[h] - v_ref[h]
            summary = (f"{hour_label(h)}: about {n_fmt(v_day[h])} rentals expected"
                       + (f" ({n_fmt(lo)}–{n_fmt(hi)} likely range)" if lo is not None else "") +
                       (f", about {n_fmt(abs(d_h))} {'above' if d_h > 0 else 'below'} a typical {wd}." if abs(d_h) >= 10 else ", in line with a typical day."))
            peaks.append(dict(hour=h, hour_label=hour_label(h), forecast=float(v_day[h]), typical=float(v_ref[h]),
                              low=lo, high=hi, summary=summary, rhythm_text=rhythm_txt, reasons=pr,
                              nothing_unusual=(len(pr) == 0)))

        out = dict(
            model=model_name, date=str(day.date()), weekday=wd,
            forecast_hourly=[float(x) for x in v_day], typical_hourly=[float(x) for x in v_ref],
            phi_hourly={g: [float(x) for x in phi[:, gi]] for gi, g in enumerate(names)},
            day=dict(forecast_total=total_f, typical_total=total_ref, delta=delta, headline=head, reasons=reasons,
                     ignored=ignored, ignored_text=ignored_text,
                     recent_same_weekday_totals=ctx["same_wd_totals"], weekday=wd),
            peaks=peaks, used_groups=sorted(used),
            additivity_error=float(np.max(np.abs(phi.sum(axis=1) - (v_day - v_ref)))),
        )
        if rel is not None:
            out["reliability"] = rel
        if interval_fn is not None:
            lo, hi = interval_fn(v_day)
            out["band_lo"], out["band_hi"] = [float(x) for x in lo], [float(x) for x in hi]
        return out


def _interaction_note(what: str) -> str:
    """When the input itself looks normal but the model still adjusts, say why (honestly)."""
    normal = ("in line with", "about the same as", "as on recent", "like the recent")
    if what.startswith("Forecast wind"):
        is_normal = what.count("about normal") == 2
    else:
        is_normal = any(t in what for t in normal)
    if is_normal:
        return " (nothing unusual by itself, but the model combines it with the other factors)"
    return ""


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def _rhythm_tag(h, work):
    if work:
        if 6 <= h <= 9:
            return "the morning commute"
        if 16 <= h <= 19:
            return "the evening commute"
        if 11 <= h <= 14:
            return "the lunch-time rush"
        return "a regular busy period"
    if 10 <= h <= 18:
        return "leisure riding in the afternoon"
    return "a regular busy period"


def find_banned(text: str):
    import re
    return [p for p in BANNED if re.search(p, text, flags=re.I)]
