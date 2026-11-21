"""Alert rules: pure functions from an analysis result to a list of alerts (nothing is sent here)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .. import metrics as m
from ..config import Settings

DISCLAIMER = "Analytics, not investment advice."


@dataclass(frozen=True)
class Alert:
    rule: str          # drawdown | risk_class | concentration | summary | watch_move | watch_high | watch_low
    subject: str       # ticker / "portfolio" / "position:XYZ" ...
    event: str         # identifies this exact event (e.g. the date): same rule+subject+event is sent once
    text: str

    @property
    def dedup_key(self) -> str:
        return f"{self.rule}|{self.subject}|{self.event}"

    @property
    def cooldown_key(self) -> str:
        return f"{self.rule}|{self.subject}"


def index_names(s: Settings) -> dict[str, str]:
    mk = s.raw["markets"]
    names = {v["ticker"]: k for k, v in mk["indices"].items()}
    names.update({v["ticker"]: k for k, v in mk["controls"].items()})
    return names


def evaluate(r: dict, s: Settings, last_level: str | None) -> list[Alert]:
    a = s.raw["alerts"]
    out: list[Alert] = []

    # 2) portfolio drawdown from its high (current holdings)
    series = r["series"].tail(a["drawdown_window_days"] + 1)
    if len(series) > 1:
        dd = float(series.iloc[-1] / series.max() - 1)
        if dd <= -a["portfolio_drawdown_pct"] / 100:
            d = series.index[-1].date()
            text = (f"Portfolio is {100 * abs(dd):.1f}% below its {a['drawdown_window_days']}-day high "
                    f"(threshold −{a['portfolio_drawdown_pct']}%), as of {d}.")
            if s.show_amounts:
                text += f" That is {series.iloc[-1] - series.max():,.0f} {s.raw['portfolio']['base_currency']}."
            out.append(Alert("drawdown", "portfolio", str(d), text))

    # 3) risk class change
    if last_level is not None and r["level"] != last_level:
        out.append(Alert("risk_class", "portfolio", f"{last_level}->{r['level']}",
                         f"Risk class changed: {last_level} → {r['level']} (score {r['score']:.0f}/100). "
                         f"Send /risk for the breakdown."))

    # 4) concentration limits
    lim = a["concentration_limits"]
    h = r["holdings"].dropna(subset=["weight"]).set_index("ticker")
    asof = str(r["series"].index[-1].date()) if len(r["series"]) else ""
    for t, w in h["weight"].items():
        if w > lim["position"]:
            out.append(Alert("concentration", f"position:{t}", asof,
                             f"{t} is {100 * w:.0f}% of the portfolio (limit {100 * lim['position']:.0f}%)."))
    for c, w in m.group_shares(h["weight"], h["country"]).items():
        if w > lim["country"]:
            out.append(Alert("concentration", f"country:{c}", asof,
                             f"Country {c} is {100 * w:.0f}% of the portfolio (limit {100 * lim['country']:.0f}%)."))
    foreign = float(h.loc[h["currency"] != s.raw["portfolio"]["base_currency"], "weight"].sum())
    if foreign > lim["foreign_currency"]:
        out.append(Alert("concentration", "foreign_currency", asof,
                         f"{100 * foreign:.0f}% of the portfolio is in non-{s.raw['portfolio']['base_currency']} "
                         f"currencies (limit {100 * lim['foreign_currency']:.0f}%)."))

    # 5) optional daily summary
    if a.get("daily_summary") and len(r["series"]) > 1:
        day = float(r["series"].iloc[-1] / r["series"].iloc[-2] - 1)
        out.append(Alert("summary", "portfolio", asof,
                         f"Daily summary {asof}: portfolio {100 * day:+.2f}%, risk class {r['level']} "
                         f"({r['score']:.0f}/100)."))
    return out
