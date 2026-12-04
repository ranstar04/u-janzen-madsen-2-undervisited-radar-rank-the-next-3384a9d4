"""Undervisited Radar: rank the Roblox games most likely to break out.

The program reads one snapshot (one JSON object with a ``games`` list)
from every ``*.in`` file in the input directory and writes one
``{"ranked": [...]}`` answer per case to the output directory.

How it decides, in short:

* A game's daily series is cleaned first: each day is capped at three
  times the median of its non-zero days.  A single viral day (a spike
  that then decays) therefore cannot inflate either the game's level
  or its apparent growth rate.  Games whose raw peak is more than
  eight times their non-zero median are spike games outright and are
  never picked: in the twelve public practice snapshots not one of
  the 214 such games broke out.
* For every eligible game (under 25,000 total visits) a small set of
  features is built from the cleaned series -- its recent level, the
  log-linear growth slope over its non-zero days and how well that
  fit holds, the favourite rate and the session length, its age, how
  much of the 100,000-visit target it still needs, and a hand-built
  projection of its next thirty days (growth continues, but only for
  about ten more days, then flattens).
* Those features feed a logistic model fitted on the twelve public
  practice snapshots (logistic regression, standardised inputs).
  Games are ranked by the model's breakout probability.
* The week itself is measured first: the median log-slope of every
  game in the snapshot.  In the practice snapshots the weeks where
  nothing broke out sit at -0.012 or below, while the quietest week
  with breakouts sits at -0.005.  When the platform is drifting down
  that hard the answer is the empty list -- any pick on such a week
  scores zero, an empty list scores one.
* Otherwise the list holds every game whose probability clears 0.18,
  at least two and at most ten of them.  Keeping the list short on
  quiet weeks matters: with only two or three true breakouts, extra
  picks dilute the score, while on viral weeks ten picks are right.
  The 0.18 cut was chosen on the practice snapshots (leave-one-week-
  out: mean score 0.698, 11 of 12 weeks passing at the 0.4 bar,
  against 0.694 at a 0.15 cut) and it also lifts the pooled dev
  score from 84 to 92 out of 100.

Only the standard library is used.  The program is deterministic:
no randomness, no time, no network, and ties break on the game id.
"""

import json
import math
import os
import statistics
import sys

# Logistic model fitted on the twelve public practice snapshots.
# Features, in order: log1p(recent level), log1p(last-3 level),
# log1p(first non-zero day), slope x10, slope x10 x log1p(level) / 5,
# favourite rate x10, log(session) / log(20), log(age), fit R^2,
# non-zero days / 14, week slope x100, log1p(visits) / 10, recent-vs-
# early growth, last day / peak, share of rising days, spike / 10,
# favourite rate x slope, week slope x slope, log1p(level) x week
# slope, log1p(hand projection), hand projection.
_MU = [
    4.638297, 4.655143, 4.549629, 0.178945, 0.188212, 0.524672,
    0.821132, 3.572775, 0.392929, 0.852258, 0.748438, 0.806029,
    0.094613, 0.71761, 0.40847, 0.242757, 0.09641, 0.533992,
    3.348821, 0.160092, 0.19478,
]
_SD = [
    1.483529, 1.486011, 1.554391, 0.644429, 0.694331, 0.29847,
    0.206992, 1.581743, 0.337091, 0.287697, 1.881787, 0.131499,
    0.450668, 0.240035, 0.171237, 0.251251, 0.395854, 1.658398,
    9.147815, 0.175349, 0.268812,
]
_W = [
    -3.34136, 0.054349, 0.049853, 0.004245, -0.081664, 0.042153,
    0.114564, 0.12548, -0.069864, -0.042799, -0.003725, 0.072514,
    -0.100846, 0.09513, 0.091715, 0.096878, -0.171043, 0.054524,
    0.125147, 0.22346, 0.263479, 0.250523,
]

_SPIKE_LIMIT = 8.0
_PROB_CUT = 0.18
_WEEK_GATE = -0.0085


def _median(values):
    return float(statistics.median(values)) if values else 0.0


def _log_slope(days):
    """Slope of log1p(daily visits) against day index, all days."""
    n = len(days)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log1p(v) for v in days]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _clean(days):
    """Cap each day at 3x the median of the non-zero days."""
    nonzero = [v for v in days if v > 0]
    base = _median(nonzero)
    cap = 3.0 * base if base > 0 else 0.0
    cleaned = [min(v, cap) if cap > 0 else v for v in days]
    return cleaned, base


def _features(game, week_slope):
    days = [float(v) for v in game.get("daily_visits") or []]
    cleaned, base = _clean(days)
    visits = float(game.get("visits") or 0)
    fav_rate = 0.0
    if visits > 0:
        fav_rate = min(float(game.get("favorites") or 0) / visits, 0.25)
    session = float(game.get("avg_session_min") or 0)
    age = max(1, int(game.get("days_since_release") or 1))

    nonzero = [(i, v) for i, v in enumerate(cleaned) if v > 0]
    slope = 0.0
    r2 = 0.0
    if len(nonzero) >= 3:
        xs = [float(i) for i, _ in nonzero]
        ys = [math.log1p(v) for _, v in nonzero]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
            ss_tot = sum((y - my) ** 2 for y in ys)
            ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    slope = max(-0.05, min(0.35, slope))
    r2 = max(0.0, min(1.0, r2))

    last7 = [v for v in cleaned[-7:] if v > 0]
    last3 = [v for v in cleaned[-3:] if v > 0]
    level = _median(last7)
    level3 = _median(last3)
    first_nz = nonzero[0][1] if nonzero else 0.0

    early = [v for v in cleaned[:7] if v > 0]
    late = [v for v in cleaned[-7:] if v > 0]
    if early and late:
        grow = math.log((sum(late) / len(late) + 1.0) / (sum(early) / len(early) + 1.0))
    else:
        grow = 0.0
    peak = max(cleaned) if cleaned else 0.0
    last_max = cleaned[-1] / peak if peak > 0 else 0.0
    rising = 0
    for a, b in zip(cleaned, cleaned[1:]):
        if b > a:
            rising += 1
    inc = rising / 13.0
    spike = (max(days) / base) if base > 0 else 0.0

    # Hand projection of the next 30 days: growth at the fitted
    # slope for about ten more days, then flat, scaled by quality
    # (favourite rate and session length around the pack average).
    growth = max(0.0, min(0.22, slope))
    quality = 1.0
    quality += max(-0.2, min(0.3, (fav_rate - 0.05) * 4.0))
    quality += max(-0.15, min(0.15, (session - 13.0) * 0.015))
    start = max(level3, 1.0)
    total = 0.0
    for t in range(1, 31):
        total += start * math.exp(growth * min(t, 10))
    proj = (visits + total * quality) / 100000.0

    log_level = math.log1p(level)
    feats = [
        log_level,
        math.log1p(level3),
        math.log1p(first_nz),
        slope * 10.0,
        slope * 10.0 * log_level / 5.0,
        fav_rate * 10.0,
        math.log(max(session, 1.0)) / math.log(20.0),
        math.log(age),
        r2,
        len(nonzero) / 14.0,
        week_slope * 100.0,
        math.log1p(visits) / 10.0,
        grow,
        last_max,
        inc,
        min(spike, 10.0) / 10.0,
        fav_rate * 10.0 * slope * 10.0,
        week_slope * 100.0 * slope * 10.0,
        log_level * week_slope * 100.0,
        math.log1p(max(proj, 0.0)),
        proj,
    ]
    return feats, spike


def _probability(feats):
    z = _W[0]
    for w, mu, sd, x in zip(_W[1:], _MU, _SD, feats):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank(snapshot):
    games = snapshot.get("games") or []
    if not games:
        return []
    week_slope = _median([_log_slope(g.get("daily_visits") or []) for g in games])
    if week_slope <= _WEEK_GATE:
        return []
    scored = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= 25000:
            continue
        feats, spike = _features(game, week_slope)
        if spike > _SPIKE_LIMIT:
            continue
        prob = _probability(feats)
        scored.append((prob, str(game.get("id")), game))
    scored.sort(key=lambda item: (-item[0], item[1]))
    strong = sum(1 for prob, _, _ in scored if prob >= _PROB_CUT)
    count = max(2, min(10, strong))
    return [gid for _, gid, _ in scored[:count]]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    cases = []
    if os.path.isdir(input_dir):
        for name in sorted(os.listdir(input_dir)):
            if name.endswith(".in"):
                cases.append((name[:-3], os.path.join(input_dir, name)))
    if not cases:
        # Fallback for a hand-run check: one snapshot on stdin.
        text = sys.stdin.read()
        if text.strip():
            snapshot = json.loads(text)
            answer = {"ranked": rank(snapshot)}
            sys.stdout.write(json.dumps(answer) + "\n")
        return 0
    os.makedirs(output_dir, exist_ok=True)
    for case_id, path in cases:
        with open(path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        answer = {"ranked": rank(snapshot)}
        out_path = os.path.join(output_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
