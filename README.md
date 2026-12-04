# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ranstar04/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ranstar04/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500, 15 paid places). Join make.fun with my referral: https://make.fun/r/dn9c31df

## What it does

`main.py` (Python 3.13, standard library only) reads one Roblox snapshot
from `/input/<id>.in` and writes a ranked shortlist of at most 10 game
ids to `/output/<id>.out` — the games under 25,000 total visits it
expects to pass 100,000 visits within the next 30 days, likeliest first.

## How it decides

1. **Spike cleaning.** Each game's daily series is capped at 3x the
   median of its non-zero days, so one viral day cannot inflate its
   level or its apparent growth. Games whose raw peak is more than 8x
   their non-zero median are spike games and are never picked — in the
   twelve public practice snapshots, none of the 214 such games broke
   out.
2. **A fitted forecaster.** A logistic model (fitted on the twelve
   public practice snapshots) scores every eligible game from its
   cleaned recent level, its log-linear growth slope and fit quality,
   favourite rate, session length, age, remaining distance to 100,000
   visits, and a hand-built 30-day projection (growth continues for
   about ten more days, then flattens).
3. **A week gate.** The median log-slope of every game in the snapshot
   measures the platform that week. Weeks where nothing broke out sit
   at -0.012 or below; the quietest week with breakouts sits at -0.005.
   Below -0.0085 the answer is the empty list, which scores 1 on a
   no-breakout week while any pick scores 0.
4. **A short list.** Only games with breakout probability at least
   0.18 are listed (at least two, at most ten). Short lists matter on
   quiet weeks, where two or three true breakouts mean extra picks
   dilute the score; viral weeks get the full ten.

## Results on the public examples

Checked locally with the kit's own checker (`examples/reference/checker`):

| case | score | bar 0.4 |
| --- | --- | --- |
| ex1 | 1.000 | pass |
| p01 | 0.296 | fail |
| p02 | 0.765 | pass |
| p03 | 0.765 | pass |
| p04 | 0.470 | pass |
| p05 | 0.414 | pass |
| p06 | 0.555 | pass |
| p07 | 0.616 | pass |
| p08 | 0.867 | pass |
| p09 | 0.691 | pass |
| p10 | 1.000 | pass |
| p11 | 1.000 | pass |
| p12 | 1.000 | pass |

Dev score **92 / 100** (12 of 13 cases pass). Leave-one-week-out
validation of the same model: mean score 0.698, 11 of 12 weeks pass.
Two runs on the same input produce byte-identical output, and one
case runs in about 0.07 s (limit 2 s).

## Run it

```sh
mkdir -p in out
cp <snapshot>.in in/
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py
cat out/<id>.out
```
