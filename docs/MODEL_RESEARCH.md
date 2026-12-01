# What the best public prediction models do, and what held up on our data

Surveyed 2026-12-01 from public GitHub repositories and analytics write-ups, then tested on our own data. Each
outside claim is tagged: **[R]** read in a repository's code or README, **[C]** computed from a repository's
published prediction files joined to nflverse results, **[S]** search summary only (page not opened), **[M]** memory.
fivethirtyeight.com, basketball-reference.com and nfeloapp.com were not reachable from the build environment, so
nothing here is quoted from those pages directly.

The rule for our own tests: a change goes into a model only if it improves the seasons used for tuning **and** the
seasons held back for checking (NFL: 2023-24 / 2025-26; NBA: 2025-26 / 2026-27).

## The ceiling: nobody public beats the closing line

| Sport | Closing line | Best public models | Ours before | Ours now |
|---|---|---|---|---|
| NFL margin miss | 9.5-9.7 | 0.2-0.3 behind (nfelo before its market blend 9.79 vs 9.58, n=1,156 [C]; a score-based rating with a quarterback term 9.81 vs 9.53 [C]) | 0.46 behind | 0.36 behind |
| NBA margin miss | 10.5 (sportsbook close) [R] | about 0.2 behind (10.70 vs 10.52, 8,357 games [R]) | 0.45 behind Kalshi | 0.28 behind Kalshi |

Against the spread every public model is at about 50%, and none adds to the closing line on recent seasons
(nfelo's weight once the close is known: -0.10 +/- 0.18 on 2022+ [C]). "Best prediction model" therefore means
"closest to the line", not "beats the line".

## NFL

Sources: greerreNFL/nfelo (last public source, v4.3.1), nfeloqb, nfelounits, nfelohfa, a WEPA weights file, a
Glickman-Stern state-space implementation, Open Source Football posts.

| Technique from the survey | Our test (margin miss, tune / check; baseline 10.31 / 9.95) | Verdict |
|---|---|---|
| Quarterback value with a long memory (538-style; nfelo smooths a player at 0.089 a week) [R] | QB rating half-life 900 days, heavier prior: 10.29 / 9.89 on its own | **adopted** |
| Defence is less predictive than offence; nfelounits reverts defence harder [R] | defence shrunk 2x: 10.25 / 9.98 on its own | **adopted** (with the QB change: 10.22 / 9.87; log-loss and Brier better in both halves) |
| Turnover discounts (interceptions -10%, fumbles -17% to -65%) [R] | turnovers at half weight 10.42 / 9.99; quarter weight 10.49 / 10.04 | rejected |
| Garbage-time filter | win probability 5-95%: 10.40 / 10.01; 10-90%: 10.39 / 10.08 | rejected |
| Cap single-play EPA (robust likelihood) [R] | cap at 4.5: 10.36 / 9.98 | rejected |
| Ratings from earlier closing lines (nfelo learns from the market) [R] | alone 10.43 / 10.09; added to our model 10.33 / 9.93 | rejected: no gain over the model |
| Score-based rating blended in (nfelo is 74% margin) [R] | our points rating as a second input: 10.31 / 9.94 | rejected: no gain |
| Home-field modifiers: bye, division [R] | 10.46 / 9.98 | rejected |
| Rest days | hurt 2023-24, helped 2025-26 | rejected |
| Separate pass and rush weights | 10.42 / 10.00 | rejected |
| Wind on totals [R] | -0.34 points per mph, total miss 10.08 / 10.74 vs 10.06 / 10.81 | not adopted: helps one half, and we have no forecast before kickoff |

Not yet tested: a preseason prior from win totals (not in our data), 538's box-score quarterback VALUE formula as an
alternative to our EPA rating, per-unit decay rates, surface and time-zone home-field modifiers.

## NBA

Sources: garettprestholdt/nba-forecast, jnish23/nba-model-hybrid, karllennon/NBA-Outcome-Predictor,
reidhoch/fastbreak (BPM 2.0 coefficients), Neil-Paine-1/NBA-elo, NBA-Betting/NBA_Betting, nicidob/nba_elo.

| Technique from the survey | Our test (margin miss, tune / check; points rating 11.33 / 11.30) | Verdict |
|---|---|---|
| Team = available players x projected minutes; largest measured gain anywhere (log loss 0.6232 -> 0.6097 [R]) | efficiency + results + players available: 11.16 / 11.06 | **adopted** |
| Project minutes from usual minutes, never minutes played (leak) [R] | built that way | **adopted** |
| Injury-report play rates: out 0%, doubtful 2%, questionable 57%, probable 93% [R] | used for games not yet played | **adopted** (not backtestable: no report history) |
| Opponent-adjusted efficiency per 100 possessions | alone 11.38 / 11.26; with results rating 11.33 / 11.34 | kept as one of three inputs |
| BPM 2.0 box weights as the player value [R] | 11.20 / 11.05 vs Game Score 11.16 / 11.06 | not adopted (worse on the tuning season) |
| Plus-minus per minute, shrunk (priors 1,500 minutes) [R] | adds nothing (weight 0.02) | rejected |
| Large shrinkage priors (1,200 minutes) [R] | 11.17 / 11.14 vs 200 minutes 11.16 / 11.06 | rejected |
| Back-to-back penalty, 1.2-1.8 points [R] | fitted 2.4 points; 11.23 / 11.04 | rejected for now: worse on the tuning season |
| "Share of the usual rotation present" | 11.06 / 11.59 | rejected: overfits |
| Residual to the market line [R] | not built: it is what the pick rule already does | n/a |

Known weakness: the model moves less than the market for injuries. A star ruled out shifts our number by about a
point; Kalshi moves several. Game Score undervalues defence, and the weight on the player term is fitted from how
much availability explained past margins beyond what team ratings already knew.

## What "tuning" means here

Settings are chosen on the tuning seasons by margin miss and confirmed on the check seasons. Differences smaller than
about 0.05 points are noise at these sample sizes (about 420 NFL games or 1,230 NBA games per half). Winner
percentage is reported but not tuned on: the NFL change that improved margin miss, log-loss and Brier in both halves
lowered the raw winner count by 1.6 points, which is 14 games in 884.
