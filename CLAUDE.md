# Kalshi sports bot — working notes

Research + paper-trading bot for Kalshi NBA/NFL markets. Read `FINDINGS.md` before changing strategy code:
it records what the backtests on Kalshi's own settled markets and 45M real fills actually show.

## What this is
A fund, not a pick list: one bankroll split into a CORE sleeve (single bets on data-graded edges, Kelly-sized
from the low end of the edge's error range until confirmed), a small fixed DEGEN sleeve (lottery combos), and
a RESERVE. `python -m bot fund` prints the plan; settings live in `data/fund.json`. Edges are graded A/B/C in
`bot/fund.py` from `data/first_touch.parquet`; only A and B get money. A rule is graded on games it was NOT
found on (the prior-season archive plus games since discovery). As of 2026-11-23 the moneyline rules grade
C (failed on the archive) and one prop rule grades B: the in-game NBA double-double UNDER at 50-80c
(`fund.dd_under_bets`, from `data/prop_touch*.parquet`). Props matter as much as game lines: test both.
`python -m bot walk` (`bot/walkforward.py`) is the honest test of the whole logic: each night it sees only
earlier nights, activates rules whose record clears 3 standard errors plus a 20-night recency check, and
bets them. Any change to the logic must be judged there, season by season, not on a hand-picked rule. `python -m bot sim` replays real nights in
`bot/sim_env.py` (gymnasium `FundEnv`) to compare staking policies; any new rule must survive it.

`python -m bot slip` turns the plan into placeable slips (exact market, side, contracts, limit, walk-away
payout, Kalshi combo-rule check); `--quote`/`--live` need the owner's key and obey the stake caps.

`python -m bot scenarios` tests player type against defensive style (real in the box score? priced by Kalshi?)
and writes `data/scenario_table.json`, which the leg explanations quote. New scenario ideas go there first.

`python -m bot legs` grades pre-written leg categories (underdog, first game back, position, form...) on two
seasons of unders at real taker prices and writes `data/leg_categories.json`; cards drop avoid legs and take
prefer legs first, and every category is also a candidate rule in `walk --pre`. A new idea about why legs hit
or miss goes in `bot/legs.py` as a category, not into the card builder as a hunch.

NBA "first game back" is two categories, not one (FINDINGS 27): a team's first game after a league-wide break (PREFER,
but only two events: next test is the February 2027 All-Star break) and a player's own absence (neutral: lost last
season). Count evidence in events and games, not rows, before trusting a category.

`python -m bot resting` tests resting orders (bid under the ask and wait) on every pre-game prop fill: adverse selection
eats the saving, so WAIT means "buy if the ask comes down", never "leave a bid and assume the same edge" (FINDINGS 25).
It needs the raw fills and is run by hand, not in the daily run. `python -m quantsport positions` is the read-only
open-card monitor with the last-leg hedge.

**Pre-game only (owner's decision 2026-11-23):** every bet is placed before the game. No live watcher, no
in-game rules; `pre_game_only` in `data/fund.json`. The in-game double-double under (grade B) is therefore not
bet. `python -m bot walk --pre` is the test that matters now; as of 2026-11-23 no pre-game rule clears it, so
the core sleeve is in cash. Do not restart `python -m bot watch` unless the owner asks for live betting.

## QuantSport (`quantsport/`, added 2026-11-25)
The investment layer on top of `bot/`: `python -m quantsport daily --mode paper` scans every NBA/NFL/NCAAF game
and player market, estimates, runs the 16-step chain (`chain.py`), the independent auditor (`risk.audit`), builds
the four tiers (`tiers.py`), records to `data/quantsport.db` and writes `data/quantsport/dashboard.html`.
Read `docs/ARCHITECTURE.md` and `docs/OPERATING_GUIDE.md` first. Rules that must not be weakened:
- Our probability is Kalshi's price unless a model beat the price on later data (`models/stack.py`). Do not let
  an untested model move the estimate: that manufactures edges out of noise.
- Singles need positive EV at `z_edge` (3) standard errors below the estimate. NO BET on a whole slate is correct.
- A graded category (`bot/legs.py`) moves an estimate only for PREFER categories, only inside the 20-85c range it was
  measured on, using that price band's gap and its wider error bar. Lean categories never move an estimate.
- Availability: a prop on a player listed out or doubtful is NO BET, questionable is WAIT, and none of the three goes
  on a card (`bot/nba_injuries.py` for NBA, nflverse for NFL). Injury status is a gate and a stated fact; it moves no
  estimate until `data/nba_injury_flags.parquet` has enough settled nights to grade it as a category.
- Cards: one leg per game, no game on two cards, pots and weekly allowances from `quantsport/config.py`
  (overrides in `data/quantsport.json`). Same-game needs the explicit `same_game_per_card` override.
- `quantsport/execution.py` is the only path to an order: live_review mode + key + a signed, one-use approval
  typed by the owner at a terminal. Never issue an approval on the owner's behalf.

## Game board (`quantsport/board.py`, `board_page.py`, added 2026-12-01)
The owner's stated target: a public-style predictions site (game board, matchup page per game, a record that only
counts picks saved before kickoff). `python -m quantsport board` saves every upcoming game's projection beside
Kalshi's line (`board_picks` in data/quantsport.db; a started game can never be re-saved), builds
`data/board/board.json` and `data/board/gameboard.html`. Published at https://claude.ai/artifact/RpcqUkzYy3joNBF96Egq3H
(publish gameboard.html with files {"board.json": data/board/board.json}; same file path keeps the URL).
Pick logic (owner's focus, 2026-12-01; FINDINGS 28): every game is (1) the model's margin as a sum of named parts,
(2) Kalshi's line, (3) a pick that follows Kalshi's line unless the model earned a weight over two standard errors once
the line is known (`models/nfl_eff.blend_weight`; currently zero). NFL uses the play-by-play efficiency model
(`models/nfl_eff.py`, `python -m quantsport nflmodel`), which matches the points model's accuracy and can say why.
NBA uses `models/nba_eff.py` (`python -m quantsport nbamodel`): opponent-adjusted team efficiency + the players
available (box-score value x usual minutes; the injury report sets each player's chance of playing) + the points
rating. A new input goes into either model only if it helps on both the tuning seasons and the check seasons (NFL
2023-24 / 2025-26; NBA 2025-26 / 2026-27), judged on margin miss. `docs/MODEL_RESEARCH.md` lists what the best public
models do and what was tested and rejected here: read it before trying an idea again. No public model beats the
closing line; the aim is to get close to it and explain the game. Never present a model-versus-Kalshi gap as a bet.
NBA availability in the walk-forward test is the official injury report as of 5pm ET on game day (`quantsport/sdv.py`,
open data downloaded at run time to data/ext/sdv/, never committed); live games use ESPN's report with the same
measured play rates. `python -m quantsport tune --sport nfl|nba` is the tuning bench (Optuna): a challenger replaces
the live settings only if it gains 0.03 points of margin miss on both halves; every run is logged in
`data/model_registry.json` and promoted settings live in `data/model_params.json`. Do not loosen that rule: the first
NFL search found settings 0.12 better on the tuning seasons and 0.15 worse on the check seasons (FINDINGS 31).
`python -m quantsport replay --start D --end D` runs finished games back through the pick logic using the line our
own scans saw before kickoff (data/qs_scans/); the daily run replays the last seven days and the board's Results page
shows it (FINDINGS 29). Judge the logic there and in `nflmodel`, never on a hand-picked game.
Keep it honest: the page says on every view that the model has not beaten Kalshi, backtest results are labelled as a
backtest, and NFL unit stats describe the matchup without feeding the score. Our own name and design: do not copy
another site's branding, logos or data feed.

## Prop +EV bot (`prop_ev_bot/`, added 2026-12-01)
A self-contained Kalshi-only player prop and combo bot built to the owner's spec; its own README is the guide. Run from
inside the folder with the repo's venv: `python -m pytest tests` (140 tests), `python main.py --sport nba|nfl --mode
backtest|scan|trade [--signal sharp_consensus|ml]`. It reads this repo's `data/prop_pre*.parquet`, `data/results*.parquet` and `data/game_pre.parquet`
as its Kalshi price history; everything else it downloads to `prop_ev_bot/data/` (ignored by git).
Rules that must not be weakened (FINDINGS 32):
- The probability it bets on is Kalshi's price moved toward the model by the weight the model earned on earlier
  out-of-sample markets, less three standard errors (`src/models/blend.py`, weights in `reports/blend_*.json`, rewritten
  by `--mode backtest`). Today that is ~0, so a scan ends in NO BET. Do not bet the raw model: it lost 17% on the NBA.
- A market with a bid-ask gap over 6c has no price; an edge over 25% is a data error; a resting bid is never credited
  with the spread; prices are re-read from the order book before a decision.
- Standard and protected (`...PROT`) markets are separate contracts with separate prices and are never mixed.
- `--signal sharp_consensus` (default since 2026-12-01, owner's request) prices from de-vigged sportsbook lines
  (`src/signals/sharp_consensus.py`): exact half-point line only (Over 6.5 = Kalshi 7+), at least 3 books on both sides,
  disagreement guard, protected markets excluded unless `--allow-protected`. Maker-first router (`ev_engine.route`): edge
  is fair minus (bid + maker fee), never the spread; resting bids are pulled on a 1.5c fair-value drop, a pulled line, or
  15 minutes before the start (`bot.cancel_stale_orders`). It is UNPROVEN: no sportsbook history exists to backtest it and
  it has only run on mock prices (no `ODDS_API_KEY`; the key is a URL parameter and belongs only in the owner's `.env`).
  Never describe its output as an edge until it has a paper record. Production refuses to trade on mock prices.
- Real money needs `--env prod --confirm-live` and `KALSHI_ENV=prod`, `LIVE_TRADING_ENABLED=true`, `PAPER_MODE=false`
  in `.env`, all at once. The demo order path and the combo RFQ path are tested against a mocked exchange only: the
  first real run must be on Demo, and the RFQ quote-side reading must be confirmed there with one small combo.

## Rules
- **Paper only.** Never place real orders (`place --live`, `slip --quote --live`) unless the owner explicitly says to in the
  current conversation, with a stake limit. Defaults: `KALSHI_ENV=demo`, $2 per combo, $10 per day.
- Never commit `.env`, `*.pem`, or API keys. Kalshi keys are RSA files that must stay on the owner's machine.
- Report results as measured, including negative ones. A strategy only counts if it holds out-of-sample.
- `python -m bot social` uses an undocumented Kalshi website API: manual, occasional use only.

## Daily run
`bash scripts/daily.sh` (about 20 minutes): pulls new fills from Hugging Face `TimeSeventeen/Kalshi`, fetches
results from Kalshi, grades paper trades, re-runs the studies, builds tonight's paper cards, and writes
`reports/YYYY-MM-DD.md`. Afterwards commit `data/ledger/`, `reports/`, and the summary parquet/json files
under `data/` that `.gitignore` allow-lists, then push to `main`.

**Trade source closed off (found 2026-12-04):** the Hugging Face dataset `TimeSeventeen/Kalshi` is now gated with manual approval, so
downloads without an approved account return 401 and the last day of fills on disk is 2026-12-01. The fill-based studies stop
updating until the owner requests access on the dataset page and provides a token. Do not look for a way around the gate.

Raw trade files (`data/trades/`, ~25 MB per day) are not in git. Summaries (`data/fills_agg.parquet`,
`data/first_touch.parquet`) are, and are updated incrementally — never rebuild them on a machine that
lacks the full raw history.

## Network
Needs: api.elections.kalshi.com, huggingface.co, us.aws.cdn.hf.co, cas-bridge.xethub.hf.co, site.api.espn.com
(NBA injury report), github.com release downloads (nflverse, sportsdataverse). stats.nba.com
blocks cloud IPs; the Hugging Face game-log dataset is the stats source.

Kalshi's public (no key) rate limit allows only about 15 market-listing calls a minute (measured 2026-11-29; a listing
call costs 50 tokens against a refill of about 14 a second). `Kalshi.markets()` therefore keeps each series' listing
on disk for `KALSHI_LIST_TTL` seconds (default 900; 0 = off) under `data/ext/kalshi_lists/`, each market carrying
`_fetched`. Listings are for screening only: anything that could back an order re-reads the order book and its age is
checked. An authenticated read-only key would lift the limit; that is the owner's step.

## Tests
`python -m pytest -q tests` (49 tests, ~30 s).
