# QuantSport operating guide

Everything runs without a Kalshi key and places nothing.

## Start
```
git clone https://github.com/manwhatopps/kalshi-nba-bot && cd kalshi-nba-bot
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q tests            # 29 tests
```

## Daily investment analysis
```
python -m quantsport settle                 # grade yesterday's paper positions and decisions
python -m quantsport daily --mode paper     # scan, estimate, chain, audit, tiers; opens paper positions; writes the dashboard
python -m quantsport performance            # P&L by tier, calibration by sport and market
```
`bash scripts/daily.sh` does all of this plus the older studies and writes `reports/YYYY-MM-DD.md`.
`--mode research` analyses without touching the paper book.

## Reviewing the investment cards
* Terminal: the report printed by `daily` (sections 3-6 are the four tiers).
* `data/quantsport/dashboard.html`: fund, scanner, each core decision with its 16-step thesis, each card with legs,
  portfolio limits, performance, and the model-versus-price table.
* A card says PENDING QUOTE: it may be bought only if Kalshi's quote pays at least the WALK-AWAY multiple. Check a
  combo you built by hand with `python -m bot combo "<link>"`; hedge a live one with `python -m bot hedge`.

## Weekly research
```
python -m quantsport research     # re-tune the rating models and re-test them against Kalshi's prices
python -m quantsport backtest     # walk-forward tables, the negative control, Monte Carlo of the card pots
python -m bot legs                # re-grade the leg categories
```
`research` needs the raw fill files for NBA/NFL prices (`python -m bot trades --download`).

## Changing risk settings
`python -m quantsport config` prints them; `python -m quantsport config --set z_edge=3 kelly_fraction=0.25` writes
`data/quantsport.json`. Card rules: `same_game_per_card` (1 = the diversification rule; raising it is the explicit
override and every such card is labelled), `reuse_game_across_cards`, `budget`, `weekly_spend`, `min_keep`.

## Paper trading
`mode: "paper"` (default). Accepted singles are filled at the real order book; cards are assumed bought at their
walk-away payout, because no public data or keyless API gives a real combo quote. Paper card results therefore test
the leg probabilities, not what a market maker would actually pay.

## Before any live order (none of this is done)
1. Kalshi account eligible in your state; read Kalshi's developer agreement.
2. API key created with only `read` and `write::trade` scopes, stored on YOUR machine; `.env` with
   `KALSHI_API_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH`, `KALSHI_ENV=prod`. Never in the repo, a chat or an env panel.
3. `python -m quantsport approve --init` at a terminal (creates the approval key outside the repo).
4. `python -m quantsport config --set mode='"live_review"'`.
5. Each order: `python -m quantsport tickets`, then `python -m quantsport approve N` and type the confirmation.
   The approval is bound to that market, side, limit, quantity and maximum cost, lasts 10 minutes, works once.
6. The sending call (`execution.place_approved`) and the combo quote path (`python -m bot slip --quote`) have never
   run against a live account. Test both on Kalshi's demo environment first.
7. A track record: the chain has accepted zero singles so far. Do not enable live trading to "see what happens".

## Reading the watch-list record (added 2026-11-27)
`python -m quantsport performance` prints a WATCH-LIST RECORD: every bet the chain said WAIT on, graded as if it had
been bought at the ask it saw, one position per player, prop type and day. It is the live test of the category
estimates. Read it only when it says "enough to read" (200 positions over 40 games); before that the error bar is
too wide to mean anything. "Closing-line value" is where the price for our side stood just before the game compared
with the ask we saw: consistently positive means the market keeps moving toward our side, which is the earliest
honest sign an estimate has something in it.

NFL prop theses quote the official weekly injury report (read fresh on each run). "Has not posted game statuses yet"
means the team's Friday report is not out: availability is not confirmed. `python -m quantsport research` now also
picks up new college football price history from `data/history_v2/` without needing the raw fill files.

## Open positions and hedging (added 2026-11-27)
`python -m quantsport positions` (also in the daily report and on the dashboard) shows each open card: legs won,
legs still to play with their current prices, the chance it still cashes and what it is worth now. Kalshi combos
cannot be sold back. When exactly one leg is left the monitor prints three hedges on the opposite side of that leg:
break-even (get the stake back if it misses), Kelly (the size that maximises long-run growth; usually zero for
small cards) and lock (same result either way). Every hedge gives up expected value, shown in dollars: hedge to
cut a swing that is too big for the bankroll, not as a habit. The monitor only reads; it places nothing.

## Resting orders (added 2026-11-27)
`python -m bot resting` measures what would have happened to bids left a few cents under the ask before games.
Result: bids fill about a third of the time at 2c under, and the ones that fill lose more often, so the return is
no better than paying the ask. A WAIT decision therefore means "buy if the ask itself drops to the wait price".

## NBA injury report (added 2026-11-27)
`python -m bot injuries` prints tonight's report as the prop logic reads it. A prop on a player listed out or doubtful
is NO BET, questionable is WAIT, and none of them can be a card leg. The report is read at run time; a status can
change in the hour before tip-off, so re-run close to the game before acting on any NBA prop. Needs the host
`site.api.espn.com` in the environment's allowed hosts.

## Game board (added 2026-12-01)
`python -m quantsport board` (also in the daily run) refreshes the game board: every NFL, NBA and college football
game Kalshi lists, with the rating model's projected score, Kalshi's own margin, total and win chance read off its
price ladder, and a matchup page (NFL: unit rankings, pass rate, tempo and weekly form from play-by-play). Each run
saves the projection for games that have not started; the last save before kickoff is locked and graded on the Results
view. The season backtest is shown separately and labelled. The page is `data/board/gameboard.html` plus
`data/board/board.json`.
