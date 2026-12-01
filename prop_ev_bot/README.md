# Kalshi NBA / NFL player prop +EV bot

Kalshi only. It prices player props (and combos) from a distribution model, charges itself the exact Kalshi fee and the
order-book slippage, and trades only what is still worth it afterwards. **It starts in paper mode on the Demo exchange
and cannot send a real-money order unless four separate switches are turned on.**

## Signal 1 (default): sharp sportsbook consensus, maker first

Added 2026-12-01 because of the result below: the box-score model cannot see lineups, injuries or sharp money, and
sportsbooks can. `--signal sharp_consensus` prices each Kalshi prop from de-vigged sportsbook prices instead of from the
model; `--signal ml` keeps the old path.

**Status: built and tested, not yet proven.** There is no archive of sportsbook prop prices here, so this signal has no
backtest. Every run so far used mock book prices. Treat it as a hypothesis to paper-trade, then run on Demo, before any
money: it has earned nothing yet.

How a contract gets a fair value (`src/signals/sharp_consensus.py`):

* **Exact line only.** Over 6.5 is Kalshi's `7+` YES and Under 6.5 its NO. Over 6.5 is never used for `6+` or `8+`, and a
  whole-number line (which can push) is never used. No exact line, no price.
* **Same player, same game.** Names lose accents, punctuation and Jr./Sr./III and go through a nickname table; the game
  date and both teams must agree.
* **De-vig per book**, power method by default (`--devig multiplicative|shin`).
* **At least 3 books** quoting both sides of that exact line (`MIN_BOOKS`). One-sided prices (most books' anytime
  touchdown, alternate lines) cannot be de-vigged and are skipped.
* **Weighted consensus**: Pinnacle and Circa 3, BetOnline 2, DraftKings, FanDuel and LowVig 1.5, most others 1, soft
  books less. Kalshi itself is never counted.
* **Disagreement guard**: if the books' no-vig numbers spread by more than `MAX_BOOK_STD` (3 points) the line is treated
  as stale and rejected.
* **Protected markets are not compared** unless `--allow-protected`, which converts the standard fair value to the
  protected contract's worth and then shaves `PROTECTED_HAIRCUT` off the side being bought.

How it is traded (`route()` in `src/strategy/ev_engine.py`):

* **Maker (first choice, spread of 2c or more):** rest at the highest price that still leaves `MIN_MAKER_EV_PCT` (2%)
  between fair value and the bid plus the exact maker fee. Edge is `fair - (bid + maker fee)` and nothing else: the
  width of Kalshi's spread is never counted. The bid never crosses (at most 1c under the ask) and is not posted behind
  the current best bid.
* **Taker (1c spreads):** only if the book-walked average price returns `MIN_TAKER_EV_PCT` (2.5%) after the exact taker
  fee and the best price level holds `MIN_ORDERBOOK_LIQUIDITY_USD`.
* **Stale-quote protection** (`cancel_stale_orders()` in `src/execution/bot.py`), run every `CONSENSUS_POLL_SECONDS`
  before anything new is placed. A resting bid is cancelled when its fair value has fallen 1.5c, when the books stop
  giving a trusted price for that exact line (pulled, fewer than 3 books, or disagreeing), or 15 minutes before the
  start. The bid is also sent with that cutoff as its expiry, so Kalshi removes it even if the bot is down.
* **Combos:** each leg's probability is the book fair value; legs are joined with the measured correlations through the
  Gaussian copula, and a maker's quote is accepted only at or below the walk-away price after the combo fee.

Two choices of mine that go beyond the brief; both can be switched off:

* `CONSENSUS_SE_SHADE=1.0` takes one standard error of the consensus off the side being bought, so an edge smaller than
  the books' own disagreement is not acted on. Set 0 to use the consensus as it is.
* Maker is preferred whenever the spread allows it, even when taking would also clear, because it pays no taker fee.

What you need to run it for real:

* `ODDS_API_KEY` from the-odds-api.com in your own `.env`. The key is sent as a URL parameter; the code never logs a URL.
* Budget for credits. As I understand their pricing, one game costs markets x regions per request: the default nine
  markets and three regions is 27 credits a game, so an 8-game slate polled every minute is about 13,000 credits an hour.
  Naming up to ten books in `ODDS_BOOKMAKERS` counts as one region. Check this against your plan before polling.
* Expect far fewer matches than the mock shows: books post one main two-way line per player and stat, Kalshi lists a
  ladder, and only the exact line is used.
* With no key and no `ODDS_API_FIXTURE`, the scan runs on **mock** book prices built from Kalshi's own midpoints. The
  output is labelled MOCK, proves only that the pipeline runs, and production refuses to trade on it.

```bash
python main.py --sport nba --mode scan --signal sharp_consensus            # the default signal
python main.py --sport nba --mode scan --odds-fixture saved_odds.json      # saved Odds API responses instead of the network
python main.py --sport nba --mode trade --env demo --cycles 30             # maker-first loop; PAPER_MODE=true sends nothing
```

## Signal 2: the box-score model (`--signal ml`), and what its backtest says

Walk-forward test on real Kalshi pre-game taker prices, every prediction made on games the model had not seen
(`python main.py --sport nba --mode backtest`, run 2026-12-01):

| | NBA | NFL |
| - | - | - |
| Settled prop markets scored | 64,342 | 27,358 |
| Period | 2025-11-18 to 2026-11-24 | 2025-10-06 to 2026-11-23 |
| Log loss, model | 0.5735 | 0.5957 |
| Log loss, Kalshi's price | **0.5481** | **0.5428** |
| Brier, model / Kalshi's price | 0.1927 / 0.1854 | 0.1955 / 0.1840 |
| Betting the model's disagreements, after fees | 682 bets, **-17.3%** (t = -3.8) | 217 bets, -3.6% (t = -0.5) |
| Closing-line value of those bets | -1.05c per contract | -1.36c per contract |
| Bets under the rule the bot actually uses | **0** | **0** |

Kalshi's price predicts these markets better than the model does, and betting against it on the model's say-so loses
money. So the bot does not do that. The probability it bets on is Kalshi's own price, moved toward the model only by the
weight the model has **earned** against that price on earlier out-of-sample markets, minus three standard errors
(`src/models/blend.py`). Today that weight is 0.010 for NBA assists and zero for every other stat, so a scan ends in
**NO BET**. That is the system working, not a fault: it will start betting when a better model earns weight in the
backtest, and not before. The full numbers are in `reports/backtest_nba.json` and `reports/backtest_nfl.json`.

## Quick start

```bash
cd prop_ev_bot
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # defaults: KALSHI_ENV=demo, PAPER_MODE=true, LIVE_TRADING_ENABLED=false
python -m pytest tests               # 140 tests, about 40 seconds, no network

python main.py --sport nba --mode backtest            # walk-forward test of the box-score model on real Kalshi prices
python main.py --sport nba --mode scan                # read-only scan, sportsbook-consensus signal (mock books without a key)
python main.py --sport nba --mode scan --signal ml    # read-only scan priced by the box-score model
python main.py --sport nfl --mode scan --days 6
python main.py --sport nba --mode trade --env demo    # Demo exchange; with PAPER_MODE=true nothing is sent
```

`scan` reads production market data (prices only: nothing is signed, nothing can be sent). Without a key Kalshi allows
about 15 market-listing calls a minute, so a full scan takes two to three minutes.

## Getting a Kalshi API key and testing on Demo

1. Create a **Demo** account at https://demo.kalshi.co (separate from your real account; it uses play money).
2. Profile Settings -> API Keys -> **Create New API Key**. Ed25519 is selected by default; keep it (RSA also works).
   Kalshi shows the private key **once**: save it to a file outside this repository, for example
   `~/.kalshi/demo_ed25519.pem`, and `chmod 600` it. Copy the Key ID shown beside it.
   To keep the private key from ever leaving your machine, generate the pair yourself and paste only the public key:
   ```bash
   openssl genpkey -algorithm ed25519 -out ~/.kalshi/demo_ed25519.pem
   openssl pkey -in ~/.kalshi/demo_ed25519.pem -pubout          # paste this output into the public key field
   ```
3. In `.env`: `KALSHI_ENV=demo`, `KALSHI_API_KEY_ID=<the key id>`, `KALSHI_PRIVATE_KEY_PATH=~/.kalshi/demo_ed25519.pem`.
4. `python main.py --sport nba --mode trade --env demo` with `PAPER_MODE=true`: the orders it would send are written to
   `data/orders_paper.jsonl`. Set `PAPER_MODE=false` to place them on the Demo exchange.
5. Never commit `.env` or a key file (`.gitignore` already excludes them). Your clock must be within 30 seconds of Kalshi's.

### Real money

Off by default and deliberately awkward. All of these must be true at once, otherwise the run is refused before any
request is made: `--env prod` **and** `--confirm-live` on the command line, and in `.env` `KALSHI_ENV=prod`,
`LIVE_TRADING_ENABLED=true`, `PAPER_MODE=false`. Given the results above there is no reason to turn it on.

## How it works

| Part | File | What it does |
| - | - | - |
| Fees | `src/kalshi/fees.py` | Taker `M x 0.07 x C x P x (1-P)`; maker 0, 25% or 50% of that by series `fee_type`; rounding as Kalshi applies it; break-even and net EV |
| Signing | `src/kalshi/auth.py` | Ed25519 and RSA-PSS (SHA-256), the three `KALSHI-ACCESS-*` headers |
| Client | `src/kalshi/client.py` | Async `httpx` + `websockets`; fixed-point strings to `Decimal`; read and write token buckets; backoff on 429; series discovery with standard and protected markets kept apart; V2 orders |
| Combos | `src/kalshi/mve_rfq.py` | Create the combo market, request quotes, accept only at or below the walk-away price, otherwise let the RFQ expire |
| Data | `src/data/` | NBA box scores (sportsdataverse, or `nba_api`), NFL stats (nflverse, or `nfl_data_py`), injury reports, Kalshi's own spread and total, real Kalshi price history, optional sportsbook benchmark |
| Features | `src/features/pipeline.py` | Rolling form, minutes and usage, rest, pace, defence versus position, market lines, teammates listed out. Every input is dated before the game |
| Model | `src/models/prop_model.py` | LightGBM quantile regressions (points, PRA, yards) and count models (rebounds, assists, threes, receptions, touchdowns) giving a full distribution, so any line can be priced; isotonic calibration on a later slice, clamped to 0.15 |
| Weight | `src/models/blend.py` | How far the model may move Kalshi's price: fitted on earlier markets, less three standard errors |
| Sharp signal | `src/signals/sharp_consensus.py` | The Odds API client, exact line mapping, name matching, de-vig (power, multiplicative, Shin), weighted multi-book consensus and its guards |
| Correlation | `src/models/correlation.py` | Measured same-game correlations and a Gaussian copula for the joint probability of a combo |
| EV engine | `src/strategy/ev_engine.py` | Both sides, book VWAP for the size it would buy, quarter Kelly, taker versus resting bid, lot-size and liquidity guards, per-trade / game / player / day limits |
| Combo builder | `src/strategy/combo_builder.py` | Legal leg sets, joint probability, walk-away price |
| Backtest | `src/backtest/walk_forward.py` | Folds that only move forward; log loss, Brier, calibration, fee-adjusted ROI, closing-line value, drawdown |
| Run | `src/execution/bot.py`, `main.py` | Scan, trading loop (reconcile, cancel stale orders, re-check the book, order, record), alerts |

### No look-ahead

`tests/test_no_leakage.py` rewrites one game's box score to 999 (and, separately, a whole day's) and checks that every
feature dated on or before that game is bit-for-bit unchanged, and that later rows do change. The backtest has the
matching test: changing results after a fold starts cannot change that fold's predictions.

### Standard and protected player markets

They are separate series (`KXNBAPTS` and `KXNBAPTSPROT`), with separate order books and prices, and they settle
differently: a protected contract is refunded at the pre-game price if the player leaves in the first half, does not
return, and has not reached the line. The bot tags every market with its class, never mixes their prices, and compares
each with its own market.

### Guards that came out of running it on live markets

* A market whose bid and ask are more than `MAX_SPREAD_FOR_PRICE` (6c) apart has no usable price and is skipped.
* An "edge" above `MAX_NET_EV_PCT` (25%) is treated as a data error.
* A resting bid is not credited with the spread: measured on Kalshi props, adverse selection eats that saving.
* Prices are re-read from the order book just before a decision; the listing can be a minute old.
* A player listed out or doubtful is NO BET, questionable is WAIT.

## Where Kalshi's documentation differs from the brief this was built to

Checked against docs.kalshi.com on 2026-12-01; the code follows the documentation.

* **Fee rounding.** The trade fee is rounded up to $0.000001, then the balance moves on a $0.0001 grid, so tiny orders
  pay a little extra. The lot-size guard is built on that.
* **Combo RFQ.** The request names the combo's `market_ticker` (made first with
  `POST /multivariate_event_collections/{collection}`) and takes `contracts_fp` or `target_cost_dollars` plus a required
  `rest_remainder`. `mve_collection_ticker` and `mve_selected_legs` are fields of the RFQ that comes back, not of the request.
* **Quote sides.** A quote carries the maker's `yes_bid` and `no_bid`. The docs do not spell out which `accepted_side`
  buys YES. The engine checks the price under both readings and uses the worse one, infers the reading from the quote's
  size fields when present, and after a fill checks which side it holds, halting combos if it is the wrong one.
  **Confirm this on Demo with one small combo before relying on it.**
* **Hosts.** Demo is `external-api.demo.kalshi.co`; production `external-api.kalshi.com`. The client falls back to the
  older hosts when the first is unreachable.
* **Daily loss cap.** Pre-game bets are all placed before any result is known, so the 6% cap is enforced on money at
  risk: open stakes plus today's losses cannot exceed it.

## Known limits

* The early-exit rate behind the protected-contract adjustment comes from box scores and is capped at 2%; measuring it
  properly needs play-by-play.
* Combo correlations come from box scores and have not been tested against settled combo prices. Earlier work in this
  repository found combo makers quote well under fair value, so expect quotes to be rejected.
* The backtest fills at the price a real taker paid about an hour before the game, with at most 200 contracts per
  market, and does not simulate resting orders.
* The sportsbook-consensus signal has never been run on real book prices or backtested; see its section above.
* Demo trading and the live RFQ flow are covered by tests against a mocked exchange. They have not been run against
  Kalshi with a real key, because no key exists in the build environment.
