# crisis-lab

Event study of the 2026 equity-market crises in Korea and Turkey, plus a tool that stress-tests a portfolio against them and sends Telegram alerts.

> Disclaimer. This is analytics and education, not investment advice. It gives no buy or sell signals. Historical episodes and stress tests do not predict future losses.

Live demo: *link added after deployment to Streamlit Community Cloud* · Stack: Python, DuckDB (SQL), pandas, Plotly,
Streamlit, pytest, Telegram Bot API.

Every number in this README, in the reports and in the app comes from code in this repository.

## Research questions
1. Crisis episodes (Korea, Turkey 2026). Which days count as crashes under a fixed rule, rather than by headlines? How deep did each drawdown go, how fast did prices recover, and what did the currency and trading volume do? Report: [reports/event_study.md](reports/event_study.md)
2. After a crash day. What did the index do 1, 5 and 20 trading days after a crash day, compared with any day? Bootstrap CIs, for Korea and Turkey. Report: [reports/after_crash_days.md](reports/after_crash_days.md). *This replaces the planned retail-flow study: KRX investor-group data is unavailable.*
3. Turkey. How did fund flows react to the 2026 BIST crash? How much of the change in fund assets came from price, and how much from investor flows? Which funds stand out on transparent screening flags? Report: [reports/tefas_funds.md](reports/tefas_funds.md). *The TEFAS export ends 2026-08-21, so the September episode is not covered.*
4. Portfolio. How would a portfolio behave in these episodes and in user-defined shocks? Which transparent risk class does it fall into? Report: [reports/portfolio_demo.md](reports/portfolio_demo.md) (synthetic portfolio, % only).

## Data sources and access (checked at stage 1)
| Source | Use | Access |
|---|---|---|
| yfinance | KOSPI `^KS11`, BIST 100 `XU100.IS`, USDKRW `KRW=X`, USDTRY `TRY=X`, controls `^GSPC`, `^SOX` | Works without a key. Daily OHLCV. FX and `^SOX` have no volume. |
| pykrx / KRX | (not used) | data.krx.co.kr blocked this client as abusive traffic. Automated KRX access is disabled in the code. Korea uses Yahoo only. |
| ECOS (Bank of Korea) | Korean macro data and FX | Free key `ECOS_API_KEY`. The public `sample` key returns 10 rows only. |
| EVDS (CBRT) | Turkish macro data and FX | Free key `EVDS_API_KEY` (EVDS3). |
| FRED | Fallback | Free key `FRED_API_KEY`, via `api.stlouisfed.org`. |
| TEFAS | Turkish funds | The site is protected against bots, so there is no automated download here. The analysis uses a CSV export placed in `data/raw/TEFAS/` (gitignored): prices since 2016; assets, shares and investors daily from Feb 2026; data ends 2026-08-21. |

Run `python scripts/check_sources.py` to re-check access from your own network.

## Methodology
### Event study (stage 3)
- Crash day: the index close-to-close return is at or below −`crash_threshold_pct` (config). The threshold is chosen near
  the 1st percentile of daily returns for both indices; the generated report shows the distribution and a sensitivity table.
- Episode: crash days at most `merge_gap_days` trading days apart. Day 0 is the first crash day, and the base is the close on day −1.
- Metrics, computed in SQL (`sql/10–13`, window functions and ASOF joins): depth and days to trough within `window_after` days;
  days until the day −1 level is regained, or "not recovered"; local currency vs USD; day-0 volume relative to its 20-day mean.
- Shock labels: global / sector / country-specific, plus currency-stress and liquidity tags. They come from measurable features
  (S&P 500 and SOX in the adjacent US session, chip stocks' move beyond their beta, FX, volume, rebound speed). They are an
  interpretation, not a reported cause.
- Data cleaning (`sql/01_clean.sql`): incomplete current-day bars, vendor placeholder bars, holiday rows and volume-unit breaks are
  flagged and excluded with a stated reason, never silently.
- Run: `python scripts/run_event_study.py` → `reports/event_study.md`, `reports/figures/*.html`, `data/demo/episodes.parquet`.

### Turkish funds (stage 4D)
- Price vs flow: Δ(shares·price) = shares₍t−1₎·Δprice + Δshares·price₍t₎. Reported assets equal shares × price within 1% on every
  kept row, so the split is exact (`sql/30_tefas_base.sql`). Share-count glitches (a jump that reverses at the next snapshot) are
  flagged and their flows excluded.
- Episode flows: cumulative net flow by category from day 0, scaled by day −1 assets, and the first day each category's outflow
  reached the threshold (`sql/31`).
- Screening flags (`sql/33`): smooth returns vs category peers, return autocorrelation, return-to-risk outliers, concentration in
  an illiquid or untypical asset class, illiquid holdings, growth driven by inflows, investor surge. Cash-like funds are exempt
  from the smoothness-type flags. These are outliers to look into, not a fraud verdict. Coupon and borrowing-cost flags need
  issuer data that the export does not contain.
- Run: put the TEFAS CSV export in `data/raw/TEFAS/`, then `python scripts/build_tefas.py && python scripts/run_tefas.py`.

### Portfolio, stress tests, risk class (stage 5)
- Input: a universal CSV (`ticker, quantity, entry_price, currency, entry_date`) or an IBKR Flex Query export, section
  Open Positions (a read-only file you download; no API, no trading permissions). Include at least these fields:
  Symbol, Quantity, Mark Price, Cost Basis Price, Currency, Asset Class, Report Date, ISIN (field names from IBKR's
  [Open Positions reference](https://www.ibkrguides.com/reportingreference/reportguide/open%20positionsfq.htm)).
  Open Positions has no listing exchange, so a symbol is matched to Yahoo by trying the suffixes for its currency
  (KRW → .KS/.KQ, TRY → .IS). If several match, the position is flagged; add it to `data/private/ticker_map.csv`.
  Non-stock asset classes are flagged, not dropped.
- Validation: unknown tickers, missing values, duplicates, unknown currencies, positions without market data. Every
  problem is listed, nothing is guessed.
- Betas: single-factor OLS on weekly local returns against the home index (KOSPI, BIST 100, S&P 500), plus a separate
  regression on the sector index (SOX) for tagged chip stocks. Each beta shows R² and the number of observations, and fits
  with fewer than `min_observations` or R² below `min_r2` are flagged.
- Hypothetical scenarios (`stress.scenarios`): local move = beta × index shock. When the home and sector indices are both
  shocked, the larger move is used, never the sum. The currency move is applied exactly: (1 + local) / (1 + FX shock) − 1.
- Historical scenarios: the current holdings replayed from day −1 to the index trough of every confirmed 2026 episode and
  the controls (March 2020, 2022). Positions without prices are proxied by beta × index move and marked.
- Risk class: a 0–100 score from volatility, maximum drawdown, top-5 share, HHI, beta, largest country share, foreign-currency
  share and the worst stress loss. Each metric is scaled linearly between a "low" and a "high" anchor, then weighted
  (`risk_score` in `config.yaml`). Levels: low / moderate / high / very high. The report shows how every component
  contributed. The anchors are judgement calls, so the class is conditional on them.
- Demo vs private: demo writes % only to `reports/` and `data/demo/`. Private mode reads `data/private/` and writes
  amounts only to `data/private/out/` (gitignored).

## Limitations
- There are few episodes, and their event windows overlap (many 2026 Korean episodes start inside the previous one's window). The results are descriptive, not causal.
- Betas estimated from history are unstable in crises. Linear stress tests and VaR understate tail losses.
- The risk class depends on the chosen thresholds and weights (see `config.yaml`).
- The Turkish fund ids are anonymized in the public version. A fund with unusual metrics in a small category could
  still be recognisable, so the flags must be read as screening outliers, never as findings about a named fund.

## Project layout
```
config.yaml           thresholds, tickers, windows (empty values are set from data at later stages)
APIS.example.txt      key names; copy to APIS.txt (gitignored) and fill in
sql/                  DuckDB SQL (analysis lives here)
src/crisislab/        loaders, metrics, stress, alerts
scripts/              check_sources, build_demo_data, precommit_check
data/demo/            derived results and a SYNTHETIC portfolio (committed; raw vendor prices are not)
data/private/         your real portfolio (gitignored)
app/streamlit_app.py  Streamlit app
tests/                pytest
```

## Run
```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
cp APIS.example.txt APIS.txt                          # fill in keys (optional for demo)
python scripts/build_demo_data.py                     # downloads prices locally (not committed) + synthetic portfolio
python scripts/run_event_study.py && python scripts/run_after_crash.py   # stage 3-4C results
python scripts/build_tefas.py && python scripts/run_tefas.py            # needs your TEFAS export in data/raw/TEFAS/
pytest
streamlit run app/streamlit_app.py                    # demo mode by default
python scripts/run_portfolio.py                       # demo portfolio stress test → reports/portfolio_demo.md
CRISISLAB_MODE=private python scripts/run_portfolio.py   # data/private/portfolio.csv or ibkr_flex.(xml|csv) → data/private/out/
CRISISLAB_MODE=private streamlit run app/streamlit_app.py
```

Portfolio CSV columns: `ticker, quantity, entry_price, currency, entry_date`.

## Streamlit app and deployment
The app (`app/streamlit_app.py`) has six tabs: crises, after a crash day, Turkish funds, portfolio (CSV upload),
stress tests and risk class, and alerts. The public deployment reads only the derived files in `data/demo/`.
Raw Yahoo prices are not in the repository (vendor terms), so an uploaded portfolio is analysed with prices
downloaded at that moment.

Deploy on Streamlit Community Cloud: push the repository to GitHub, then open share.streamlit.io, click Create app,
choose the repository and branch, set the main file to `app/streamlit_app.py`, and set Python 3.12 in the advanced
settings. The app needs no secrets and always runs in demo mode. Never set `CRISISLAB_MODE=private` on a public
deployment.

## Telegram bot
Setup
1. Create a bot with @BotFather (`/newbot`) and put the token in `APIS.txt` as `TELEGRAM_BOT_TOKEN`.
2. Send `/start` to your bot. Read your numeric chat id from `https://api.telegram.org/bot<token>/getUpdates`
   (`message.chat.id`), then put it in `ALLOWED_CHAT_IDS`. Separate several ids with commas.
3. Test without sending: `python scripts/bot.py check --dry-run`.

Commands (`python scripts/bot.py poll`):
- Portfolio: `/status` (day change, distance from the high, risk class), `/risk` (score breakdown), `/stress` (worst scenarios).
- Watchlist of any Yahoo Finance symbol (stocks `AAPL`, `005930.KS`; crypto `BTC-USD`, `ETH-USD`):
  - `/watch TICKER [move%]` adds a ticker, optionally with your own threshold. Unknown symbols are rejected, not guessed.
  - `/unwatch TICKER` removes it, and `/list` shows each ticker's day change.
  - `/price TICKER` shows the latest price, 1d/1w/1m/YTD/1y changes, the distance from the 252-day high and low, and the S&P 500 for comparison.
  - `/chart TICKER [1mo|3mo|6mo|1y|2y|5y]` sends a PNG: the price indexed to 100 against the S&P 500, plus daily volume. Yahoo has no
    buy/sell split, so volume bars are colored only by whether the day closed up or down.
- `/alerts` (current rules), `/pause` and `/resume` (automatic alerts).

The bot answers allowed chats only. Messages from any other chat are ignored without a reply.

Automatic alerts (`python scripts/bot.py check`, run on a schedule):
- the portfolio falls at least `portfolio_drawdown_pct` below its high;
- the risk class changes;
- a position, country or foreign-currency share goes above its limit;
- optional daily summary;
- watchlist: a sharp move against the previous close (`watch.move_pct`, default ±5%, crypto ±8%, or your own threshold per
  ticker), and a new 20- or 252-day high or low (`watch.breakout_days`).

Yahoo quotes can be delayed. For the watchlist, the latest bar can be today's unfinished session.

Spam protection: each event is sent once (dedup key = rule + subject + event), and the same rule and subject are not
repeated within `cooldown_hours`. A failed delivery is not marked as sent, so it is retried on the next check.
`data/state/sent.log` records the time, the rule, a hashed key and the outcome. It contains no message text, tickers,
amounts or chat ids. Messages show percentages. Absolute amounts appear only in private mode with
`alerts.show_amounts: true`.

Where to run the scheduled check

| Option | How | Limitations |
|---|---|---|
| Your PC: Windows Task Scheduler / cron | `schtasks /Create /SC HOURLY /TN crisis-lab /TR "<repo>\.venv\Scripts\python.exe <repo>\scripts\bot.py check"`, or a crontab line on Linux/macOS | Runs only while the computer is on. Private data never leaves your machine. |
| Cheap VPS + systemd timer (or cron) | `bot.py check` on a timer, plus `bot.py poll` as a service for commands | Costs money and needs maintenance. The private portfolio and keys live on the server, so protect it. |
| GitHub Actions `schedule` | A workflow runs `bot.py check` with the token in repository secrets | Scheduled runs can be delayed. There is no persistent disk, so the dedup/cooldown state must be stored as a cache or artifact. Use it only for the demo bot: the real portfolio must not go into the repository. |
| Streamlit Community Cloud | — | Not suitable. It hosts the web app, has no scheduler or background workers, and idle apps go to sleep. |

The public demo bot runs with `mode: demo` (synthetic portfolio, % only) and never reads `data/private/`.

## Privacy
- Keys live only in `APIS.txt` or `.env`, or in environment variables. All of these are gitignored.
- The real portfolio lives only in `data/private/`, which is gitignored.
- Demo mode shows results in % only.
- `python scripts/precommit_check.py --install` installs a git hook that blocks commits containing secret paths, key values or token-shaped strings.

## Stock screener (app tab "Stock screener", `src/crisislab/screener.py`)
Filters by P/E, forward dividend yield, EV/EBITDA, ROE, net debt / EBITDA, revenue growth, market cap (USD),
markets and sectors, over Yahoo's equity screener. Settings are in `config.yaml` under `screener`.
- Markets: every Yahoo region except China, Hong Kong, Russia, South Africa and Egypt. Yahoo filters by listing
  venue, not by company, so companies are also dropped by reporting currency (e.g. PetroChina trades in Frankfurt
  but reports in CNY) and, for the enriched rows, by profile country (China, Hong Kong, Macau, Russia, Africa).
- Secondary venues (Frankfurt, OTC, Cboe Europe, NEO, ...) are removed and each company keeps its most traded
  listing. Cross-listings are kept only in the US (ADRs); others, such as Brazilian BDRs, are dropped.
- Market caps are converted to USD with Yahoo FX rates; prices quoted in sub-units (GBp, ILA, KWF) are handled.
- The largest rows get the company profile (country, sector, EBITDA margin, ROE, debt / equity, payout) and news:
  items over the last 7 days (Yahoo returns about 10, so 10 means "10 or more"), the latest headline, and words
  from a transparent list (investigation, lawsuit, downgrade, dividend cut / buyback, upgrade, ...).
- A `check` column says when a row needs a second look (dividend yield above 10%, missing P/E, EV/EBITDA out of
  range, payout above 100%). Free fundamentals have gaps and mix-ups.

A screen lists companies that match numbers; it is not a recommendation to buy or sell anything.
