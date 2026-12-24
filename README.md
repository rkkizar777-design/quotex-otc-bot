# Quotex OTC — 30s-Early 1m Currency-Pair Signal Bot

Everything lives in `D:\my coding project\quotex bot`. Pure Python 3.13 (stdlib +
`requests` + `websockets`, already installed). Currency pairs only, no order placement.

## How the bot actually works (exact timing)
1. **Import max history** — 2,000 1m candles for each of the 28 live Quotex OTC
   currency pairs from `https://xcharts.live/api/market/quotex/` (public chart
   Referer header, no login). Stored append-only in `data/candles/<pair>/<UTC-day>.csv`.
2. **All-combinations 1m TA search** (`core/strategy.py`) — 44 causal basic indicators
   (EMA/SMA, MACD, RSI, Bollinger, Stochastic, ATR breakout, momentum, slope, range,
   engulfing, hammer, inside bar, streaks) combined into ~1,500 rules per pair
   (singles, all 2-condition ANDs, plus filtered rules), scored with 4 walk-forward
   folds. **The best strategy is selected FOR EACH PAIR** → `config/strategies.json`.
   No two pairs share the same algo unless they genuinely rank the same.
3. **Decision at T - 30 seconds** — 30 seconds before a new 1m candle starts (T),
   all 28 pair strategies are evaluated using ONLY completed candles up to T-60
   (no lookahead). The highest-ranked firing pair emits ONE signal, max one every
   4 minutes. It never shuts off.
4. **Real 1m result** — trade runs from T to T+60. When that candle closes, the
   real `close` vs `open` decides **WIN / LOSS**, logged to `logs/live_signals.csv`.
5. **Continuous learning & long-term memory**
   - `core/learner.py`: adaptive online logistic-regression weights + calibration
     updated on **every resolved 1m candle** across all pairs, saved to
     `weights/live_weights.json` + versioned snapshots.
   - `core/time_memory.py`: remembers best/worst 4h UTC blocks, weekdays and months
     with proof (signals, wins, losses, win rate, expectancy), selects a better
     strategy **for each (pair, time slot)** once enough history exists, and tracks
     per-pair live form. Stored in `memory/time_memory.json` — permanent memory.
   - Strategies are re-optimized from the growing archive every 30 minutes.
6. **Live website** — `http://localhost:8765` (`dashboard/index.html`), auto-refresh
   every 2s: live signal + countdown, real results, win rate/expectancy, all 28
   per-pair algorithms, adaptive weight updates, best/worst times with proof,
   infrastructure/quota status.

## Run nonstop (crash-proof)
```powershell
cd "D:\my coding project\quotex bot"
python tools/run_live.py
```
Or double-click `start.bat`. The supervisor automatically restarts the feed,
scheduler or dashboard if anything fails, logs crashes to `logs/crash.log`,
detects stalled feeds, compacts old candle CSVs to gzip, and keeps bounded RAM.

One-time / manual commands:
```powershell
python tools/test_core.py                 # 11/11 self-tests
python tools/import_history.py            # re-import max history + re-optimize all 28 pairs
python tools/dashboard.py                 # view dashboard without restarting bot
```

## Free & quota-safe architecture
- **Heavy work stays local + free GitHub Actions** (`.github/workflows/auto-train.yml`
  re-runs tests, history import and strategy search on free public runner minutes).
- **Supabase does the absolute minimum**: optional `config/supabase.local.json`
  enables ONE tiny status row per 4 minutes (~0.1 MB/month of the 500 MB free DB).
  No auth, no file storage, no bulk writes from the bot.
- **Cloudflare free tier** can host the read-only dashboard without touching Supabase limits.

## Honest notes
- Signals are 30s-early predictions of the next 1m candle direction. Historical
  walk-forward win rates are estimates, not guarantees; OTC data is noisy.
- `xcharts.live/chart/` is an independent third-party chart platform carrying
  Quotex OTC; this core reads charts and emits signals only — no order placement.
- More days/months of archived candles continuously improve time-slot memory;
  with ~33h of initial history, weekday/month slots fill in as the bot runs.
