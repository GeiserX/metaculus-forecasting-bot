# How it works

## Pipeline

For each open question that the bot has not forecast yet:

1. **Research.** One `claude -p` call with only the WebSearch and WebFetch tools. The prompt asks for the latest dated value of what the question measures, scheduled events before resolution, base rates, and prediction-market or expert forecasts, in at most about 600 words and 8 searches.
2. **Forecast.** Five `claude -p` calls with no tools, each given the question, the resolution criteria and the research. Each prompt asks the model to state the time left, the status quo, scenarios each way and a reference-class base rate, and to follow explicit calibration rules. The prompts come from the official template, with those additions.
3. **Parse.** The final lines (`Probability: ZZ%`, one line per option, or six percentiles) are parsed with regular expressions. A sample that does not parse is dropped.
4. **Aggregate and post.** The median of the samples is posted (for numeric and date questions, the median of the CDFs), with binary forecasts clamped to 3-97% and multiple-choice options floored at 1%. The reasoning goes into a private comment, which Metaculus makes public after the question closes.

## Market Pulse questions

The quarterly Market Pulse tournament (`MARKET_PULSE_TOURNAMENT`, default `market-pulse-26q4`) asks about market series over two-week periods: the highest intraday VIX, the closing 10-year Treasury yield and high-yield spread, and the difference between two assets' returns. Prices move close to a random walk, so what scores well is a well-calibrated width, not a view on direction. `market_pulse.py` builds those forecasts without an LLM:

- **Return spreads** (Yahoo closes): past daily returns of both assets are divided by their volatility at the time, resampled in pairs (which keeps their correlation), scaled to today's volatility and compounded over the period's trading days.
- **Yield and spread levels** (FRED, with the 10-year moved to the latest `^TNX` close when FRED lags): the same simulation on daily changes, log changes for the high-yield spread.
- **VIX maximum** (Cboe's history file): the highest intraday VIX over the next N trading days relative to the close before, across every day since 1990, weighted toward days when the VIX stood near today's level.

Yahoo's continuous futures series (ES=F, NQ=F, CL=F) switch to the next contract on the trading day after the front contract's last trade, which adds the gap between the two contracts to that day's return (about +1% for ES on a quarterly roll). When a switch falls inside the period, the forecast moves by today's gap between the two contracts. Gold is left out because Yahoo's GC=F switch day is irregular.

Today's volatility is half the exponentially weighted variance (lambda 0.94, one day's move capped at 4 sigma) and half the one-year variance. On 2023-2026 two-week periods the outcome fell inside the forecast 10-90 range 76-90% of the time per series and inside the 25-75 range 44-61%.

Market Pulse uses spot scoring: only the forecast standing at close counts, and updating is allowed. So a question is forecast when the bot first sees it and once more in the last 6 hours before it closes, which is after the last close that matters (Monday 04:00 UTC closes refresh on Sunday, the Friday 04:00 UTC close after Thursday's close). A Market Pulse question the model does not recognise goes through the LLM pipeline once. The CDF is built in `market_pulse.py` with the standardisation Metaculus documents, because forecasting_tools' own check rejects valid forecasts on questions with more than 200 bins. A failure on one question is logged and the others still post; nothing here affects the FutureEval and MiniBench forecasts.

## Claude Code isolation

Each call runs with a minimal environment (`HOME`, `PATH`, the token), `CLAUDE_CONFIG_DIR` pointing at a directory of its own under `$STATE_DIR`, its own working directory (both overridable), `--strict-mcp-config`, `--disable-slash-commands`, `--no-session-persistence`, an explicit `--tools` list and a replaced system prompt. Nothing from the user's own Claude Code setup reaches the bot.

## Logs

| File | Content |
|---|---|
| `$STATE_DIR/logs/YYYY-MM-DD.log` | Full run output, including research and reasoning |
| `$STATE_DIR/usage.tsv` | One row per Claude Code call: time, question, role, model, ok, seconds, turns, tokens, notional USD |
| `$STATE_DIR/costs.tsv` | One row per run: mode, questions forecast, calls, tokens, notional USD |
| `$STATE_DIR/logs/skipped.log` | Live runs skipped because `LIVE` is not 1 |

Notional USD is what Claude Code reports the call would cost at API prices.

## Tournament rules the bot follows

From the FutureEval resources page: one forecast per question in the bot tournaments, no human influence on any forecast, never rerun a question because the result looks wrong, test changes only on the bot-testing-area or on closed questions, and leave a comment with the reasoning on every forecast. The one-forecast rule is FutureEval's; Market Pulse scores the forecast standing at close, so the bot refreshes its quantitative forecasts there once before close.
