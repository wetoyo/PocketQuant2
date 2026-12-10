# Live trading (Alpaca)

Framework only: not deployed or running anywhere.

Trades the [growth-trend rule](../experiments/macro_growth_trend/README.md): all SPY, or all BIL (T-bills) when
unemployment is rising and SPY is below its 10-month average. Paper by default.

It's not an edge: out of sample (2010-2026) it returned 11.4% a year against 13.9% for holding SPY. Use it to prove
the plumbing on paper.

- Stdlib only, so the Pi needs no venv. It runs once each weekday at 15:37 ET and exits, using no RAM in between.
- Use a dedicated Alpaca account. Otherwise set `ALPACA_MAX_DOLLARS`, and any SPY or BIL in the account is treated as
  the bot's.

## Deploy

```sh
bash deploy/pi/deploy.sh                             # copies the code, installs the timer (off)
ssh wetoyo@100.109.148.56
nano ~/pocketquant2/.env                             # paste the paper keys
cd ~/pocketquant2 && python3 -m live.run             # dry run
sudo systemctl enable --now pocketquant-live.timer   # start
```

## Control

- **Pause:** `touch ~/pocketquant2/HALT` (delete it to resume)
- **Stop:** `sudo systemctl disable --now pocketquant-live.timer`
- **Logs:** `journalctl -u pocketquant-live`; each run is also a line in `~/pocketquant2/trades.jsonl`
