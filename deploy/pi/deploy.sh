#!/usr/bin/env bash
# Copy only the live trader to the Pi: no git clone, no venv, no packages.
# Keeps the Pi's .env, HALT and trades.jsonl, and doesn't start the timer.
set -euo pipefail
PI=${PI:-wetoyo@100.109.148.56}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

tar cz live/{__init__,alpaca,growth_trend,run}.py -C deploy/pi env.example pocketquant-live.{service,timer} |
ssh "$PI" 'set -e
  mkdir -p ~/pocketquant2
  cd ~/pocketquant2
  tar xz
  [ -e .env ] || install -m 600 env.example .env
  python3 -m py_compile live/*.py
  sudo install -m 644 pocketquant-live.service pocketquant-live.timer /etc/systemd/system/
  rm env.example pocketquant-live.service pocketquant-live.timer
  sudo systemctl daemon-reload
  du -sh .'
