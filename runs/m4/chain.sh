#!/usr/bin/env bash
cd /workspace/cuas-sim
while pgrep -f "m4_train_ppo.py" >/dev/null; do sleep 5; done
echo "ppo done $(date -Is)" >> runs/m4/chain.status
[ -f runs/m4/ppo/eval_heldout.json ] || .venv/bin/python scripts/m4_eval_evasion.py --model runs/m4/ppo/ppo_evasion.zip --seeds 20 --kind heldout --out runs/m4/ppo > runs/m4/eval_heldout.log 2>&1
echo "eval heldout rc=$? $(date -Is)" >> runs/m4/chain.status
[ -f runs/m4/ppo/eval_dev.json ] || .venv/bin/python scripts/m4_eval_evasion.py --model runs/m4/ppo/ppo_evasion.zip --seeds 10 --kind dev --out runs/m4/ppo > runs/m4/eval_dev.log 2>&1
echo "eval dev rc=$? $(date -Is)" >> runs/m4/chain.status
[ -f runs/m4/adaptive_blue/result.json ] || timeout 1500 .venv/bin/python scripts/m4_adaptive_blue.py --trials 60 --search-seeds 3 --eval-seeds 20 --out runs/m4/adaptive_blue > runs/m4/adaptive_blue.log 2>&1
echo "blue rc=$? $(date -Is)" >> runs/m4/chain.status
