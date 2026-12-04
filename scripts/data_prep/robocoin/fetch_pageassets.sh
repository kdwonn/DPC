#!/usr/bin/env bash
# The RoboCOIN website's index files (Hugging Face dataset RoboCOIN/pageAssets, folder info/): instruction text,
# exclude list, robot aliases and the Hugging Face names of every repo. convert_robocoin.py reads them (--pageassets).
#
#   HF_TOKEN=<token> bash scripts/data_prep/robocoin/fetch_pageassets.sh <out dir>
set -euo pipefail
OUT=${1:?usage: fetch_pageassets.sh <out dir>}
mkdir -p "$OUT"
AUTH=()
if [ -n "${HF_TOKEN:-}" ]; then AUTH=(-H "Authorization: Bearer $HF_TOKEN"); fi
for f in consolidated_datasets.json hub_dataset_names.json robot_aliases.json exclude.json; do
  curl -fsSL -m 300 "${AUTH[@]}" -o "$OUT/$f" "https://huggingface.co/datasets/RoboCOIN/pageAssets/resolve/main/info/$f"
done
ls -la "$OUT"
