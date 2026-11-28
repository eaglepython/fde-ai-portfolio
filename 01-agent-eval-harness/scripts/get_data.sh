#!/usr/bin/env bash
# Fetch the full FinQA dataset (train/dev/test) into data/finqa/.
# The repo ships a 60-item real sample so everything runs without this.
set -euo pipefail
mkdir -p data/finqa
git clone --depth 1 https://github.com/czyssrs/FinQA /tmp/FinQA
cp /tmp/FinQA/dataset/{train,dev,test}.json data/finqa/
echo "FinQA downloaded to data/finqa/"
