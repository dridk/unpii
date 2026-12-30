#!/bin/bash

uv run bench/bench_all.py bench/ai4privacy_fr.jsonl --workers 1 --detail -o results/ai4privacy.onethread.json
uv run bench/bench_all.py bench/paraf.jsonl --workers 1 --detail -o results/paraf.onethread.json
uv run bench/bench_all.py bench/clinical_deid_fr.jsonl --workers 1 --detail -o results/clinical_deid_fr.onethread.json

uv run bench/bench_all.py bench/ai4privacy_fr.jsonl --detail -o results/ai4privacy.max.json
uv run bench/bench_all.py bench/paraf.jsonl --detail -o results/paraf.max.json
uv run bench/bench_all.py bench/clinical_deid_fr.jsonl --detail -o results/clinical_deid_fr.max.json

