#!/bin/bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

set -e

# Configure paths for your environment
model_path="outputs/forward/Mf_N"
data_filepath="outputs/predict/Ru_I.jsonl"
output_filepath="outputs/predict/filter_loss.jsonl"
dump_filepath="data/filter_loss_all.jsonl"

python -m src.core.entropy_filter \
    --model_path ${model_path} \
    --data_filepath1 ${data_filepath} \
    --output_filepath ${output_filepath} \
    --dump_filepath ${dump_filepath}

python merge.py \
    --file1 data/seed/seed.jsonl \
    --file2 ${output_filepath} \
    --output outputs/seed_filter_loss.jsonl
