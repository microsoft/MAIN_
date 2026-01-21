#!/bin/bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
data_filepath="data/unlabelled/falcon-refinedweb-sampled.jsonl"

# generate predicted instruction from unlabelled data
python -m src.core.predict_vllm_copy \
        --model_path=Mr_N \
        --data_filepath=${data_filepath} \
        --save_filepath=Ru_I.jsonl \
        --prompt_column_name='content' \
        --dtype float16 \
        --temperature 0.7 \
        --top_p 0.9 \
        --tensor_parallel_size=8 \
        --reverse
# calculate entropy and get the final dataset
python  -m src.core.entropy_filter \
    --model_path Mf_N \
    --data_filepath1 Ru_I.jsonl \
    --output_filepath filter_loss.jsonl \
    --dump_filepath data/filter_loss_all.jsonl \
    --filter 

# merge unlabelled data and seed data
python merge.py --file1 data/seed/seed.jsonl --file2 filter_loss.jsonl --output seed_data_filter_loss.jsonl



