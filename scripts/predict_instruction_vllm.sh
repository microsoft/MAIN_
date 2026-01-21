#!/bin/bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

# Configure paths for your environment
model_path="outputs/backward/Mr0"
data_filepath="data/alpaca_eval/alpaca_eval.jsonl"
save_filepath="outputs/alpaca_eval_pred.jsonl"
prompt_column_name="instruction"

python -m src.core.predict_vllm \
    --reverse \
    --model_path=${model_path} \
    --data_filepath=${data_filepath} \
    --save_filepath=${save_filepath} \
    --prompt_column_name=${prompt_column_name} \
    --tensor_parallel_size=8
