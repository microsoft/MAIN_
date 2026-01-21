#!/bin/bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

wget -P data/seed https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz
gzip -d data/seed/2023-04-12_oasst_ready.trees.jsonl.gz
