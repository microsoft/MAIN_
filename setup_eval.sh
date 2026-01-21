#!/bin/bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

pip install -e .
pip install protobuf
pip install sentencepiece
pip install langdetect
pip install immutabledict
pip install lm_eval[vllm]
conda install -c conda-forge vim
