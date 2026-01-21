# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
import argparse
from src.utils.io import dump_jsonlines, load_jsonlines
from src.data import InferenceDataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import Counter
import torch
import string
import re
import zlib

def is_valid_length(text, min_len=5, max_len=800):
    return min_len <= len(text) <= max_len

def special_char_ratio(text, allow_ratio=0.3):
    valid_chars = string.ascii_letters + string.digits + string.punctuation + " \t\n\r"  
    total_len = len(text)
    if total_len == 0:
        return 1.0  

    abnormal_count = sum(ch not in valid_chars for ch in text)
    return abnormal_count / total_len

def compress_ratio(text):
    if not text:
        return 1.0 
    
    original_size = len(text.encode('utf-8'))
    compressed_data = zlib.compress(text.encode('utf-8'))
    compressed_size = len(compressed_data)
    return compressed_size / original_size

def filter_entry(entry, 
                 instr_min_len=10, 
                 instr_max_len=800,):
    instr = entry.get('instruction', '')
    resp = entry.get('response', '')

    if not is_valid_length(instr, instr_min_len, instr_max_len):
        return False
    return True

def main_filter(dump_jsonl):
    filtered_data = []
    
    for entry in dump_jsonl:
        if filter_entry(entry):
            filtered_data.append(entry)
    return filtered_data

def process(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype='float16').to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    raw_data1 = load_jsonlines(args.data_filepath1)

    data = InferenceDataset(
        raw_data1,
        content_name='instruction',
        reverse=False,
    )

    prompts = data.get_all()  


    if not args.filter:
        print('[INFO] loading dump_jsonl')
        dump_jsonl = load_jsonlines(args.dump_filepath)
    else:
        print('[INFO] filtering')
        dump_jsonl = []
        for prompt, raw in tqdm(zip(prompts, raw_data1), desc="processing pairs", total=len(prompts)):
            combined_text = prompt + raw['response']
            combined_ids = tokenizer.encode(combined_text, return_tensors="pt")
            prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))    
            labels = combined_ids.clone()
            labels[:, :prompt_len] = -100 
            with torch.no_grad():
                outputs = model(input_ids=combined_ids.to(device), labels=labels.to(device))
                loss = outputs.loss
        
            dump_jsonl.append(
                    {
                    "instruction": raw['instruction'],
                    "response": raw['response'],
                    "loss": loss.item() 
                    }
                )
        dump_jsonlines(dump_jsonl, args.dump_filepath)
    
    
    filtered_data = [entry for entry in dump_jsonl]
    print("Final number:", len(filtered_data))
    sorted_data = sorted(filtered_data, key=lambda x: x['loss'])
    top_16800_data = sorted_data[:16800]
    dump_jsonlines(top_16800_data, args.output_filepath)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="filtering")
    parser.add_argument("--data_filepath1", type=str, required=True, help="Path to the first JSONL file")
    parser.add_argument("--dump_filepath", type=str, default=None)
    parser.add_argument("--output_filepath", type=str, required=True, help="Path to save the filtered JSONL file")
    parser.add_argument("--model_path", type=str, help="Similarity threshold for filtering")
    parser.add_argument("--filter", action='store_true')
    args = parser.parse_args()

    process(args)
