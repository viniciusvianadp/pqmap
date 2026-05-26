import json
import tree_sitter
import tree_sitter_cpp
from tqdm import tqdm
import os
import argparse
from transformers import AutoTokenizer, AutoModel, AutoConfig
import torch
import numpy as np
from tqdm import tqdm
import pickle
import json
import torch.nn.functional as F
from torch.amp import autocast

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def is_variable_declaration(node):
    has_parameters = any(child.type == "parameter_list" for child in node.children)
    is_function_declarator = any(child.type == "function_declarator" for child in node.children)
    return not (has_parameters or is_function_declarator)

def remove_pseudo_declaration(pseudo_code):
    try:
        parser = tree_sitter.Parser()
        parser.set_language(tree_sitter_cpp.language())
    except Exception:
        return pseudo_code

    def traverse_tree(node, to_remove, depth=0):
        if depth > 10:
            return
        if node.type == 'declaration' and is_variable_declaration(node):
            to_remove.append([node.start_byte, node.end_byte])
            return
        if node.type == 'comment':
            to_remove.append([node.start_byte, node.end_byte])
            return
        for child in node.children:
            traverse_tree(child, to_remove, depth + 1)

    try:
        tree = parser.parse(bytes(pseudo_code, "utf-8"))
    except Exception:
        return pseudo_code
    to_remove = []
    traverse_tree(tree.root_node, to_remove)
    to_remove = sorted(to_remove, key=lambda x: x[0], reverse=True)
    code = pseudo_code
    for start_byte, end_byte in to_remove:
        if start_byte == 0:
            continue
        code = code[:start_byte] + code[end_byte:]
    curr_code = ''
    for line in code.split('\n'):
        if len(line.strip()) == 0:
            continue
        curr_code += line + '\n'
    return curr_code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Embed pseudo code')
    parser.add_argument('-m', '--model_path', action="store",
                        required=True)
    parser.add_argument('-i', '--input', action="store",
                        required=True, help="Path to directory containing pseudo json files")
    parser.add_argument('-t', '--tokenizer_path', action="store",
                        required=False, default=None,
                        help="Optional tokenizer path; if omitted, tries model_path then ./checkpoints/full_1e")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=1024, help="Tokenizer max length")

    args = parser.parse_args()
    model_path = args.model_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer_path = args.tokenizer_path or model_path
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("./checkpoints/full_1e", trust_remote_code=True)

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config._name_or_path = tokenizer_path
    model = AutoModel.from_pretrained(model_path, config=config, trust_remote_code=True).to(device)
    model.max_seq_length = args.max_length
    model.eval()

    infer_batch_size = args.batch_size

    to_infer = []
    for root, dirs, files in os.walk(args.input):
        for file in files:
            if not file.endswith('_pseudo.json'):
                continue
            if file.replace('_pseudo.json', '_jina_embedding.pkl') in files:
                continue
            to_infer.append(os.path.join(root, file))

    last_dir = None
    for file in tqdm(to_infer, total=len(to_infer)):
        dir = os.path.dirname(file)
        if dir != last_dir:
            print(f'Embedding Inference: Handling {dir}...')
            last_dir = dir
        with open(file, 'r') as f:
            data = json.load(f)
        
        func_addrs = list(data.keys())
        
        names = []
        pseudo_codes = []
        for func_addr in func_addrs:
            code = remove_pseudo_declaration(data[func_addr]['decompiled_code'])
            pseudo_codes.append(code)
            names.append(data[func_addr]['name'])

        input_ids = []
        attention_mask = []
        embeddings = []
        for i in range(0, len(pseudo_codes), infer_batch_size):
            res = tokenizer(
                pseudo_codes[i:i+infer_batch_size], 
                padding='max_length', 
                truncation=True, 
                max_length=args.max_length, 
                return_tensors='pt')
            
            input_ids = res['input_ids'].to(device)
            attention_mask = res['attention_mask'].to(device)
            with torch.no_grad():
                with autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    output = model(input_ids, attention_mask=attention_mask)
                    batch_embeddings = mean_pooling(output, attention_mask)
                    batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)
                embeddings.extend(batch_embeddings.detach().cpu().numpy().tolist())

            if device.type == "cuda":
                torch.cuda.empty_cache()

        records = {
            func_addr: {"name": name, "embedding": emb}
            for func_addr, name, emb in zip(func_addrs, names, embeddings)
        }

        with open(file.replace('_pseudo.json', '_jina_embedding.pkl'), 'wb') as f:
            pickle.dump(records, f)