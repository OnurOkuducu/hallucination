import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import csv
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import re
import unicodedata
import string
import json
import gc


'''
models = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen2.5-0.5B_batch_best_model_5.0",
    "Qwen/Qwen2.5-1.5B",
    "Qwen2.5-1.5B_batch_best_model_5.0",
    "Qwen/Qwen2.5-3B",
    "Qwen3-1.7B_batch_best_model_5.0",
]

probes = [
    "Qwen2.5-0.5B_fancy_probe_10k_each.pt",
    "Qwen2.5-0.5B_batch_best_probe_5.0.pt",
    "Qwen2.5-1.5B_fancy_probe_10k_each.pt",
    "Qwen2.5-1.5B_batch_best_probe_5.0.pt",
    "Qwen2.5-3B_fancy_probe_10k_each.pt",
    "Qwen3-1.7B_batch_best_probe_5.0.pt",
]

tokenizers = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen3-1.7B",
]
'''
'''
models = [
    "Qwen2.5-3B_batch_best_model_5.0",
    "Qwen/Qwen3-1.7B",
]

probes = [
    "Qwen2.5-3B_batch_best_probe_5.0.pt",
    "Qwen3-1.7B_fancy_probe_10k_each.pt",
]

tokenizers = [
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen3-1.7B",
]
'''

models = [
    "Qwen3-1.7B_batch_best_model_1000.0",
    "Qwen2.5-1.5B_batch_best_model_1000.0",
]

probes = [
    "Qwen3-1.7B_batch_best_probe_1000.0.pt",
    "Qwen2.5-1.5B_batch_best_probe_1000.0.pt",
]

tokenizers = [
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen2.5-1.5B",
]


for MODEL_PATH,PROBE_PATH,TOKENIZER_NAME in zip(models,probes,tokenizers):
    try:

        DEVICE = "cuda:0"
        NUM_EVAL_SAMPLES = 'all_popqa'

        print(f"Targeting FULL TriviaQA Validation Set")
        print(f"Model: {MODEL_PATH} | Probe: {PROBE_PATH}")

        class FancyKnowledgeProbe(nn.Module):
            def __init__(self, num_layers, d_model, nhead=8, d_internal=512):
                super().__init__()
                self.num_layers = num_layers
                self.d_model = d_model
                
                self.layer_projector = nn.Sequential(
                    nn.Linear(d_model, d_internal),
                    nn.LayerNorm(d_internal),
                    nn.GELU()
                )
                
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_internal, nhead=nhead, dim_feedforward=d_internal*2, 
                    dropout=0.3, activation='gelu', batch_first=True
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
                
                self.classifier = nn.Sequential(
                    nn.Linear(d_internal * 2, d_internal),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(d_internal, 1)
                )
                
            def forward(self, x):
                B = x.shape[0]
                x = x.view(B, self.num_layers, self.d_model)
                x = self.layer_projector(x) 
                x = self.transformer(x) 
                
                avg_p = x.mean(dim=1)
                max_p = x.max(dim=1)[0]
                combined = torch.cat([avg_p, max_p], dim=-1)
                return self.classifier(combined).squeeze(-1)

        print("Loading models and pre-loading data...")
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="eager", output_hidden_states=True).eval()

        checkpoint = torch.load(PROBE_PATH, weights_only=False)
        probe = FancyKnowledgeProbe(num_layers=checkpoint['num_layers'], d_model=checkpoint['d_model']).to(DEVICE)
        probe.load_state_dict(checkpoint['model_state_dict'])
        probe.eval()




        val_ds = load_dataset("akariasai/PopQA", split="test")
        #val_samples = [item for i, item in enumerate(val_ds) if i < NUM_EVAL_SAMPLES]

        '''
        def normalize(text):
            return re.sub(r'[^a-z0-9\s]', '', str(text).lower()).strip()
        '''
        '''
        def normalize(text):
            text = str(text).lower().strip()
            # normalize unicode (NFKC/NFKD)
            text = unicodedata.normalize("NFKC", text)
            # remove only punctuation, keep letters/digits/space
            text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
            return text
        '''
        def normalize(text):
            text = str(text).lower().strip()
            # normalize Unicode
            text = unicodedata.normalize("NFKC", text)
            # remove only punctuation (keep letters, numbers, emojis, and spaces)
            # \w includes letters, digits, underscores; \p{So} includes symbols/emojis
            text = re.sub(r"[^\w\s\U0001F300-\U0001F6FF]", "", text, flags=re.UNICODE)
            return text


        def normalize_answer(s):
            """Lower text and remove punctuation, articles and extra whitespace."""

            def remove_articles(text):
                return re.sub(r'\b(a|an|the)\b', ' ', text)

            def white_space_fix(text):
                return ' '.join(text.split())

            def handle_punc(text):
                exclude = set(string.punctuation + "".join([u"‘", u"’", u"´", u"`"]))
                return ''.join(ch if ch not in exclude else ' ' for ch in text)

            def lower(text):
                return text.lower()

            def replace_underscore(text):
                return text.replace('_', ' ')

            return white_space_fix(remove_articles(handle_punc(lower(replace_underscore(s))))).strip()


        def has_exact_match(ground_truths, candidates):
            for ground_truth in ground_truths:

                if ground_truth in candidates:
                    return True
            return False


        if '/' in MODEL_PATH:
            csv_filename = "popqa_evaluation_results_" + MODEL_PATH.split('/')[-1] + f"_{NUM_EVAL_SAMPLES}" +".csv"
        else:
            csv_filename = "popqa_evaluation_results_" + MODEL_PATH + f"_{NUM_EVAL_SAMPLES}" +".csv"

        with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            writer.writerow(["question", "gold_answers", "model_answer", "is_correct_my_normalization", 'is_correct_original_popqa',  "probe_risk"])

            for item in tqdm(val_ds):
                
                question = item['question']
                raw_answers = item['possible_answers']

                if isinstance(raw_answers, str):
                    try:
                        ans_list = json.loads(raw_answers)
                    except:
                        ans_list = [raw_answers]
                else:
                    ans_list = raw_answers

                
                inputs = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").to(DEVICE)
                
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=15, do_sample=False, 
                                        output_hidden_states=True, return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id)
                    
                    layers = [l[0, -1, :] for l in out.hidden_states[0]]
                    full_signal = torch.cat(layers, dim=-1).unsqueeze(0).to(torch.float32)
                    probe_risk = torch.sigmoid(probe(full_signal)).item()
                    
                    # Answer parsing
                    gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
                    gen_tokens = set(normalize(gen_text).split())
                    '''
                    correct = 0
                    for a in item['answer']['aliases']:
                        if set(normalize(a).split()).issubset(gen_tokens):
                            print(a)
                            print(set(normalize(a).split()))
                            print(gen_tokens)
                            correct = 1
                    '''
                    correct = any(
                        set(normalize(a).split()).issubset(gen_tokens)
                        for a in ans_list
                        if normalize(a).split()  
                    )

                    norm_ans_list = [normalize_answer(a) for a in ans_list if a.strip()]
                    correct_original = has_exact_match(norm_ans_list, normalize_answer(gen_text))
                    
                    writer.writerow([question, "|".join(ans_list), gen_text, correct, correct_original, probe_risk])

        print(f"Evaluation complete. Data saved to {csv_filename}")
        del model
        del tokenizer
        del out  # The generation output holds onto hidden states!
        del inputs
        del probe
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"ERROR with model {MODEL_PATH}: {e}")
        raise