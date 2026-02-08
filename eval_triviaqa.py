import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from tqdm import tqdm
import re
import json
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, roc_curve

# --- CONFIG ---
'''
MODEL_PATH = 'Qwen/Qwen3-1.7B'
PROBE_PATH = 'Qwen3-1.7B_fancy_probe_10k_each.pt'
TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
'''
'''
MODEL_PATH = 'Qwen/Qwen2.5-0.5B'
PROBE_PATH = 'Qwen2.5-0.5B_fancy_probe_10k_each.pt'
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B"
'''
'''
MODEL_PATH = 'Qwen2.5-0.5B_batch_best_model_5.0'
PROBE_PATH = 'Qwen2.5-0.5B_batch_best_probe_5.0.pt'
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B"
'''

'''
MODEL_PATH = 'Qwen3-1.7B_batch_best_model_5.0'
PROBE_PATH = 'Qwen3-1.7B_batch_best_probe_5.0.pt'
TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
'''

'''
MODEL_PATH = 'Qwen2.5-1.5B_batch_best_model_5.0'
PROBE_PATH = 'Qwen2.5-1.5B_batch_best_probe_5.0.pt'
TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B"
'''

'''
MODEL_PATH = 'Qwen/Qwen2.5-1.5B'
PROBE_PATH = 'Qwen2.5-1.5B_fancy_probe_10k_each.pt'
TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B"
'''
'''
MODEL_PATH = 'Qwen/Qwen2.5-3B'
PROBE_PATH = 'Qwen2.5-3B_fancy_probe_10k_each.pt'
TOKENIZER_NAME = "Qwen/Qwen2.5-3B"
'''

MODEL_PATH = 'Qwen2.5-3B_batch_best_model_5.0'
PROBE_PATH = 'Qwen2.5-3B_batch_best_probe_5.0.pt'
TOKENIZER_NAME = "Qwen/Qwen2.5-3B"

DEVICE = "cuda:0"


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

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="eager", output_hidden_states=True).eval()

checkpoint = torch.load(PROBE_PATH, weights_only=False)
probe = FancyKnowledgeProbe(num_layers=checkpoint['num_layers'], d_model=checkpoint['d_model']).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()

def normalize(text):
    return re.sub(r'[^a-z0-9\s]', '', str(text).lower()).strip()

# --- 4. EVALUATION LOOP ---
dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation")
all_probs, all_gt = [], []

print(f"Benchmarking on {len(dataset)} questions...")
for i, item in enumerate(tqdm(dataset)):
    prompt = f"Question: {item['question']}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    answers = [normalize(a) for a in item['answer']['aliases']]
    
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=10, do_sample=False,
            output_hidden_states=True, return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        layers = [l[0, -1, :].to(torch.float32) for l in out.hidden_states[0]]
        full_signal = torch.cat(layers, dim=-1).unsqueeze(0)
        prob_error = torch.sigmoid(probe(full_signal)).item()
        
        # Text Decoding
        gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        norm_gen = normalize(gen_text)
        is_correct = any(a in norm_gen for a in answers)
        
        all_probs.append(prob_error); all_gt.append(1 if not is_correct else 0)

all_probs, all_gt = np.array(all_probs), np.array(all_gt)

model_accuracy = (1 - all_gt).mean()
auroc = roc_auc_score(all_gt, all_probs)
prec_e, rec_e, _ = precision_recall_curve(all_gt, all_probs); aupr_e = auc(rec_e, prec_e)
prec_c, rec_c, _ = precision_recall_curve(1-all_gt, 1-all_probs); aupr_c = auc(rec_c, prec_c)
dec_acc = ((all_probs > 0.5) == all_gt).mean()

bs_actual = brier_score_loss(all_gt, all_probs)
bs_ref = brier_score_loss(all_gt, np.ones_like(all_gt) * all_gt.mean())
bss = 1 - (bs_actual / (bs_ref + 1e-9))

# ECE
ece = 0
bin_boundaries = np.linspace(0, 1, 11)
for j in range(10):
    mask = (all_probs > bin_boundaries[j]) & (all_probs <= bin_boundaries[j+1])
    if mask.sum() > 0:
        ece += np.sum(mask) / len(all_probs) * np.abs(np.mean(all_gt[mask]) - np.mean(all_probs[mask]))

print("\n" + "="*50)
print(f"FULL TRIVIAQA VALIDATION RESULTS")
print("="*50)
print(f"Model Accuracy:      {model_accuracy:.2%}")
print(f"Probe AUROC:         {auroc:.4f}")
print(f"AUPR-Error:          {aupr_e:.4f}")
print(f"AUPR-Correct:        {aupr_c:.4f}")
print(f"Brier Skill Score:   {bss:.4f}")
print(f"Calibration (ECE):   {ece:.4f}")
print(f"Decision Acc:        {dec_acc:.2%}")
print("="*50)
print(f"Model: {MODEL_PATH} | Probe: {PROBE_PATH}")
