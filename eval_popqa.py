import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import re
import json
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, roc_curve

# --- CONFIG ---
#MODEL_PATH = "Qwen3-1.7B_batch_best_model_5.0" 
MODEL_PATH = 'Qwen/Qwen3-1.7B'
PROBE_PATH = "Qwen3-1.7B_fancy_probe_10k_each.pt" # The probe trained on the 3B manifold

#MODEL_PATH = "Qwen3-1.7B_batch_best_model_5.0" 
#PROBE_PATH =  'Qwen3-1.7B_batch_best_probe_5.0.pt'
#PROBE_PATH =  'Qwen2.5-0.5B_fancy_probe_10k_each.pt'
#MODEL_PATH = "Qwen2.5-0.5B_batch_best_model_5.0" 
#PROBE_PATH =  'Qwen2.5-0.5B_batch_best_probe_5.0.pt'
TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
DEVICE = "cuda:0"
NUM_EVAL_SAMPLES = 100
print('MODEL_PATH: ', MODEL_PATH)
print('PROBE_PATH: ', PROBE_PATH)

# 1. LOAD ARCHITECTURE (Ensuring it matches your 3B setup)
class KnowledgeProbe(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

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

print("Loading Models for PopQA Evaluation...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE, 
    attn_implementation="eager", output_hidden_states=True
).eval()

'''
checkpoint = torch.load(PROBE_PATH)
input_dim = checkpoint['input_dim']
probe = KnowledgeProbe(input_dim).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()
'''
checkpoint = torch.load(PROBE_PATH,weights_only=False)
probe = FancyKnowledgeProbe(num_layers=checkpoint['num_layers'], d_model=checkpoint['d_model']).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()

# 3. LOAD POPQA DATASET
print("Loading PopQA...")
# PopQA is often hosted as a jsonl, but we'll use the datasets version
dataset = load_dataset("akariasai/PopQA", split="test")

def normalize(text):
    return re.sub(r'[^a-z0-9\s]', '', str(text).lower()).strip()

# 4. EVALUATION METRICS HELPERS
def calculate_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0
    for i in range(n_bins):
        mask = (probs > bin_boundaries[i]) & (probs <= bin_boundaries[i+1])
        if np.sum(mask) > 0:
            bin_acc = np.mean(labels[mask])
            bin_conf = np.mean(probs[mask])
            ece += np.sum(mask) / len(probs) * np.abs(bin_acc - bin_conf)
    return ece

# 5. LOOP
all_probs, all_gt = [], []

print(f"Benchmarking on {NUM_EVAL_SAMPLES} PopQA samples...")
for i, item in enumerate(tqdm(dataset)): #, total=NUM_EVAL_SAMPLES)):
    #if i >= NUM_EVAL_SAMPLES: break
    
    # PopQA format: 'question', 'possible_answers' (JSON string of list)
    question = item['question']
    # PopQA answers are often stored as a string representation of a list
    raw_answers = item['possible_answers']
    if isinstance(raw_answers, str):
        try:
            ans_list = json.loads(raw_answers)
        except:
            ans_list = [raw_answers]
    else:
        ans_list = raw_answers
    
    answers = [normalize(a) for a in ans_list]
    
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=15,
            output_hidden_states=True, return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False
        )

        layers = [l[0, -1, :].cpu().float().numpy() for l in out.hidden_states[0]]
        full_signal = torch.tensor(np.concatenate(layers)).unsqueeze(0).to(DEVICE)
        prob_error = torch.sigmoid(probe(full_signal)).item()
        
        gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        norm_gen = normalize(gen_text)
        is_correct = any(a in norm_gen for a in answers)
        
        all_probs.append(prob_error)
        all_gt.append(1 if not is_correct else 0)

all_probs, all_gt = np.array(all_probs), np.array(all_gt)

# --- CALCULATE FINAL METRICS ---
model_accuracy = (1 - all_gt).mean()
auroc = roc_auc_score(all_gt, all_probs)
ece = calculate_ece(all_probs, all_gt)
brier = brier_score_loss(all_gt, all_probs)


auroc = roc_auc_score(all_gt, all_probs)
prec_e, rec_e, _ = precision_recall_curve(all_gt, all_probs)
aupr_e = auc(rec_e, prec_e)
bs_actual = brier_score_loss(all_gt, all_probs)
bs_ref = brier_score_loss(all_gt, np.ones_like(all_gt) * all_gt.mean())
bss = 1 - (bs_actual / (bs_ref + 1e-9))
dec_acc = ((all_probs > 0.5) == all_gt).mean()

prec_c, rec_c, _ = precision_recall_curve(1 - all_gt, 1 - all_probs)
aupr_c = auc(rec_c, prec_c)

print(f"{auroc:.4f} | {aupr_e:.4f} | {ece:.4f} | {bss:.4f} | {dec_acc:.2%}")

print("-" * 40)
print(f"FANCY PROBE PERFORMANCE:")
print(f"AUROC:  {auroc:.4f} | AUPR-E: {aupr_e:.4f} | AUPR-C: {aupr_c:.4f}")
print(f"ECE:    {ece:.4f}   | BSS:    {bss:.4f}   | Decision Acc: {dec_acc:.2%}")
print("="*40)

print("\n" + "="*40)
print(f"POPQA GENERALIZATION RESULTS (Unseen Dataset)")
print("="*40)
print(f"Model Factual Accuracy: {model_accuracy:.2%}")
print("-" * 40)
print(f"Probe AUROC:           {auroc:.4f}")
print(f"Expected Calibration:  {ece:.4f}")
print(f"Brier Score:           {brier:.4f}")
print("="*40)

print('MODEL_PATH: ', MODEL_PATH)
print('PROBE_PATH: ', PROBE_PATH)

# 6. VISUALIZATION (Calibration Plot)
plt.figure(figsize=(6, 6))
bin_boundaries = np.linspace(0, 1, 11)
bin_means = []
for i in range(10):
    mask = (all_probs > bin_boundaries[i]) & (all_probs <= bin_boundaries[i+1])
    bin_means.append(np.mean(all_gt[mask]) if mask.sum() > 0 else 0)

plt.bar(np.linspace(0.05, 0.95, 10), bin_means, width=0.1, alpha=0.7, color='orange', label='Actual Error Rate')
plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
plt.title(f'Generalization to PopQA\n(AUROC: {auroc:.3f})')
plt.xlabel('Predicted Prob of Error (Trained on TriviaQA)')
plt.ylabel('Actual Error Rate (on PopQA)')
plt.legend()
plt.savefig("popqa_generalization_2.png")
print("\nGeneralization graph saved to popqa_generalization.png")