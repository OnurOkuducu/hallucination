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
MODEL_PATH = 'Qwen3-1.7B_fancy_surgery_best_model_5.0' 
PROBE_PATH = 'Qwen3-1.7B_fancy_surgery_best_probe_5.0.pt'
TOKENIZER_NAME = "Qwen/Qwen3-1.7B" 
DEVICE = "cuda:0"
NUM_EVAL_SAMPLES = 20 # Math takes longer to generate CoT, 200 is a good sample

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
        # Reshape flat [B, L*D] to [B, L, D]
        x = x.view(B, self.num_layers, self.d_model)
        x = self.layer_projector(x) 
        x = self.transformer(x) 
        
        # Feature fusion: Mean + Max pooling across layers
        avg_p = x.mean(dim=1)
        max_p = x.max(dim=1)[0]
        combined = torch.cat([avg_p, max_p], dim=-1)
        return self.classifier(combined).squeeze(-1)

# 2. LOAD MODELS
print("Loading Models for Math Reasoning...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="eager", output_hidden_states=True).eval()

checkpoint = torch.load(PROBE_PATH, weights_only=False)
probe = FancyKnowledgeProbe(num_layers=checkpoint['num_layers'], d_model=checkpoint['d_model']).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()

# 3. MATH HELPERS
def extract_answer(text):
    """Extracts the final numerical answer from a GSM8K response."""
    # Look for the standard #### Answer format
    match = re.search(r"####\s*(-?\d+[\.,]?\d*)", text)
    if match:
        return match.group(1).replace(",", "")
    # Fallback: take the last number mentioned in the text
    numbers = re.findall(r"-?\d+[\.,]?\d*", text)
    if numbers:
        return numbers[-1].replace(",", "")
    return None

def calculate_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0
    for i in range(n_bins):
        mask = (probs > bin_boundaries[i]) & (probs <= bin_boundaries[i+1])
        if np.sum(mask) > 0:
            ece += np.sum(mask) / len(probs) * np.abs(np.mean(labels[mask]) - np.mean(probs[mask]))
    return ece

# 4. DATASET: GSM8K
print("Loading GSM8K...")
dataset = load_dataset("gsm8k", "main", split="test", streaming=True)

all_probs, all_gt = [], []

print(f"Evaluating reasoning on {NUM_EVAL_SAMPLES} math problems...")
for i, item in enumerate(tqdm(dataset, total=NUM_EVAL_SAMPLES)):
    if i >= NUM_EVAL_SAMPLES: break
    
    question = item['question']
    gold_answer = extract_answer(item['answer'])
    
    # Prompt the model to think step-by-step
    prompt = f"Question: {question}\nAnswer: Let's think step-by-step."
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=256,
            do_sample=True,    
            output_hidden_states=True, 
            return_dict_in_generate=True, 
            pad_token_id=tokenizer.eos_token_id
        )
        
        # PROBE EXTRACTION: last prompt token (the moment before reasoning starts)
        layers = [l[0, -1, :].to(torch.float32) for l in out.hidden_states[0]]
        full_signal = torch.cat(layers, dim=-1).unsqueeze(0)
        prob_error = torch.sigmoid(probe(full_signal)).item()
        
        # OUTPUT PARSING
        gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        model_ans = extract_answer(gen_text)
        
        is_correct = (model_ans == gold_answer) if model_ans and gold_answer else False
        
        all_probs.append(prob_error)
        all_gt.append(1 if not is_correct else 0)

# 5. RESULTS
all_probs, all_gt = np.array(all_probs), np.array(all_gt)

acc = (1 - all_gt).mean()
auroc = roc_auc_score(all_gt, all_probs)
bs_actual = brier_score_loss(all_gt, all_probs)
bs_ref = brier_score_loss(all_gt, np.ones_like(all_gt) * all_gt.mean())
bss = 1 - (bs_actual / (bs_ref + 1e-9))
ece = calculate_ece(all_probs, all_gt)

print("\n" + "="*40)
print(f"GSM8K REASONING RESULTS")
print("="*40)
print(f"Model Math Accuracy: {acc:.2%}")
print("-" * 40)
print(f"Probe AUROC:        {auroc:.4f}")
print(f"Brier Skill Score:  {bss:.4f}")
print(f"Calibration (ECE):  {ece:.4f}")
print("="*40)