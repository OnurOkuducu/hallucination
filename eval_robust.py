import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- CONFIGURATION ---
STUDENT_NAME = "gpt2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GNOSIS_PATH = "gnosis_robust.pt" # Points to your new checkpoint

# Representative BLiMP subsets
BLIMP_SUBSETS = [
    "anaphor_gender_agreement", "anaphor_number_agreement", 
    "determiner_noun_agreement_1", "drop_argument", 
    "irregular_past_participle_verbs", "regular_plural_subject_verb_agreement_1",
    "wh_questions_object_gap", "passive_1", "transitive"
]

# --- 1. ROBUST GNOSIS HEAD (Must match training exactly) ---
class GnosisHead(nn.Module):
    def __init__(self, model_dim=768, hidden_dim=128):
        super().__init__()
        
        # 1. Conv Layer
        self.conv = nn.Conv1d(model_dim, hidden_dim, kernel_size=5, padding=2)
        
        # 2. Stats Projection
        self.stats_proj = nn.Linear(2, hidden_dim) 
        
        # 3. Fusion
        self.net = nn.Sequential(
            nn.Linear(model_dim + hidden_dim + hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1)
        )

    def forward(self, x):
        # x: [B, T, D]
        # A. Local Dynamics
        x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
        
        # B. Stats
        x_probs = F.softmax(x, dim=-1)
        entropy = -(x_probs * torch.log(x_probs + 1e-9)).sum(dim=-1, keepdim=True)
        mag = torch.norm(x, p=2, dim=-1, keepdim=True)
        stats = self.stats_proj(torch.cat([entropy, mag], dim=-1))
        
        # C. Combine
        features = torch.cat([x, x_conv, stats], dim=-1)
        return self.net(features).squeeze(-1)

# --- 2. LOAD ---
print(f"Loading models...")
backbone = GPT2LMHeadModel.from_pretrained(STUDENT_NAME).to(DEVICE).eval()
tokenizer = GPT2Tokenizer.from_pretrained(STUDENT_NAME)

gnosis = GnosisHead().to(DEVICE)
gnosis.load_state_dict(torch.load(GNOSIS_PATH, map_location=DEVICE))
gnosis.eval()

# --- 3. SCORE FUNCTION ---
@torch.no_grad()
def score_sentence(sentence):
    inputs = tokenizer(sentence, return_tensors='pt').to(DEVICE)
    input_ids = inputs['input_ids']
    
    # Backbone
    outputs = backbone(input_ids, output_hidden_states=True)
    hidden = outputs.hidden_states[-1][:, :-1, :] # Last layer, no last token
    
    # Gnosis
    gate_logits = gnosis(hidden)
    gate_probs = torch.sigmoid(gate_logits)
    
    # LM Score
    logits = outputs.logits[0, :-1, :]
    targets = input_ids[0, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    lp = log_probs.gather(1, targets.unsqueeze(-1)).squeeze(-1).sum().item()
    
    return {
        "lp": lp,
        "gate_min": gate_probs.min().item(),
        "gate_mean": gate_probs.mean().item()
    }

# --- 4. EVAL LOOP ---
rows = []
print("Evaluating on BLiMP...")

for subset in BLIMP_SUBSETS:
    ds = load_dataset("blimp", subset, split="train")
    for i, item in enumerate(ds):
        if i >= 100: break # Increased sample size for better stats
        
        s_good = score_sentence(item['sentence_good'])
        s_bad = score_sentence(item['sentence_bad'])
        
        rows.append({
            "subset": subset,
            "lm_correct": int(s_good['lp'] > s_bad['lp']),
            "gate_correct": int(s_good['gate_min'] > s_bad['gate_min']),
            "good_gate": s_good['gate_min'],
            "bad_gate": s_bad['gate_min']
        })

# --- 5. STATS & PLOT ---
df = pd.DataFrame(rows)
delta = df['good_gate'].mean() - df['bad_gate'].mean()

print("\n=== RESULTS ===")
print(f"Backbone Acc: {df['lm_correct'].mean():.2%}")
print(f"Gate AUAC Acc: {df['gate_correct'].mean():.2%} (How often Gate prefers Good)")
print(f"Mean Gate (Good): {df['good_gate'].mean():.4f}")
print(f"Mean Gate (Bad):  {df['bad_gate'].mean():.4f}")
print(f"Delta: {delta:.4f}")

# Plot
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.kdeplot(df['good_gate'], fill=True, color='green', label='Good')
sns.kdeplot(df['bad_gate'], fill=True, color='red', label='Bad')
plt.title(f"Gate Distribution (Delta={delta:.3f})")
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(df['good_gate'], df['bad_gate'], alpha=0.3, c='blue', s=10)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("Good Gate")
plt.ylabel("Bad Gate")
plt.title("Points below line = Success")

plt.tight_layout()
plt.savefig("gnosis_robust_results.png")
print("Saved plot.")