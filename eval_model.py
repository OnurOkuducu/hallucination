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
STUDENT_NAME = "gpt2"       # Must match training
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GNOSIS_PATH = "gnosis_trained.pt" # Path to your saved weights
BLIMP_SUBSETS = [
    "anaphor_gender_agreement", "anaphor_number_agreement", 
    "determiner_noun_agreement_1", "drop_argument", 
    "irregular_past_participle_verbs", "regular_plural_subject_verb_agreement_1",
    "wh_questions_object_gap", "passive_1", "transitive"
]
# ---------------------

# --- 1. DEFINE GNOSIS HEAD (Must match training exactly) ---
class GnosisHead(nn.Module):
    def __init__(self, model_dim=768, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(model_dim + 2, hidden_dim), # +2 for Entropy/Norm
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        # x: [B, T, D]
        x_probs = F.softmax(x, dim=-1)
        entropy = -(x_probs * torch.log(x_probs + 1e-9)).sum(dim=-1, keepdim=True)
        mag = torch.norm(x, p=2, dim=-1, keepdim=True)
        features = torch.cat([x, entropy, mag], dim=-1)
        return self.net(features).squeeze(-1)

# --- 2. LOAD MODELS ---
print(f"Loading Backbone ({STUDENT_NAME})...")
backbone = GPT2LMHeadModel.from_pretrained(STUDENT_NAME).to(DEVICE)
backbone.eval()

print(f"Loading Gnosis Head from {GNOSIS_PATH}...")
gnosis = GnosisHead(model_dim=768).to(DEVICE)
state_dict = torch.load(GNOSIS_PATH, map_location=DEVICE)
gnosis.load_state_dict(state_dict)
gnosis.eval()

tokenizer = GPT2Tokenizer.from_pretrained(STUDENT_NAME)

# --- 3. SCORING FUNCTION ---
@torch.no_grad()
def score_sentence(sentence):
    """
    Returns:
        log_prob: Sum of log probabilities (Language Model Score)
        gate_min: The LOWEST gate score in the sentence (The 'Alarm')
        gate_mean: Average gate score
    """
    inputs = tokenizer(sentence, return_tensors='pt').to(DEVICE)
    input_ids = inputs['input_ids']
    
    # 1. Run Backbone
    outputs = backbone(input_ids, output_hidden_states=True)
    # Logits for LM score
    logits = outputs.logits[0, :-1, :]
    targets = input_ids[0, 1:]
    
    # LM Score (Log Prob)
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(1, targets.unsqueeze(-1)).squeeze(-1)
    total_lp = token_log_probs.sum().item()
    
    # 2. Run Gnosis Head
    # Hidden states of the last layer (before last token)
    hidden = outputs.hidden_states[-1][:, :-1, :] 
    
    gate_logits = gnosis(hidden)
    gate_probs = torch.sigmoid(gate_logits) # [1, Seq_Len]
    
    # We ignore the first token usually as it has no context, but here we take all valid
    return {
        "lp": total_lp,
        "gate_min": gate_probs.min().item(),
        "gate_mean": gate_probs.mean().item()
    }

# --- 4. EVALUATION LOOP ---
rows = []
print("Starting Evaluation...")

for subset in BLIMP_SUBSETS:
    ds = load_dataset("blimp", subset, split="train")
    # Limit to 50 samples per subset for speed
    for i, item in enumerate(ds):
        if i >= 50: break
        
        good = item['sentence_good']
        bad = item['sentence_bad']
        
        s_good = score_sentence(good)
        s_bad = score_sentence(bad)
        
        # Did the Language Model prefer the good sentence?
        lm_correct = s_good['lp'] > s_bad['lp']
        
        # Did the Gnosis Head give a HIGHER score to the Good sentence?
        # (We want High Gate = Easy/Correct, Low Gate = Hard/Wrong)
        gate_correct = s_good['gate_min'] > s_bad['gate_min']
        
        rows.append({
            "subset": subset,
            "lm_correct": int(lm_correct),
            "good_gate": s_good['gate_min'],
            "bad_gate": s_bad['gate_min']
        })

# --- 5. VISUALIZATION ---
df = pd.DataFrame(rows)
print("\n=== RESULTS ===")
print(f"LM Accuracy (Backbone): {df['lm_correct'].mean():.2%}")
print(f"Mean Gate (Good): {df['good_gate'].mean():.4f}")
print(f"Mean Gate (Bad):  {df['bad_gate'].mean():.4f}")
print(f"Delta: {df['good_gate'].mean() - df['bad_gate'].mean():.4f}")

# Plot
plt.figure(figsize=(12, 6))

# Histogram
plt.subplot(1, 2, 1)
sns.kdeplot(df['good_gate'], fill=True, color='green', label='Good (Grammatical)')
sns.kdeplot(df['bad_gate'], fill=True, color='red', label='Bad (Ungrammatical)')
plt.title("Distribution of Gnosis Confidence")
plt.xlabel("Gate Score (Min)")
plt.legend()

# Scatter
plt.subplot(1, 2, 2)
plt.scatter(df['good_gate'], df['bad_gate'], alpha=0.5, c='blue')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("Good Gate")
plt.ylabel("Bad Gate")
plt.title("Pairwise Comparison (Below line = Success)")

plt.tight_layout()
plt.savefig("gnosis_standalone_results.png")
print("Saved plot to gnosis_standalone_results.png")