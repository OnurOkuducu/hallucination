import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- CONFIGURATION ---
STUDENT_NAME = "gpt2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GNOSIS_PATH = "gnosis_full.pt" 

# Context buffer helps stabilization
CONTEXT_PREFIX = "In the English language, there are many complex rules regarding grammar and syntax. Here is an example: "

BLIMP_SUBSETS = [
    "anaphor_gender_agreement", "anaphor_number_agreement", 
    "determiner_noun_agreement_1", "drop_argument", 
    "irregular_past_participle_verbs", "regular_plural_subject_verb_agreement_1",
    "wh_questions_object_gap", "passive_1", "transitive"
]

# --- 1. ARCHITECTURE ---
class FullGnosisHead(nn.Module):
    def __init__(self, model_dim=768, num_layers=12, num_heads=12, hidden_dim=128):
        super().__init__()
        self.conv = nn.Conv1d(model_dim, hidden_dim, kernel_size=5, padding=2)
        self.attn_dim = num_layers * num_heads * 2
        self.attn_proj = nn.Linear(self.attn_dim, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(model_dim + hidden_dim + hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1)
        )

    def forward(self, x, attn_stats):
        x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
        B, T, L, H, F = attn_stats.shape
        attn_flat = attn_stats.view(B, T, -1)
        x_attn = self.attn_proj(attn_flat)
        features = torch.cat([x, x_conv, x_attn], dim=-1)
        return self.net(features).squeeze(-1)

# --- 2. SETUP ---
print(f"Loading models...")
config = GPT2Config.from_pretrained(STUDENT_NAME)
config.output_hidden_states = True
config.output_attentions = True
backbone = GPT2LMHeadModel.from_pretrained(STUDENT_NAME, config=config).to(DEVICE).eval()
tokenizer = GPT2Tokenizer.from_pretrained(STUDENT_NAME)

gnosis = FullGnosisHead(model_dim=768, num_layers=12, num_heads=12).to(DEVICE)
gnosis.load_state_dict(torch.load(GNOSIS_PATH, map_location=DEVICE))
gnosis.eval()

# --- 3. SCORING ---
@torch.no_grad()
def score_sentence(sentence):
    full_text = CONTEXT_PREFIX + sentence
    inputs = tokenizer(full_text, return_tensors='pt').to(DEVICE)
    input_ids = inputs['input_ids']
    prefix_len = len(tokenizer.encode(CONTEXT_PREFIX))
    
    # Backbone
    outputs = backbone(input_ids)
    hidden = outputs.hidden_states[-1][:, :-1, :]
    
    # Attentions
    attn_stats_list = []
    for layer_attn in outputs.attentions:
        # layer_attn: [B, H, T, T]
        curr_attn = layer_attn[:, :, :-1, :-1] # Slice time
        
        # 1. Entropy
        entropy = -(curr_attn * torch.log(curr_attn + 1e-9)).sum(dim=-1)
        
        # --- FIX: NORMALIZE ENTROPY (Match Training) ---
        seq_len = entropy.size(-1)
        positions = torch.arange(1, seq_len + 1, device=DEVICE).view(1, 1, -1)
        max_possible_entropy = torch.log(positions + 1.0)
        entropy = entropy / max_possible_entropy
        # -----------------------------------------------
        
        # 2. Max
        max_val = curr_attn.max(dim=-1).values
        
        stats = torch.stack([entropy, max_val], dim=-1).permute(0, 2, 1, 3)
        attn_stats_list.append(stats)
        
    attn_tensor = torch.stack(attn_stats_list, dim=2)
    
    # Gnosis
    gate_logits = gnosis(hidden, attn_tensor)
    gate_probs = torch.sigmoid(gate_logits)
    
    # Slice Logic
    relevant_gate_probs = gate_probs[0, prefix_len-1:]
    
    # LM LogProb
    logits = outputs.logits[0, :-1, :]
    targets = input_ids[0, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    
    relevant_targets = targets[prefix_len-1:]
    relevant_log_probs = log_probs[prefix_len-1:]
    lp = relevant_log_probs.gather(1, relevant_targets.unsqueeze(-1)).squeeze(-1).sum().item()
    
    return {
        "lp": lp,
        "gate_min": relevant_gate_probs.min().item(),
        "gate_mean": relevant_gate_probs.mean().item()
    }

# --- 4. EVALUATION ---
rows = []
print("Evaluating BLiMP (Normalized + Buffer)...")

for subset in BLIMP_SUBSETS:
    ds = load_dataset("blimp", subset, split="train")
    for i, item in enumerate(ds):
        if i >= 100: break
        
        s_good = score_sentence(item['sentence_good'])
        s_bad = score_sentence(item['sentence_bad'])
        
        rows.append({
            "subset": subset,
            "gate_correct": int(s_good['gate_min'] > s_bad['gate_min']),
            "good_gate": s_good['gate_min'],
            "bad_gate": s_bad['gate_min']
        })

df = pd.DataFrame(rows)
delta = df['good_gate'].mean() - df['bad_gate'].mean()

print("\n=== RESULTS ===")
print(f"Gate Accuracy: {df['gate_correct'].mean():.2%}")
print(f"Mean Good: {df['good_gate'].mean():.4f}")
print(f"Mean Bad:  {df['bad_gate'].mean():.4f}")
print(f"Delta: {delta:.4f}")

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.kdeplot(df['good_gate'], fill=True, color='green', label='Good')
sns.kdeplot(df['bad_gate'], fill=True, color='red', label='Bad')
plt.title(f"Distribution (Delta={delta:.4f})")
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(df['good_gate'], df['bad_gate'], alpha=0.3, c='blue', s=10)
plt.plot([0, 1], [0, 1], 'k--')
plt.title(f"Acc: {df['gate_correct'].mean():.2%}")

plt.tight_layout()
plt.savefig("gnosis_final_normalized.png")
print("Saved plot.")