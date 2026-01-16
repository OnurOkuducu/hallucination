import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
STUDENT_NAME = "gpt2"
DEVICE = "cuda"
GNOSIS_PATH = "gnosis_calibrated.pt" 
BLIMP_SUBSETS = [
    "anaphor_gender_agreement", "anaphor_number_agreement", 
    "determiner_noun_agreement_1", "drop_argument", 
    "irregular_past_participle_verbs", "regular_plural_subject_verb_agreement_1",
    "wh_questions_object_gap", "passive_1", "transitive"
]

# --- 1. MODEL SETUP (Same as before) ---
class GnosisHead(nn.Module):
    def __init__(self, model_dim=768, hidden_dim=128):
        super().__init__()
        self.conv = nn.Conv1d(model_dim, hidden_dim, kernel_size=5, padding=2)
        self.stats_proj = nn.Linear(2, hidden_dim) 
        self.net = nn.Sequential(
            nn.Linear(model_dim + hidden_dim + hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1)
        )
    def forward(self, x):
        x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
        x_probs = F.softmax(x, dim=-1)
        entropy = -(x_probs * torch.log(x_probs + 1e-9)).sum(dim=-1, keepdim=True)
        mag = torch.norm(x, p=2, dim=-1, keepdim=True)
        stats = self.stats_proj(torch.cat([entropy, mag], dim=-1))
        features = torch.cat([x, x_conv, stats], dim=-1)
        return self.net(features).squeeze(-1)

print(f"Loading models...")
backbone = GPT2LMHeadModel.from_pretrained(STUDENT_NAME).to(DEVICE).eval()
tokenizer = GPT2Tokenizer.from_pretrained(STUDENT_NAME)
gnosis = GnosisHead().to(DEVICE)
gnosis.load_state_dict(torch.load(GNOSIS_PATH, map_location=DEVICE))
gnosis.eval()

# --- 2. PRECISION SCORING FUNCTION ---
def get_critical_score(sentence_good, sentence_bad):
    """
    Finds the first token where sentences differ and returns Gnosis score at that token.
    """
    # Tokenize
    enc_good = tokenizer(sentence_good, return_tensors='pt').to(DEVICE)
    enc_bad = tokenizer(sentence_bad, return_tensors='pt').to(DEVICE)
    
    ids_good = enc_good['input_ids'][0]
    ids_bad = enc_bad['input_ids'][0]
    
    # 1. Find the Critical Index (First different token)
    min_len = min(len(ids_good), len(ids_bad))
    diff_idx = -1
    for i in range(min_len):
        if ids_good[i] != ids_bad[i]:
            diff_idx = i
            break
            
    if diff_idx == -1: return None # Strings were identical (shouldn't happen in BLiMP)

    # 2. Run Backbone & Gnosis ONLY up to the critical point?
    # Actually, we need to run up to diff_idx.
    # Note: Hidden state at index `i` contains context for `0...i`.
    # We want the score associated with PRODUCING the error token.
    # In GPT-2, Hidden[i] is used to predict Token[i+1].
    # So if the error is at index `i` in the input, we want the hidden state at `i-1`.
    
    # Let's get the hidden states for the *entire* sequence first
    with torch.no_grad():
        out_good = backbone(enc_good['input_ids'], output_hidden_states=True)
        out_bad = backbone(enc_bad['input_ids'], output_hidden_states=True)
        
        # Last layer hidden states
        h_good = out_good.hidden_states[-1] # [1, Seq, D]
        h_bad = out_bad.hidden_states[-1]
        
        # Run Gnosis
        g_good_seq = torch.sigmoid(gnosis(h_good))[0] # [Seq]
        g_bad_seq = torch.sigmoid(gnosis(h_bad))[0]


        
        # 3. Extract Score at Critical Index
        # The token at `diff_idx` is the error.
        # The hidden state that generated/processed that error is at `diff_idx` (in HF output alignment)
        # (HF hidden_states[i] corresponds to the processing of input_ids[i])
        
        score_good = g_good_seq[diff_idx].item()
        score_bad = g_bad_seq[diff_idx].item()

        lp_good = out_good.logits[0, diff_idx-1].log_softmax(dim=-1)[ids_good[diff_idx]].item()
        lp_bad = out_bad.logits[0, diff_idx-1].log_softmax(dim=-1)[ids_bad[diff_idx]].item()
        
        #return lp_good, lp_bad
        return score_good, score_bad

# --- 3. EVALUATION ---
rows = []
print("Starting Precision Evaluation...")

for subset in BLIMP_SUBSETS:
    ds = load_dataset("blimp", subset, split="train")
    for i, item in enumerate(ds):
        if i >= 100: break
        
        try:
            s_good, s_bad = get_critical_score(item['sentence_good'], item['sentence_bad'])
            
            rows.append({
                "subset": subset,
                "gate_correct": int(s_good > s_bad),
                "good_gate": s_good,
                "bad_gate": s_bad
            })
        except:
            continue

df = pd.DataFrame(rows)
delta = df['good_gate'].mean() - df['bad_gate'].mean()

print("\n=== PRECISION RESULTS ===")
print(f"Gate Accuracy (Correct Preference): {df['gate_correct'].mean():.2%}")
print(f"Mean Gate (Good Token): {df['good_gate'].mean():.4f}")
print(f"Mean Gate (Bad Token):  {df['bad_gate'].mean():.4f}")
print(f"Delta: {delta:.4f}")