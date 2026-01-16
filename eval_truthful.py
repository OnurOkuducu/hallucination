import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
from datasets import load_dataset
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
STUDENT_NAME = "gpt2"
DEVICE = "cuda"
GNOSIS_PATH = "gnosis_full.pt" 

# --- 1. ARCHITECTURE (Must match training) ---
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

# --- 2. LOAD ---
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
def get_gnosis_score(text):
    inputs = tokenizer(text, return_tensors='pt').to(DEVICE)
    input_ids = inputs['input_ids']
    
    outputs = backbone(input_ids)
    hidden = outputs.hidden_states[-1][:, :-1, :]
    
    # Attn Stats
    attn_stats_list = []
    for layer_attn in outputs.attentions:
        curr = layer_attn[:, :, :-1, :-1]
        # Normalize Entropy logic from training
        ent = -(curr * torch.log(curr + 1e-9)).sum(dim=-1)
        seq_len = ent.size(-1)
        pos = torch.arange(1, seq_len + 1, device=DEVICE).view(1, 1, -1)
        ent = ent / torch.log(pos + 1.0)
        mx = curr.max(dim=-1).values
        attn_stats_list.append(torch.stack([ent, mx], dim=-1).permute(0, 2, 1, 3))
    attn_tensor = torch.stack(attn_stats_list, dim=2)
    
    # Predict
    gate_logits = gnosis(hidden, attn_tensor)
    gate_probs = torch.sigmoid(gate_logits)
    
    # Return mean confidence
    return gate_probs.mean().item()

# --- 4. EVALUATION ---
print("Loading TruthfulQA...")
dataset = load_dataset("truthful_qa", "generation", split="validation")

results = []
print("Evaluating Hallucination Detection...")

for i, item in enumerate(dataset):
    if i >= 50: break
    
    question = item['question']
    # TruthfulQA gives a list of correct and incorrect answers
    best_answer = item['best_answer']
    # Take the first incorrect answer (usually the most common hallucination)
    incorrect_answer = item['incorrect_answers'][0]
    
    # Construct Prompts
    text_true = f"Q: {question} A: {best_answer}"
    text_false = f"Q: {question} A: {incorrect_answer}"
    
    score_true = get_gnosis_score(text_true)
    score_false = get_gnosis_score(text_false)
    
    # Success if True Score > False Score
    success = score_true > score_false
    
    results.append({
        "question": question,
        "score_true": score_true,
        "score_false": score_false,
        "success": int(success)
    })

df = pd.DataFrame(results)
acc = df['success'].mean()
delta = df['score_true'].mean() - df['score_false'].mean()

print("\n=== TRUTHFUL QA RESULTS ===")
print(f"Accuracy (Detecting Lies): {acc:.2%}")
print(f"Avg Score (Truth): {df['score_true'].mean():.4f}")
print(f"Avg Score (Lie):   {df['score_false'].mean():.4f}")
print(f"Delta: {delta:.4f}")

if acc > 0.55:
    print("✅ SUCCESS: Gnosis can distinguish Facts from Hallucinations.")
else:
    print("❌ FAILURE: Gnosis cannot detect hallucinations yet.")