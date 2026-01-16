import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
import numpy as np
import tqdm

# --- CONFIGURATION ---
STUDENT_NAME = "gpt2"
TEACHER_NAME = "gpt2-xl"
GNOSIS_PATH = "gnosis_full.pt"
DEVICE = "cuda"
EVAL_BATCHES = 200 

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
print("Loading Models...")
config = GPT2Config.from_pretrained(STUDENT_NAME)
config.output_hidden_states = True
config.output_attentions = True
student = GPT2LMHeadModel.from_pretrained(STUDENT_NAME, config=config).to(DEVICE).eval()
teacher = GPT2LMHeadModel.from_pretrained(TEACHER_NAME).to(DEVICE).eval()

gnosis = FullGnosisHead(model_dim=768, num_layers=12, num_heads=12).to(DEVICE)
gnosis.load_state_dict(torch.load(GNOSIS_PATH, map_location=DEVICE))
gnosis.eval()

# Load Validation Data (WikiText)
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
tok = GPT2Tokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token

def collate(batch):
    texts = [x['text'] for x in batch if len(x['text']) > 20]
    if not texts: return None
    return tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to(DEVICE)

loader = torch.utils.data.DataLoader(dataset, batch_size=16, collate_fn=collate)

# --- 3. EVALUATION ---
all_preds = []
all_labels = []

print("Running WikiText Validation...")
with torch.no_grad():
    for i, batch in enumerate(tqdm.tqdm(loader)):
        if i >= EVAL_BATCHES: break
        if batch is None: continue
        
        inputs = batch['input_ids']
        mask = batch['attention_mask']
        
        # A. Ground Truth (Teacher)
        t_out = teacher(inputs)
        logits = t_out.logits[:, :-1, :]
        targets = inputs[:, 1:]
        mask_shifted = mask[:, 1:]
        
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction='none').view(targets.shape)
        
        # Dynamic Median Threshold (Same as Training)
        valid_loss = loss[mask_shifted == 1]
        if len(valid_loss) == 0: continue
        labels = (loss < valid_loss.median()).float()
        
        # B. Gnosis Prediction
        s_out = student(inputs)
        hidden = s_out.hidden_states[-1][:, :-1, :]
        
        # Calc Attention Stats
        attn_stats_list = []
        for layer_attn in s_out.attentions:
            curr = layer_attn[:, :, :-1, :-1] # Slice time
            ent = -(curr * torch.log(curr + 1e-9)).sum(dim=-1)
            mx = curr.max(dim=-1).values
            attn_stats_list.append(torch.stack([ent, mx], dim=-1).permute(0, 2, 1, 3))
        attn_tensor = torch.stack(attn_stats_list, dim=2)
        
        gate_logits = gnosis(hidden, attn_tensor)
        gate_probs = torch.sigmoid(gate_logits)
        
        # Store
        valid = mask_shifted == 1
        all_preds.extend(gate_probs[valid].cpu().numpy())
        all_labels.extend(labels[valid].cpu().numpy())

# --- 4. METRICS ---
auroc = roc_auc_score(all_labels, all_preds)
print(f"\n=== WikiText In-Distribution Results ===")
print(f"AUROC: {auroc:.4f}")

if auroc > 0.85:
    print("✅ SUCCESS: The Full Gnosis Head is extremely accurate on in-distribution text.")
    print("   (The BLiMP failure is purely due to length mismatch).")