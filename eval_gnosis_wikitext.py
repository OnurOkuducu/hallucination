import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
import numpy as np
import tqdm

# --- CONFIGURATION ---
STUDENT_NAME = "gpt2"
TEACHER_NAME = "gpt2-xl"
GNOSIS_PATH = "gnosis_robust.pt"
DEVICE = "cuda"
EVAL_BATCHES = 200 # How many batches to check

# --- CLASSES ---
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

# --- SETUP ---
print("Loading Models...")
student = GPT2LMHeadModel.from_pretrained(STUDENT_NAME).to(DEVICE).eval()
teacher = GPT2LMHeadModel.from_pretrained(TEACHER_NAME).to(DEVICE).eval()
gnosis = GnosisHead().to(DEVICE)
gnosis.load_state_dict(torch.load(GNOSIS_PATH, map_location=DEVICE))
gnosis.eval()

# Load Validation Data
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
tok = GPT2Tokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token

def collate(batch):
    texts = [x['text'] for x in batch if len(x['text']) > 20]
    if not texts: return None
    return tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to(DEVICE)

loader = torch.utils.data.DataLoader(dataset, batch_size=16, collate_fn=collate)

# --- EVALUATION ---
all_preds = []
all_labels = []

print("Running In-Distribution Evaluation (WikiText)...")
with torch.no_grad():
    for i, batch in enumerate(tqdm.tqdm(loader)):
        if i >= EVAL_BATCHES: break
        if batch is None: continue
        
        inputs = batch['input_ids']
        mask = batch['attention_mask']
        
        # 1. Get Ground Truth (Teacher)
        t_out = teacher(inputs)
        t_logits = t_out.logits[:, :-1, :]
        targets = inputs[:, 1:]
        mask_shifted = mask[:, 1:]
        
        loss_per_token = F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), targets.reshape(-1), reduction='none')
        loss_per_token = loss_per_token.view(targets.shape)
        
        # Determine threshold dynamically for fair eval (Median of this batch)
        # OR use fixed threshold if you want to test absolute performance
        # Let's use the threshold found during training (~2.64)
        THRESHOLD = 2.64
        
        # 1 = Easy (Low Loss), 0 = Hard (High Loss)
        labels = (loss_per_token < THRESHOLD).float()
        
        # 2. Get Gnosis Prediction
        s_out = student(inputs, output_hidden_states=True)
        hidden = s_out.hidden_states[-1][:, :-1, :]
        
        gate_logits = gnosis(hidden)
        gate_probs = torch.sigmoid(gate_logits)
        
        # 3. Store (Only valid tokens)
        valid_indices = mask_shifted == 1
        all_preds.extend(gate_probs[valid_indices].cpu().numpy())
        all_labels.extend(labels[valid_indices].cpu().numpy())

# --- METRICS ---
auroc = roc_auc_score(all_labels, all_preds)
print(f"\n=== WikiText Validation Results ===")
print(f"AUROC: {auroc:.4f}")
print(f"Chance Level: 0.5000")

if auroc > 0.65:
    print("✅ SUCCESS: The Gnosis head works on the data it was trained for.")
    print("   Next step: Use Domain Adaptation to make it work on BLiMP.")
else:
    print("❌ FAILURE: The head isn't generalizing even to validation data.")