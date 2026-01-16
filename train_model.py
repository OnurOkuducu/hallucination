import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
import tqdm
from transformers import GPT2Config


# --- CONFIGURATION ---
STUDENT_NAME = "gpt2"
TEACHER_NAME = "gpt2-xl"
BATCH_SIZE = 32
STEPS = 1000
LR = 1e-3
DEVICE = "cuda"

# --- 1. FULL GNOSIS HEAD (Hidden + Attention) ---
class FullGnosisHead(nn.Module):
    def __init__(self, model_dim=768, num_layers=12, num_heads=12, hidden_dim=128):
        super().__init__()
        
        # A. Hidden Stream
        self.conv = nn.Conv1d(model_dim, hidden_dim, kernel_size=5, padding=2)
        
        # B. Attention Stream
        # Input: [Batch, T, Layers, Heads, 2_Stats] (Entropy + Max)
        self.attn_dim = num_layers * num_heads * 2
        self.attn_proj = nn.Linear(self.attn_dim, hidden_dim)
        
        # C. Fusion
        self.net = nn.Sequential(
            nn.Linear(model_dim + hidden_dim + hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1)
        )

    def forward(self, x, attn_stats):
        # x: [B, T, D]
        # attn_stats: [B, T, L, H, 2]
        
        # 1. Hidden Features
        x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
        
        # 2. Attention Features
        B, T, L, H, F = attn_stats.shape
        attn_flat = attn_stats.view(B, T, -1) # Flatten layers/heads
        x_attn = self.attn_proj(attn_flat)
        
        # 3. Combine [Raw Hidden, Trajectory, Attention]
        features = torch.cat([x, x_conv, x_attn], dim=-1)
        return self.net(features).squeeze(-1)

# --- 2. SETUP ---

print("Loading models...")

# A. Student Setup (Explicit Config)
# We load the config first to force output_attentions=True
student_config = GPT2Config.from_pretrained(STUDENT_NAME)
student_config.output_hidden_states = True
student_config.output_attentions = True  # <--- CRITICAL FIX

student = GPT2LMHeadModel.from_pretrained(STUDENT_NAME, config=student_config).to(DEVICE).eval()

# B. Teacher Setup
teacher = GPT2LMHeadModel.from_pretrained(TEACHER_NAME).to(DEVICE).eval()

# C. Gnosis Head
# GPT-2 Small has 12 Layers, 12 Heads
gnosis = FullGnosisHead(model_dim=768, num_layers=12, num_heads=12).to(DEVICE)
optimizer = torch.optim.Adam(gnosis.parameters(), lr=LR)

# Data
print("Loading Data...")
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
tok = GPT2Tokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token

def collate_fn(batch):
    texts = [x['text'] for x in batch if len(x['text']) > 20]
    if not texts: return None
    return tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to(DEVICE)

loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn, shuffle=True)

# --- 3. TRAINING LOOP ---
print("Starting Full Gnosis Training...")
pbar = tqdm.tqdm(range(STEPS))
iter_loader = iter(loader)

for step in pbar:
    try:
        batch = next(iter_loader)
    except StopIteration:
        iter_loader = iter(loader)
        batch = next(iter_loader)
        
    if batch is None: continue
    
    inputs = batch['input_ids']
    mask = batch['attention_mask']

    with torch.no_grad():
        # A. Teacher (Labels) - Using Median Teacher Loss (Best Result so far)
        t_out = teacher(inputs)
        t_logits = t_out.logits[:, :-1, :]
        targets = inputs[:, 1:]
        mask_shifted = mask[:, 1:]
        
        loss_per_token = F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), targets.reshape(-1), reduction='none').view(targets.shape)
        
        valid_losses = loss_per_token[mask_shifted == 1]
        if len(valid_losses) == 0: continue
        threshold = valid_losses.median()
        labels = (loss_per_token < threshold).float()

        # B. Student (Hidden + Attention)
        s_out = student(inputs)
        hidden = s_out.hidden_states[-1][:, :-1, :]
        
        # Process Attention Maps [Layers, Batch, Heads, T, T]
        # We need to extract stats: Entropy & Max
        # This is heavy, so we do it carefully
        attentions = s_out.attentions # Tuple of 12 tensors
        
        # We need to align attention with hidden states.
        # Hidden[t] predicts Target[t].
        # Attention[t] is the map used to generate Hidden[t].
        # We just need to slice the time dimension to match 'hidden' (remove last token)
        
        attn_stats_list = []
        for layer_attn in attentions:
            # layer_attn: [B, H, T, T]
            # Slice time to match targets
            layer_attn = layer_attn[:, :, :-1, :-1] 
            
            # 1. Entropy
            # -(p * log p)
            entropy = -(layer_attn * torch.log(layer_attn + 1e-9)).sum(dim=-1) # [B, H, T-1]
            seq_len = entropy.size(-1)
            # Shape: [1, 1, T-1] to broadcast over Batch and Heads
            positions = torch.arange(1, seq_len + 1, device=DEVICE).view(1, 1, -1)
            max_possible_entropy = torch.log(positions + 1.0) 
        
            # Normalized Entropy (0.0 to 1.0)
            entropy = entropy / max_possible_entropy
            
            # 2. Max
            max_val = layer_attn.max(dim=-1).values # [B, H, T-1]
            
            # Stack features: [B, T-1, H, 2]
            stats = torch.stack([entropy, max_val], dim=-1).permute(0, 2, 1, 3)
            attn_stats_list.append(stats)
            
        # Stack Layers: [B, T-1, L, H, 2]
        attn_tensor = torch.stack(attn_stats_list, dim=2)

    # C. Train
    gate_logits = gnosis(hidden, attn_tensor)
    loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    loss = loss_fn(gate_logits, labels)
    
    active_loss = (loss * mask_shifted).sum() / mask_shifted.sum()
    
    optimizer.zero_grad()
    active_loss.backward()
    optimizer.step()
    
    preds = (torch.sigmoid(gate_logits) > 0.5).float()
    acc = ((preds == labels) * mask_shifted).sum() / mask_shifted.sum()
    
    pbar.set_description(f"Loss:{active_loss.item():.3f} | Acc:{acc:.1%} | Thresh:{threshold:.2f}")

torch.save(gnosis.state_dict(), "gnosis_full.pt")
print("Saved gnosis_full.pt")