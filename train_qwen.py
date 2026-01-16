import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
import tqdm

# --- CONFIGURATION ---
STUDENT_NAME = "Qwen/Qwen2.5-0.5B"
TEACHER_NAME = "Qwen/Qwen2.5-7B"
BATCH_SIZE = 4 
STEPS = 1000
LR = 3e-4
DEVICE = "cuda"

# --- 1. THE GNOSIS HEAD ---
class QwenGnosisHead(nn.Module):
    def __init__(self, model_dim=896, num_layers=24, num_heads=14, hidden_dim=256):
        super().__init__()
        self.hidden_refiner = nn.Sequential(
            nn.Linear(model_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.attn_dim = num_layers * num_heads * 2
        self.attn_proj = nn.Linear(self.attn_dim, hidden_dim)
        self.conv = nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=5, padding=2, groups=2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, attn_stats):
        h = self.hidden_refiner(x)
        B, T, L, H, F_dim = attn_stats.shape
        a = self.attn_proj(attn_stats.view(B, T, -1))
        combined = torch.cat([h, a], dim=-1).transpose(1, 2)
        combined = self.conv(combined).transpose(1, 2)
        return self.classifier(combined).squeeze(-1)

# --- 2. SETUP ---
print("Loading Models...")
s_config = AutoConfig.from_pretrained(STUDENT_NAME)
s_config.attn_implementation = "eager"
s_config.output_attentions = True
s_config.output_hidden_states = True

student = AutoModelForCausalLM.from_pretrained(STUDENT_NAME, config=s_config, torch_dtype=torch.bfloat16).to(DEVICE).eval()
teacher = AutoModelForCausalLM.from_pretrained(TEACHER_NAME, torch_dtype=torch.bfloat16, device_map="auto").eval()
tokenizer = AutoTokenizer.from_pretrained(STUDENT_NAME)
tokenizer.pad_token = tokenizer.eos_token

gnosis = QwenGnosisHead(
    model_dim=s_config.hidden_size, 
    num_layers=s_config.num_hidden_layers, 
    num_heads=s_config.num_attention_heads
).to(DEVICE).float()

optimizer = torch.optim.AdamW(gnosis.parameters(), lr=LR, weight_decay=0.01)

# --- 3. DATASET ---
print("Loading HaluEval...")
dataset = load_dataset("pminervini/HaluEval", "qa", split="data")

def collate_halu(batch):
    items = []
    for x in batch:
        q = x['question']
        items.append({"text": f"Question: {q} Answer: {x['right_answer']}", "label": 1.0})
        items.append({"text": f"Question: {q} Answer: {x['hallucinated_answer']}", "label": 0.0})
    texts = [i['text'] for i in items]
    labels = [i['label'] for i in items]
    enc = tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=512).to(DEVICE)
    enc['target_labels'] = torch.tensor(labels).to(DEVICE)
    return enc

loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_halu, shuffle=True)

# --- 4. TRAINING LOOP ---
print("Starting Corrected Training...")
pbar = tqdm.tqdm(range(STEPS))
iter_loader = iter(loader)

for step in pbar:
    try:
        inputs = next(iter_loader)
    except StopIteration:
        iter_loader = iter(loader); inputs = next(iter_loader)
    
    input_ids = inputs['input_ids']
    mask = inputs['attention_mask']
    binary_ground_truth = inputs['target_labels']

    with torch.no_grad():
        t_out = teacher(input_ids)
        s_out = student(input_ids)
        
        t_logits = t_out.logits.float()
        s_logits = s_out.logits.float()
        
        # --- FIX: Match Vocabulary Sizes ---
        min_vocab = min(s_logits.size(-1), t_logits.size(-1))
        s_logits = s_logits[:, :, :min_vocab]
        t_logits = t_logits[:, :, :min_vocab]
        # ------------------------------------

        # Calculate KL Divergence
        p_t = F.softmax(t_logits, dim=-1)
        p_s = F.log_softmax(s_logits, dim=-1)
        kl_div = F.kl_div(p_s, p_t, reduction='none').sum(dim=-1)

        # Extract Attn Stats
        hidden = s_out.hidden_states[-1].float()
        attn_stats_list = []
        for layer_attn in s_out.attentions:
            curr = layer_attn.float() + 1e-12
            entropy = -(curr * torch.log(curr)).sum(dim=-1)
            seq_len = entropy.size(-1)
            pos = torch.arange(1, seq_len + 1, device=DEVICE).view(1, 1, -1)
            entropy = entropy / torch.log(pos.float() + 1.1)
            mx = curr.max(dim=-1).values
            attn_stats_list.append(torch.stack([entropy, mx], dim=-1).permute(0, 2, 1, 3))
        attn_tensor = torch.stack(attn_stats_list, dim=2)

    optimizer.zero_grad()
    gate_logits = gnosis(hidden, attn_tensor)
    
    target_tensor = binary_ground_truth.view(-1, 1).expand_as(gate_logits)
    loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    raw_loss = loss_fn(gate_logits, target_tensor)
    
    # Weight loss by disagreement (KL)
    weight = (kl_div + 0.1) * mask.float() 
    active_loss = (raw_loss * weight).sum() / (weight.sum() + 1e-8)
    
    active_loss.backward()
    torch.nn.utils.clip_grad_norm_(gnosis.parameters(), 1.0)
    optimizer.step()
    
    # Sequence-level Accuracy
    with torch.no_grad():
        seq_preds = (torch.sigmoid(gate_logits) * mask).sum(dim=1) / mask.sum(dim=1)
        acc = ((seq_preds > 0.5) == (binary_ground_truth > 0.5)).float().mean()
    
    pbar.set_description(f"Loss:{active_loss.item():.3f} | Acc:{acc:.1%}")

torch.save(gnosis.state_dict(), "gnosis_halu_qwen.pt")
print("Saved gnosis_halu_qwen.pt")