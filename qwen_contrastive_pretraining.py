import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.optim import AdamW
from datasets import load_dataset
from tqdm import tqdm

# --- CONFIG ---
MODEL_NAME = 'Qwen/Qwen2.5-0.5B' 
PROBE_PATH = "qwen_knowledge_probe.pt"
DEVICE = "cuda:0"
LAMBDA_MANIFOLD = 0.1  # Start small for stability
MARGIN = 1.0           
LR = 1e-5

# --- 1. LOAD FROZEN GNOSIS ---
class GnosisProbe(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

print("Loading Supervisor Probe...")
checkpoint = torch.load(PROBE_PATH)
gnosis = GnosisProbe(checkpoint['input_dim']).to(DEVICE).eval()
gnosis.load_state_dict(checkpoint['model_state_dict'])

# --- 2. LOAD TRAINABLE QWEN ---
print("Loading Model for G-COL Training...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"":"cuda:0"},
    attn_implementation="eager", output_hidden_states=True
).train() # Ensure train mode
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
optimizer = AdamW(model.parameters(), lr=LR)

# --- 3. G-COL LOSS FUNCTION (STABILIZED) ---
def compute_gcol_loss(hidden_states, probe_logits):
    # prob of incorrectness
    uncertainty = torch.sigmoid(probe_logits) 
    
    # Flatten across Batch and Sequence
    h = hidden_states.view(-1, hidden_states.size(-1))
    u = uncertainty.view(-1)
    
    # Thresholds for Manifold Sculpting
    is_safe = u < 0.2
    is_alarm = u > 0.8
    
    # If the batch doesn't have both types, we can't contrast them effectively
    if not is_safe.any() or not is_alarm.any():
        return None 

    # Calculate Manifold Centroids (detach target to prevent circular gradients)
    truth_centroid = h[is_safe].mean(dim=0, keepdim=True).detach()
    
    # Distance of every token to the 'Truth Manifold'
    dist_to_truth = torch.norm(h - truth_centroid, dim=1)
    
    # Loss: 
    # 1. Pull 'Safe' tokens toward the Truth Centroid
    # 2. Push 'Alarm' tokens away from the Truth Centroid (up to a margin)
    safe_loss = dist_to_truth[is_safe].mean()
    alarm_loss = torch.clamp(MARGIN - dist_to_truth[is_alarm], min=0).mean()
    
    return safe_loss + alarm_loss

# --- 4. TRAINING LOOP ---
dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)

print("Starting G-COL Manifold Sculpting...")
pbar = tqdm(enumerate(dataset), total=2000)
for step, item in pbar:
    if step > 2000: break
    
    # Tokenize and include labels for internal NTP loss calculation
    inputs = tokenizer(item['text'], return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
    if inputs.input_ids.shape[1] < 10: continue

    # Forward
    # Passing labels=input_ids enables the model to calculate its own CrossEntropy loss
    outputs = model(**inputs, labels=inputs['input_ids'], output_hidden_states=True)
    
    # NTP Loss
    loss_ce = outputs.loss
    
    # G-COL Manifold Loss
    # We must cast hidden states to float32 to ensure they stay on the autograd graph
    stacked_hidden = torch.cat([h.to(torch.float32) for h in outputs.hidden_states], dim=-1)
    
    with torch.no_grad():
        probe_logits = gnosis(stacked_hidden)
    
    loss_manifold = compute_gcol_loss(stacked_hidden, probe_logits)
    
    # Total Objective
    if loss_manifold is not None:
        total_loss = loss_ce + (LAMBDA_MANIFOLD * loss_manifold)
    else:
        total_loss = loss_ce
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    if step % 10 == 0:
        pbar.set_description(f"CE: {loss_ce.item():.3f} | Mani: {loss_manifold.item() if loss_manifold else 0:.3f}")

# --- 5. SAVE ---
model.save_pretrained("qwen-0.5b-gcol-manifold")
print("\nSaved ICML Candidate: qwen-0.5b-gcol-manifold")