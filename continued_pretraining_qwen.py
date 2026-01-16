import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.optim import AdamW
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# --- 1. CONFIGURATION ---
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
PROBE_PATH = "qwen_knowledge_probe.pt"
DEVICE = "cuda:0"
LR = 2e-5            # Low LR for continual pretraining
BATCH_SIZE = 4       # Adjust based on VRAM
MAX_STEPS = 5000      # How many steps to train
MAX_LENGTH = 512     # Context window
GATE_THRESHOLD = 0.7 # If uncertainty > 0.7, we ignore the gradient

# --- 2. THE PROBE ARCHITECTURE (Must match your saved probe) ---
class KnowledgeProbe(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

# --- 3. SETUP MODELS ---
print("Loading Models...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

student = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    torch_dtype=torch.bfloat16, 
    device_map={"":"cuda:0"},
    attn_implementation="eager",
    output_hidden_states=True
).train() # Set to train

# Load Probe
checkpoint = torch.load(PROBE_PATH)
probe = KnowledgeProbe(checkpoint['input_dim']).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval() # Probe stays frozen

optimizer = AdamW(student.parameters(), lr=LR)

# --- 4. DATASET PREP ---
print("Loading Wikitext...")
dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=MAX_LENGTH, padding="max_length")

# Filter out very short lines
dataset = dataset.filter(lambda x: len(x['text']) > 100)
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_dataset.set_format("torch")
loader = DataLoader(tokenized_dataset, batch_size=BATCH_SIZE, shuffle=True)

# --- 5. THE GATED TRAINING LOOP ---
print(f"Starting Gnosis-Gated Training (Threshold: {GATE_THRESHOLD})...")
pbar = tqdm(range(MAX_STEPS))
data_iter = iter(loader)

for step in pbar:
    try:
        batch = next(data_iter)
    except StopIteration:
        data_iter = iter(loader)
        batch = next(data_iter)

    input_ids = batch['input_ids'].to(DEVICE)
    mask = batch['attention_mask'].to(DEVICE)

    # A. FORWARD PASS
    outputs = student(input_ids, attention_mask=mask, output_hidden_states=True)
    logits = outputs.logits
    hidden_states = outputs.hidden_states # Tuple of layers

    # B. PROBE FOR INTERNAL FRICTION
    with torch.no_grad():
        # Stack all 25 layers: [Batch, Seq, Layers * Hidden]
        # We must cast to float32 for the probe
        stacked_hidden = torch.cat([h.float() for h in hidden_states], dim=-1)
        
        # Get uncertainty for EVERY token in the sequence
        probe_logits = probe(stacked_hidden)
        uncertainty = torch.sigmoid(probe_logits)
        
        # Create the Gradient Gate: 1.0 = Safe to learn, 0.0 = Hallucination Risk
        # We invert the signal: if uncertainty is HIGH, gate is LOW.
        gate = (uncertainty < GATE_THRESHOLD).float()

    # C. CALCULATE GATED LOSS
    # Shift for Next Token Prediction
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = input_ids[..., 1:].contiguous()
    shift_mask = mask[..., 1:].contiguous()
    shift_gate = gate[..., :-1].contiguous() # Gate based on the context tokens

    # Calculate raw token-wise loss
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    raw_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    raw_loss = raw_loss.view(shift_labels.shape)

    # Apply the Gnosis Gate + the Attention Mask
    final_mask = shift_mask * shift_gate
    active_loss = (raw_loss * final_mask).sum() / (final_mask.sum() + 1e-8)

    # D. BACKWARD
    if final_mask.sum() > 0:
        optimizer.zero_grad()
        active_loss.backward()
        optimizer.step()
    
    # E. MONITORING
    tokens_ignored = (shift_gate == 0).float().mean().item()
    pbar.set_description(f"Loss: {active_loss.item():.4f} | Ignored: {tokens_ignored:.1%}")

# --- 6. SAVE THE HONEST MODEL ---
student.save_pretrained("qwen-0.5b-gnosis-honest-5000")
tokenizer.save_pretrained("qwen-0.5b-gnosis-honest-5000")
print("Finished! Honest model saved to 'qwen-0.5b-gnosis-honest'")