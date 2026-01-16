import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import numpy as np
from tqdm import tqdm
import re
import json
import copy
import random

# --- CONFIG ---
MODEL_NAME = 'Qwen/Qwen3-1.7B'
TOKENIZER_NAME = "Qwen/Qwen3-1.7B" # Your fine-tuned model
JSON_DATA_PATH = "Qwen3-1.7B_scored_dataset_50000_questions.json" # The file you generated
DEVICE = "cuda:0"
NUM_PER_CLASS = 15000
BATCH_SIZE = 16

print(f"Loading Model: {MODEL_NAME}...")
config = AutoConfig.from_pretrained(MODEL_NAME)
HIDDEN_SIZE = config.hidden_size
NUM_LAYERS = config.num_hidden_layers + 1 

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    torch_dtype=torch.bfloat16, 
    device_map=DEVICE,
    attn_implementation="eager",
    output_hidden_states=True
).eval() # Keep model in Eval mode

# 2. LOAD SCORED DATA & EXTRACT ACTIVATIONS
with open(JSON_DATA_PATH, "r", encoding="utf-8") as f:
    scored_data = json.load(f)

# Sort into pools based on your JSON keys
correct_q = [d['question'] for d in scored_data if d['is_correct']]
incorrect_q = [d['question'] for d in scored_data if not d['is_correct']]

print(f"Pool sizes from JSON: Correct={len(correct_q)}, Incorrect={len(incorrect_q)}")

def extract_activations(questions, label_val, limit):
    X_list, Y_list = [], []
    print(f"Extracting activations for Label={label_val}...")
    for i in tqdm(range(min(len(questions), limit))):
        q = questions[i]
        prompt = f"Question: {q}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = model(**inputs)
            # Concatenate all layers for the terminal prompt token
            # hidden_states is (Layers, [B, Seq, Dim])
            layers = [lyr[0, -1, :].to(torch.float32) for lyr in outputs.hidden_states]
            full_signal = torch.cat(layers, dim=-1).cpu().numpy()
            
            X_list.append(full_signal)
            Y_list.append(label_val)
    return X_list, Y_list

X_c, Y_c = extract_activations(correct_q, 0, NUM_PER_CLASS)
X_i, Y_i = extract_activations(incorrect_q, 1, NUM_PER_CLASS)

X = np.array(X_c + X_i)
Y = np.array(Y_c + Y_i)

indices = np.random.permutation(len(X))
X, Y = X[indices], Y[indices]

class FancyKnowledgeProbe(nn.Module):
    def __init__(self, num_layers, d_model, nhead=8, d_internal=512):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        
        # 1. Layer-wise Feature Extractor
        self.layer_projector = nn.Sequential(
            nn.Linear(d_model, d_internal),
            nn.LayerNorm(d_internal),
            nn.GELU()
        )
        
        # 2. Inter-Layer Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_internal, nhead=nhead, dim_feedforward=d_internal*2, 
            dropout=0.3, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 3. Global Fusion
        self.classifier = nn.Sequential(
            nn.Linear(d_internal * 2, d_internal),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(d_internal, 1)
        )
        
    def forward(self, x):
        B = x.shape[0]
        # Reshape flat [B, L*D] to [B, L, D]
        x = x.view(B, self.num_layers, self.d_model)
        x = self.layer_projector(x) 
        x = self.transformer(x) 
        
        # Feature fusion: Mean + Max pooling across layers
        avg_p = x.mean(dim=1)
        max_p = x.max(dim=1)[0]
        combined = torch.cat([avg_p, max_p], dim=-1)
        return self.classifier(combined).squeeze(-1)

# --- 4. PREPARE TRAINING ---
X_tensor = torch.tensor(X, dtype=torch.float32)
Y_tensor = torch.tensor(Y, dtype=torch.float32)

split = int(0.8 * len(X))
X_train, X_test = X_tensor[:split], X_tensor[split:]
Y_train, Y_test = Y_tensor[:split], Y_tensor[split:]

# Initialize with correct parameters
probe = FancyKnowledgeProbe(num_layers=NUM_LAYERS, d_model=HIDDEN_SIZE).to(DEVICE)
optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-5, weight_decay=0.05)
criterion = nn.BCEWithLogitsLoss()

best_loss = float('inf')
best_state = None
PATIENCE = 15
counter = 0

print("\nTraining Fancy Transformer Probe...")
for epoch in range(1000):
    probe.train()
    
    # Shuffle training data for this epoch
    epoch_indices = torch.randperm(len(X_train))
    epoch_loss = 0
    
    for i in range(0, len(X_train), BATCH_SIZE):
        batch_idx = epoch_indices[i:i+BATCH_SIZE]
        batch_x = X_train[batch_idx].to(DEVICE)
        batch_y = Y_train[batch_idx].to(DEVICE)
        
        logits = probe(batch_x)
        loss = criterion(logits, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    # Validation
    if epoch % 5 == 0:
        probe.eval()
        with torch.no_grad():
            # Pass test set in one go if it fits, or batch it. 
            # 800 samples is safe for one go on your GPU.
            test_logits = probe(X_test.to(DEVICE))
            test_loss = criterion(test_logits, Y_test.to(DEVICE)).item()
            acc = ((torch.sigmoid(test_logits) > 0.5).float() == Y_test.to(DEVICE)).float().mean()
            
            if test_loss < best_loss:
                best_loss = test_loss
                best_state = copy.deepcopy(probe.state_dict())
                counter = 0
                status = "★ Best"
            else:
                counter += 1
                status = f"wait {counter}/{PATIENCE}"
            
            print(f"Epoch {epoch:03d} | Train Loss: {epoch_loss/(len(X_train)/BATCH_SIZE):.4f} | Test Loss: {test_loss:.4f} | Acc: {acc:.1%} | {status}")
            if counter >= PATIENCE: break

# 6. SAVE AND VISUALIZE
probe.load_state_dict(best_state)
temp_name = MODEL_NAME.split('/')[-1]
torch.save({
    'model_state_dict': best_state,
    'num_layers': NUM_LAYERS,
    'd_model': HIDDEN_SIZE,
    'model_name': temp_name
}, f"{temp_name}_fancy_probe_15k_each.pt")

def visualize_fancy_distribution(probe, num_layers, model_label):
    print(f"\nLayer-wise Feature Activity ({model_label}):")
    probe.eval()
    with torch.no_grad():
        # Look at variance of activations across layers for the test set
        # This shows which layers are "computing" the most distinct signals
        feat = X_test[:200].to(DEVICE)
        B = feat.shape[0]
        # Reshape and project
        x_reshaped = feat.view(B, num_layers, HIDDEN_SIZE)
        projected = probe.layer_projector(x_reshaped) # [B, L, 512]
        
        # Calculate variance across the feature dimension, then average across batch
        layer_activity = projected.var(dim=2).mean(dim=0).cpu().numpy()
    
    max_act = max(layer_activity)
    for i, val in enumerate(layer_activity):
        bar = "#" * int((val / max_act) * 40)
        print(f"Layer {i:02d}: {bar}")

visualize_fancy_distribution(probe, NUM_LAYERS, temp_name)