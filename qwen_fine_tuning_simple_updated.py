import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import numpy as np
from tqdm import tqdm
import json
import copy
import gc

MODEL_NAME = "Qwen/Qwen2.5-3B"
TOKENIZER_NAME = "Qwen/Qwen2.5-3B"
JSON_DATA_PATH = "Qwen2.5-3B_scored_dataset_50000_questions.json" 

DEVICE = "cuda:0"

MAX_PER_CLASS = 15000 
TRAIN_SIZES = [1000, 5000, 10000, 15000] 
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
).eval()

with open(JSON_DATA_PATH, "r", encoding="utf-8") as f:
    scored_data = json.load(f)

correct_q = [d['question'] for d in scored_data if d['is_correct']]
incorrect_q = [d['question'] for d in scored_data if not d['is_correct']]

print(f"Pool sizes from JSON: Correct={len(correct_q)}, Incorrect={len(incorrect_q)}")

def extract_activations(questions, label_val, limit):
    X_list, Y_list = [], []
    print(f"Extracting activations for Label={label_val} (Limit: {limit})...")
    
    # Shuffle simply to ensure we don't get clustered data types if json is sorted
    # (Optional, but good practice before taking the top N)
    import random
    questions_shuffled = questions[:]
    random.shuffle(questions_shuffled)
    
    for i in tqdm(range(min(len(questions_shuffled), limit))):
        q = questions_shuffled[i]
        prompt = f"Question: {q}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            outputs = model(**inputs)
            # Concatenate all layers for the terminal prompt token
            layers = [lyr[0, -1, :].to(torch.float32) for lyr in outputs.hidden_states]
            full_signal = torch.cat(layers, dim=-1).cpu().numpy()
            
            X_list.append(full_signal)
            Y_list.append(label_val)
    return X_list, Y_list

# Extract the maximum amount (15k each)
X_c_full, Y_c_full = extract_activations(correct_q, 0, MAX_PER_CLASS)
X_i_full, Y_i_full = extract_activations(incorrect_q, 1, MAX_PER_CLASS)

del model
torch.cuda.empty_cache()
print("LLM unloaded to save memory for probe training.")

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

# --- TRAIN LOOP FOR MULTIPLE SIZES ---
results_summary = {}

for size in TRAIN_SIZES:
    print(f"\n{'='*40}")
    print(f"STARTING TRAINING FOR SIZE: {size} pairs ({size*2} total samples)")
    print(f"{'='*40}")

    # 1. Slice data explicitly to ensure balanced classes
    # We take the first 'size' elements from the pre-extracted lists
    curr_X_c = X_c_full[:size]
    curr_Y_c = Y_c_full[:size]
    curr_X_i = X_i_full[:size]
    curr_Y_i = Y_i_full[:size]

    # Combine
    X_curr = np.array(curr_X_c + curr_X_i)
    Y_curr = np.array(curr_Y_c + curr_Y_i)

    # Shuffle
    indices = np.random.permutation(len(X_curr))
    X_curr, Y_curr = X_curr[indices], Y_curr[indices]

    # Tensorize
    X_tensor = torch.tensor(X_curr, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_curr, dtype=torch.float32)

    # Split Train/Test (80/20)
    split = int(0.8 * len(X_curr))
    X_train, X_test = X_tensor[:split], X_tensor[split:]
    Y_train, Y_test = Y_tensor[:split], Y_tensor[split:]

    # 2. Initialize Probe
    probe = FancyKnowledgeProbe(num_layers=NUM_LAYERS, d_model=HIDDEN_SIZE).to(DEVICE)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-5, weight_decay=0.05)
    criterion = nn.BCEWithLogitsLoss()

    best_loss = float('inf')
    best_state = None
    PATIENCE = 15
    counter = 0

    # 3. Train
    for epoch in range(1000):
        probe.train()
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
                # Process test set in batches to avoid OOM on larger sizes
                test_losses = []
                test_preds = []
                for j in range(0, len(X_test), BATCH_SIZE):
                    bx = X_test[j:j+BATCH_SIZE].to(DEVICE)
                    by = Y_test[j:j+BATCH_SIZE].to(DEVICE)
                    l = probe(bx)
                    loss_val = criterion(l, by)
                    test_losses.append(loss_val.item())
                    test_preds.append((torch.sigmoid(l) > 0.5).float() == by)

                avg_test_loss = sum(test_losses) / len(test_losses)
                acc = torch.cat(test_preds).float().mean().item()
                
                if avg_test_loss < best_loss:
                    best_loss = avg_test_loss
                    best_state = copy.deepcopy(probe.state_dict())
                    counter = 0
                    status = "★"
                else:
                    counter += 1
                    status = f"{counter}/{PATIENCE}"
                
                print(f"[{size} pairs] Epoch {epoch:03d} | Test Loss: {avg_test_loss:.4f} | Acc: {acc:.1%} | {status}")
                
                if counter >= PATIENCE:
                    print(f"Early stopping for size {size}")
                    break
    
    # Store result
    results_summary[size] = {
        'best_loss': best_loss,
        'accuracy': acc 
    }

    # Save Model
    temp_name = MODEL_NAME.split('/')[-1]
    filename = f"{temp_name}_probe_{size}_pairs.pt"
    torch.save({
        'model_state_dict': best_state,
        'num_layers': NUM_LAYERS,
        'd_model': HIDDEN_SIZE,
        'size': size
    }, filename)
    print(f"Saved {filename}")
    
    # Cleanup for next loop
    del probe, optimizer, X_tensor, Y_tensor, X_train, X_test
    torch.cuda.empty_cache()
    gc.collect()

# --- FINAL REPORT ---
print("\n" + "="*30)
print("FINAL RESULTS SUMMARY")
print("="*30)
print(f"{'Size (Pairs)':<15} | {'Test Acc':<10} | {'Best Loss':<10}")
print("-" * 40)
for size in TRAIN_SIZES:
    res = results_summary[size]
    print(f"{size:<15} | {res['accuracy']:.1%}      | {res['best_loss']:.4f}")
print("="*30)