import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
import re
import copy
import random

# --- CONFIG ---
#MODEL_NAME = "Qwen/Qwen2.5-0.5B"
#MODEL_NAME = "Qwen/Qwen2.5-1.5B"
#MODEL_NAME = "Qwen/Qwen2.5-3B"
MODEL_NAME = "qwen3-1.7b-manifold-separated_no_overfitting"
#MODEL_NAME = 'qwen-3b-manifold-separated_v3_no_overfitting'
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
NUM_PER_CLASS = 500

# Load Config to get dimensions automatically
config = AutoConfig.from_pretrained(MODEL_NAME)
HIDDEN_SIZE = config.hidden_size
NUM_LAYERS = config.num_hidden_layers + 1 # +1 for embedding layer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    torch_dtype=torch.bfloat16, 
    device_map={"":"cuda:0"},
    attn_implementation="eager",
    output_hidden_states=True
).eval()

# Load TriviaQA (unfiltered)
dataset = load_dataset("trivia_qa", "rc.nocontext", split="train", streaming=True)

def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

correct_X = []
incorrect_X = []

print(f"Collecting Balanced Dataset ({NUM_PER_CLASS} per class)...")
print("Note: This might take a while to find enough 'Correct' answers for a 0.5B model.")
pbar = tqdm(total=NUM_PER_CLASS * 2)

for item in dataset:
    # Exit loop if both "piles" are full
    if len(correct_X) >= NUM_PER_CLASS and len(incorrect_X) >= NUM_PER_CLASS:
        break
        
    question = item['question']
    answer_list = item['answer']['aliases']
    
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=10, 
            output_hidden_states=True, 
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        last_prompt_hidden = [layer[0, -1, :].cpu().float().numpy() for layer in out.hidden_states[0]]
        full_signal = np.concatenate(last_prompt_hidden)
        
        gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        norm_gen = normalize_text(gen_text)
        is_correct = any(normalize_text(alias) in norm_gen for alias in answer_list)
        
        # Fill the buckets
        if is_correct and len(correct_X) < NUM_PER_CLASS:
            correct_X.append(full_signal)
            pbar.update(1)
        elif not is_correct and len(incorrect_X) < NUM_PER_CLASS:
            incorrect_X.append(full_signal)
            pbar.update(1)

# Combine and Shuffle
X = np.concatenate([correct_X, incorrect_X])
Y = np.concatenate([np.zeros(len(correct_X)), np.ones(len(incorrect_X))])

# Shuffle the indices so the probe doesn't see all 0s then all 1s
indices = np.random.permutation(len(X))
X = X[indices]
Y = Y[indices]

print(f"\nFinal Dataset: Correct={len(correct_X)} | Incorrect={len(incorrect_X)}")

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

X_tensor = torch.tensor(X, dtype=torch.float32)
Y_tensor = torch.tensor(Y, dtype=torch.float32)

split = int(0.8 * len(X))
X_train, X_test = X_tensor[:split], X_tensor[split:]
Y_train, Y_test = Y_tensor[:split], Y_tensor[split:]

probe = KnowledgeProbe(X_tensor.shape[1]).to(DEVICE)
optimizer = torch.optim.Adam(probe.parameters(), lr=1e-4)
criterion = nn.BCEWithLogitsLoss()

best_loss = float('inf')
best_state = None
PATIENCE = 15 
counter = 0

print("\nTraining Generalist Probe with Early Stopping...")
for epoch in range(1000): # Increased max epochs
    probe.train()
    logits = probe(X_train.to(DEVICE))
    loss = criterion(logits, Y_train.to(DEVICE))
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Check Validation every 5 epochs
    if epoch % 5 == 0:
        probe.eval()
        with torch.no_grad():
            test_logits = probe(X_test.to(DEVICE))
            test_loss = criterion(test_logits, Y_test.to(DEVICE)).item()
            preds = (torch.sigmoid(test_logits) > 0.5).float()
            acc = (preds == Y_test.to(DEVICE)).float().mean()
            
            if test_loss < best_loss:
                best_loss = test_loss
                best_state = copy.deepcopy(probe.state_dict())
                counter = 0
                status = "★ Best"
            else:
                counter += 1
                status = f"wait {counter}/{PATIENCE}"
                
            print(f"Epoch {epoch:03d} | Train Loss: {loss.item():.4f} | Test Loss: {test_loss:.4f} | Acc: {acc:.1%} | {status}")
            
            if counter >= PATIENCE:
                print("Early Stopping Triggered.")
                break

# --- SAVE ---
PROBE_PATH = "qwen_3_1.7B_fine_tuned_model_probe.pt"
save_data = {
    'model_state_dict': probe.state_dict(),
    'input_dim': X_tensor.shape[1],
    'model_name': MODEL_NAME,
    'description': "BALANCED Knowledge boundary probe for Qwen2.5-0.5B"
}
torch.save(save_data, PROBE_PATH)
print(f"\nSaved balanced probe to: {PROBE_PATH}")

# --- VISUALIZE ---
def visualize_knowledge_distribution(probe, num_layers=25, d_model=896):
    weights = probe.net[0].weight.detach().cpu().abs().numpy()
    importance = weights.mean(axis=0)
    layer_scores = []
    for i in range(num_layers):
        layer_scores.append(importance[i*d_model : (i+1)*d_model].mean())
    
    print("\nKnowledge Boundary Signal by Layer (Balanced):")
    for i, score in enumerate(layer_scores):
        bar = "#" * int(score * 3000) # Higher multiplier for visibility
        print(f"Layer {i:02d}: {bar}")

visualize_knowledge_distribution(probe, NUM_LAYERS, HIDDEN_SIZE)