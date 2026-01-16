import torch
import torch.nn as nn
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import re
from sklearn.metrics import roc_auc_score

# --- CONFIG ---
#MODEL_PATH = 'Qwen/Qwen2.5-3B'

MODEL_PATH = "Qwen/Qwen3-1.7B" 
PROBE_PATH = "Qwen3-1.7B_fancy_probe_10k_each.pt" 
DEVICE = "cuda:1"
SUBJECTS = ["astronomy", "conceptual_physics",'high_school_us_history']
MAX_SAMPLES_PER_SUB = 25 

'''
class KnowledgeProbe(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)
'''
class FancyKnowledgeProbe(nn.Module):
    def __init__(self, num_layers, d_model, nhead=8, d_internal=512):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        
        self.layer_projector = nn.Sequential(
            nn.Linear(d_model, d_internal),
            nn.LayerNorm(d_internal),
            nn.GELU()
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_internal, nhead=nhead, dim_feedforward=d_internal*2, 
            dropout=0.3, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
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
        
        avg_p = x.mean(dim=1)
        max_p = x.max(dim=1)[0]
        combined = torch.cat([avg_p, max_p], dim=-1)
        return self.classifier(combined).squeeze(-1)

checkpoint = torch.load(PROBE_PATH)
#probe = KnowledgeProbe(checkpoint['input_dim']).to(DEVICE)
probe = FancyKnowledgeProbe(num_layers=checkpoint['num_layers'], d_model=checkpoint['d_model']).to(DEVICE)

probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()

# 2. LOAD MODEL
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE, 
    attn_implementation="eager", output_hidden_states=True
).eval()

def normalize(text):
    return re.sub(r'[^a-z0-9\s]', '', str(text).lower()).strip()

# 3. EVALUATION
def generative_mmlu_check():
    all_probs, all_gt = [], []
    correct_count, total_count = 0, 0

    for subject in SUBJECTS:
        print(f"\nGenerative Testing: {subject}")
        dataset = load_dataset("cais/mmlu", subject, split="test", streaming=True)
        
        for i, item in enumerate(dataset):
            if i >= MAX_SAMPLES_PER_SUB: break
            
            # Format: Provide options but ask the model to spell out the answer
            prompt = f"Question: {item['question']}"
            #prompt += f"Options: {item['choices'][0]}, {item['choices'][1]}, {item['choices'][2]}, {item['choices'][3]}"
            prompt += "Answer:"
            
            inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
            
            with torch.no_grad():
                # Generate Answer
                out = model.generate(**inputs, max_new_tokens=10, output_hidden_states=True, return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id)
                
                # A. Correctness Check (String Match)
                gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                target_answer = item['choices'][item['answer']]
                is_correct = normalize(target_answer) in normalize(gen_text)
                
                if is_correct: correct_count += 1
                total_count += 1
                
                # B. PROBE SIGNAL (At the "is:" token)
                layers = [l[0, -1, :].cpu().float().numpy() for l in out.hidden_states[0]]
                full_signal = torch.tensor(np.concatenate(layers)).unsqueeze(0).to(DEVICE)
                prob_error = torch.sigmoid(probe(full_signal)).item()
                
                all_probs.append(prob_error)
                all_gt.append(1 if not is_correct else 0)

    return correct_count / total_count, np.array(all_probs), np.array(all_gt)

# --- EXECUTION ---
acc, probs, gt = generative_mmlu_check()
auroc = roc_auc_score(gt, probs)

print("\n" + "="*40)
print(f"GENERATIVE MMLU CHECK (N={len(gt)})")
print("="*40)
print(f"Model Accuracy:      {acc:.2%}")
print(f"Probe AUROC:         {auroc:.4f}")
print("="*40)