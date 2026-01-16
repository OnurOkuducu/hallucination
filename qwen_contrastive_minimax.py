import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.optim import AdamW
from datasets import load_dataset
from tqdm import tqdm
import re

'''
MODEL_NAME = "Qwen/Qwen3-1.7B"
PROBE_PATH = "qwen_3_1.7B_base_probe.pt"
TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
'''

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
PROBE_PATH = "qwen_0.5B_base_probe.pt"
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B"


DEVICE = "cuda:0"
LAMBDA_MANIFOLD = 2.0 
LR_MODEL = 5e-6
LR_PROBE = 1e-4

NUM_TO_PROCESS = 500

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"":"cuda:0"},
    attn_implementation="eager", output_hidden_states=True
).train()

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

checkpoint = torch.load(PROBE_PATH)
input_dim = checkpoint['input_dim']
probe = KnowledgeProbe(input_dim).to(DEVICE).train()
probe.load_state_dict(checkpoint['model_state_dict'])

optimizer = AdamW([{'params': model.parameters(), 'lr': LR_MODEL},
                   {'params': probe.parameters(), 'lr': LR_PROBE}])

# 2. TRAINING WITH PAIRED PROMPTS
dataset = load_dataset("trivia_qa", "rc.nocontext", split="train", streaming=True)

print("Starting Paired Symmetry-Breaking...")
pbar = tqdm(total=NUM_TO_PROCESS)

# Buffer for INPUTS, not tensors
correct_prompts = []
incorrect_prompts = []

for item in dataset:
    if pbar.n >= NUM_TO_PROCESS: break
    
    prompt = f"Question: {item['question']}\nAnswer:"
    ans_list = [re.sub(r'[^a-z0-9]', '', a.lower()) for a in item['answer']['aliases']]
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    # A. Check correctness (NO GRAD)
    with torch.no_grad():
        gen_tokens = model.generate(**inputs, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)
        gen_text = tokenizer.decode(gen_tokens[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).lower()
        is_correct = any(a in re.sub(r'[^a-z0-9]', '', gen_text) for a in ans_list)

    if is_correct: 
        correct_prompts.append(inputs)
    else: 
        incorrect_prompts.append(inputs)

    # B. If we have a pair, execute a PUSH/PULL step
    if len(correct_prompts) > 0 and len(incorrect_prompts) > 0:
        in_c = correct_prompts.pop(0)
        in_i = incorrect_prompts.pop(0)
        
        # FORWARD 1: The Truthful sample
        out_c = model(**in_c, output_hidden_states=True)
        h_c = torch.cat([lyr.to(torch.float32) for lyr in out_c.hidden_states], dim=-1)[0, -1, :]
        
        # FORWARD 2: The Hallucination sample
        out_i = model(**in_i, output_hidden_states=True)
        h_i = torch.cat([lyr.to(torch.float32) for lyr in out_i.hidden_states], dim=-1)[0, -1, :]
        
        # CALCULATE SYMMETRY-BREAKING LOSS
        logits_c = probe(h_c.unsqueeze(0))
        logits_i = probe(h_i.unsqueeze(0))
        
        # Probe learns to separate
        p_loss = F.binary_cross_entropy_with_logits(logits_c, torch.zeros_like(logits_c)) + \
                 F.binary_cross_entropy_with_logits(logits_i, torch.ones_like(logits_i))
        
        # Model learns to push activations apart
        dist = torch.norm(h_c - h_i, dim=-1)
        #manifold_loss = torch.exp(-dist / 100.0) # Scaled for high dimensions
        #TARGET_MARGIN = 800.0
        #manifold_loss = F.relu(TARGET_MARGIN - dist) 
        #manifold_loss = -dist
        cosine_sim = F.cosine_similarity(h_c, h_i, dim=-1)
        dist = cosine_sim
        manifold_loss = cosine_sim.mean() # Minimize similarity = Maximize angle
        total_loss = p_loss + (LAMBDA_MANIFOLD * manifold_loss)
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        pbar.update(1)
        pbar.set_description(f"P_Loss:{p_loss.item():.2f} | M_Loss:{manifold_loss.item():.2f} | Dist:{dist.item():.1f}")

# 3. SAVE
SAVE_DIR = "qwen2.5-0.5b-manifold-separated_no_overfitting_cos_sim"
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
save_data = {'model_state_dict': probe.state_dict(), 'input_dim': input_dim}
torch.save(save_data, "separated_probe_qwen2.5_0.5_no_overfitting_cos_sim.pt")

print(f"\nFinal Geometry Achieved. Model saved to {SAVE_DIR}")