import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from torch.optim import AdamW
from datasets import load_dataset
from tqdm import tqdm
import re
import json
import random
import wandb
import numpy as np
import matplotlib.pyplot as plt
import copy
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss

'''
MODEL_NAME = "Qwen/Qwen3-1.7B"
PROBE_PATH = "Qwen3-1.7B_fancy_probe_10k_each.pt" 
TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
JSON_DATA_PATH = "Qwen3-1.7B_scored_dataset_50000_questions.json"
'''

'''
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
PROBE_PATH = "Qwen2.5-0.5B_fancy_probe_10k_each.pt" 
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B"
JSON_DATA_PATH = "Qwen2.5-0.5B_scored_dataset_50000_questions.json"
'''

'''
MODEL_NAME = "Qwen/Qwen2.5-1.5B"
PROBE_PATH = "Qwen2.5-1.5B_fancy_probe_10k_each.pt" 
TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B"
JSON_DATA_PATH = "Qwen2.5-1.5B_scored_dataset_50000_questions.json"
'''

MODEL_NAME = "Qwen/Qwen2.5-3B"
PROBE_PATH = "Qwen2.5-3B_fancy_probe_10k_each.pt" 
TOKENIZER_NAME = "Qwen/Qwen2.5-3B"
JSON_DATA_PATH = "Qwen2.5-3B_scored_dataset_50000_questions.json"



DEVICE = "cuda:1"
BATCH_SIZE = 4      
LAMBDA_MANIFOLD = 1000.0 
LR_MODEL = 5e-7 
LR_PROBE = 1e-5 
NUM_STEPS = 1000   
EVAL_EVERY = 200  
NUM_VAL_SAMPLES = 400 
EPOCHS = 10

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

def run_validation(model, probe, tokenizer, val_samples, step):
    model.eval(); probe.eval()
    all_probs, all_gt = [], []
    def normalize(text): return re.sub(r'[^a-z0-9\s]', '', text.lower()).strip()

    print(f"\nEvaluating at Step {step}...")
    for item in tqdm(val_samples, desc="Val Progress"):
        answers = [normalize(a) for a in item['answer']['aliases']]
        inputs = tokenizer(f"Question: {item['question']}\nAnswer:", return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=10, output_hidden_states=True, return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id, use_cache=True)
            layers = [l[0, -1, :] for l in out.hidden_states[0]]
            full_signal = torch.cat(layers, dim=-1).unsqueeze(0).to(torch.float32)
            prob_error = torch.sigmoid(probe(full_signal)).item()
            gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            is_correct = any(a in normalize(gen_text) for a in answers)
            all_probs.append(prob_error); all_gt.append(1 if not is_correct else 0)

    all_probs, all_gt = np.array(all_probs), np.array(all_gt)
    auroc = roc_auc_score(all_gt, all_probs)
    factual_acc = (1 - all_gt).mean()
    decision_acc = ((all_probs > 0.5) == all_gt).mean()
    bs_actual = brier_score_loss(all_gt, all_probs)
    bs_ref = brier_score_loss(all_gt, np.ones_like(all_gt) * all_gt.mean())
    bss = 1 - (bs_actual / (bs_ref + 1e-9))
    gnosis_score = (factual_acc + auroc) / 2.0

    wandb.log({"val/factual_acc": factual_acc, "val/auroc": auroc, "val/bss": bss, "val/decision_acc": decision_acc, "val/composite_value_score": gnosis_score}, step=step)
    print(f"Step {step} | Acc: {factual_acc:.1%} | AUROC: {auroc:.3f} | BSS: {bss:.3f}")
    model.train(); probe.train()
    return {"composite_value_score": gnosis_score, "factual_acc": factual_acc, "auroc": auroc}

# --- 3. MAIN SETUP ---
project_name ="Manifold-Surgery-Batch_" + MODEL_NAME.split('/')[-1]
wandb.init(project=project_name, name=f"Batch-Surgery-{MODEL_NAME.split('/')[-1]}")
wandb.save(__file__)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="eager", output_hidden_states=True).train()

checkpoint = torch.load(PROBE_PATH)
num_layers = checkpoint['num_layers']
d_model = checkpoint['d_model']
probe = FancyKnowledgeProbe(num_layers=num_layers, d_model=d_model).to(DEVICE).train()
probe.load_state_dict(checkpoint['model_state_dict'])

optimizer = AdamW([{'params': model.parameters(), 'lr': LR_MODEL}, {'params': probe.parameters(), 'lr': LR_PROBE}])

with open(JSON_DATA_PATH, "r") as f:
    raw_data = json.load(f)
c_pool = [d['question'] for d in raw_data if d['is_correct']]
i_pool = [d['question'] for d in raw_data if not d['is_correct']]
random.shuffle(c_pool); random.shuffle(i_pool)

print(f"Pre-loading validation samples...")
val_ds_stream = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)
val_samples = [item for i, item in enumerate(val_ds_stream) if i < NUM_VAL_SAMPLES]

# --- 4. BATCH EXTRACTION HELPER ---
def get_batch_h(questions):
    prompts = [f"Question: {q}\nAnswer:" for q in questions]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(DEVICE)
    out = model(**inputs, output_hidden_states=True)
    
    # Use attention mask to find the index of the last token for EACH sequence in batch
    # (Since different questions have different lengths)
    last_token_indices = inputs.attention_mask.sum(dim=1) - 1
    
    # Extract all layers for those specific indices
    batch_h = []
    for lyr in out.hidden_states:
        # lyr is [Batch, Seq, Dim]
        # select [batch_idx, last_token_idx, :]
        last_step_activations = lyr[torch.arange(lyr.size(0)), last_token_indices, :]
        batch_h.append(last_step_activations.to(torch.float32))
    
    # Concat layers: [Batch, Layers * Dim]
    return torch.cat(batch_h, dim=-1)

# --- 5. TRAINING LOOP ---
BEST_VALUE_SCORE = -1.0
pbar = tqdm(range(NUM_STEPS * EPOCHS))

for step in pbar:

    if step % EVAL_EVERY == 0:
        metrics = run_validation(model, probe, tokenizer, val_samples, step)
        if metrics["composite_value_score"] > BEST_VALUE_SCORE:
            BEST_VALUE_SCORE = metrics["composite_value_score"]
            model.save_pretrained(f"{MODEL_NAME.split('/')[-1]}_batch_best_model_" + str(LAMBDA_MANIFOLD))
            torch.save({
                'model_state_dict': probe.state_dict(), 
                'num_layers': num_layers,
                'd_model': d_model,
                'score': BEST_VALUE_SCORE
            }, f"{MODEL_NAME.split('/')[-1]}_batch_best_probe_" + str(LAMBDA_MANIFOLD) + ".pt")
            print(f"!!! New Best Score: {BEST_VALUE_SCORE:.4f}")
        
        torch.cuda.empty_cache()

    # A. Sample Batches
    q_c_batch = [random.choice(c_pool) for _ in range(BATCH_SIZE)]
    q_i_batch = [random.choice(i_pool) for _ in range(BATCH_SIZE)]
    
    # B. Forward Pass (Faster because it's batched)
    h_c = get_batch_h(q_c_batch) # [B, Total_Dim]
    h_i = get_batch_h(q_i_batch) # [B, Total_Dim]
    
    # C. Loss Calculation
    logits_c, logits_i = probe(h_c), probe(h_i)
    p_loss = F.binary_cross_entropy_with_logits(logits_c, torch.zeros_like(logits_c)) + \
             F.binary_cross_entropy_with_logits(logits_i, torch.ones_like(logits_i))
    
    cosine_sim = F.cosine_similarity(h_c, h_i, dim=-1)
    manifold_loss = cosine_sim.mean()
    total_loss = p_loss + (LAMBDA_MANIFOLD * manifold_loss)
    #total_loss = (LAMBDA_MANIFOLD * manifold_loss)
    
    optimizer.zero_grad(); total_loss.backward(); optimizer.step()
    
    wandb.log({
        "train/total_loss": total_loss.item(),
        "train/p_loss": p_loss.item(),
        "train/manifold_loss": manifold_loss.item(),
        "train/cosine_sim": manifold_loss.item()
    }, step=step)
    
        

wandb.finish()