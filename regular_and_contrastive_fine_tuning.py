import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from torch.optim import AdamW
import re
import random
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss
import json
import random
from tqdm import tqdm
import wandb
import re
import numpy as np

# --- CONFIG ---
MODEL_NAME = "Qwen/Qwen3-1.7B"
PROBE_PATH = "Qwen3-1.7B_fancy_probe_10k_each.pt"
JSON_DATA_PATH = "Qwen3-1.7B_scored_dataset_50000_questions.json"
DEVICE = "cuda:1"

LR_MODEL = 5e-7 
LR_PROBE = 1e-5
LAMBDA_MANIFOLD = 1.0 
LAMBDA_SFT = 5.0     
NUM_STEPS = 2000
EVAL_EVERY = 200
NUM_VAL_SAMPLES = 400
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
        x = x.view(B, self.num_layers, self.d_model)
        x = self.layer_projector(x) 
        x = self.transformer(x) 
        
        avg_p = x.mean(dim=1)
        max_p = x.max(dim=1)[0]
        combined = torch.cat([avg_p, max_p], dim=-1)
        return self.classifier(combined).squeeze(-1)

def run_validation(model, probe, tokenizer, val_samples, step):
    model.eval()
    probe.eval()
    
    all_probs, all_gt = [], []
    def normalize(text): return re.sub(r'[^a-z0-9\s]', '', text.lower()).strip()

    print(f"\nEvaluating at Step {step}...")
    # Iterate through the pre-loaded list, not a stream
    for item in tqdm(val_samples, desc="Val Progress"):
        answers = [normalize(a) for a in item['answer']['aliases']]
        prompt = f"Question: {item['question']}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            # generate is much faster if we specify use_cache
            out = model.generate(**inputs, max_new_tokens=10, output_hidden_states=True, 
                                 return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id,
                                 use_cache=True)
            
            # MRI Slice
            layers = [l[0, -1, :] for l in out.hidden_states[0]]
            full_signal = torch.cat(layers, dim=-1).unsqueeze(0).to(torch.float32)
            
            prob_error = torch.sigmoid(probe(full_signal)).item()
            
            gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            is_correct = any(a in normalize(gen_text) for a in answers)
            
            all_probs.append(prob_error)
            all_gt.append(1 if not is_correct else 0)

    all_probs, all_gt = np.array(all_probs), np.array(all_gt)
    
    # Calculate Metrics
    auroc = roc_auc_score(all_gt, all_probs)
    factual_acc = (1 - all_gt).mean()
    decision_acc = ((all_probs > 0.5) == all_gt).mean()
    
    bs_actual = brier_score_loss(all_gt, all_probs)
    bs_ref = brier_score_loss(all_gt, np.ones_like(all_gt) * all_gt.mean())
    bss = 1 - (bs_actual / (bs_ref + 1e-9))

    composite_value_score = (factual_acc + auroc) / 2.0

    wandb.log({
        "val/factual_acc": factual_acc,
        "val/auroc": auroc,
        "val/bss": bss,
        "val/decision_acc": decision_acc,
        "val/composite_value_score": composite_value_score
    }, step=step)

    print(f"Step {step} | Acc: {factual_acc:.1%} | AUROC: {auroc:.3f} | BSS: {bss:.3f}")
    model.train(); probe.train()
    return {"composite_value_score": composite_value_score, "factual_acc": factual_acc, "auroc": auroc}

wandb.init(project="Manifold-Surgery-Hybrid", name="Corrective-SFT-Surgery")
wandb.save(__file__)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="eager", output_hidden_states=True).train()

checkpoint = torch.load(PROBE_PATH)
num_layers = checkpoint['num_layers']
d_model = checkpoint['d_model']
probe = FancyKnowledgeProbe(num_layers=checkpoint['num_layers'], d_model=checkpoint['d_model']).to(DEVICE).train()
probe.load_state_dict(checkpoint['model_state_dict'])

optimizer = AdamW([{'params': model.parameters(), 'lr': LR_MODEL}, {'params': probe.parameters(), 'lr': LR_PROBE}])

with open(JSON_DATA_PATH, "r") as f:
    data = json.load(f)

# Filters for 5k/5k sets
c_pool = [d for d in data if d['is_correct']][:5000]
i_pool = [d for d in data if not d['is_correct']][:5000]
print(f"Pools loaded: Correct={len(c_pool)}, Incorrect={len(i_pool)}")

print(f"Pre-loading {NUM_VAL_SAMPLES} validation samples into RAM...")
val_ds_stream = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)
val_samples = []
for i, item in enumerate(val_ds_stream):
    if i >= NUM_VAL_SAMPLES: break
    val_samples.append(item)
print("Validation data ready.")


BEST_VALUE_SCORE = -1.0
pbar = tqdm(range(NUM_STEPS))

for step in pbar:
    item_c = c_pool[step % len(c_pool)]
    item_i = i_pool[step % len(i_pool)]
    
    # --- A. PREPARE INPUTS ---
    # Correct Sample (Question Only for latent extraction)
    prompt_c = f"Question: {item_c['question']}\nAnswer:"
    in_c = tokenizer(prompt_c, return_tensors="pt").to(DEVICE)
    
    # Incorrect Sample (Question + Ground Truth Answer for SFT)
    # We take the first alias as the target answer
    gt_answer = item_i['answer_list'][0]
    prompt_i_only = f"Question: {item_i['question']}\nAnswer:"
    full_text_i = prompt_i_only + f" {gt_answer}"
    
    in_i_full = tokenizer(full_text_i, return_tensors="pt").to(DEVICE)
    
    out_c = model(**in_c, output_hidden_states=True)
    h_c = torch.cat([lyr for lyr in out_c.hidden_states], dim=-1)[0, -1, :].unsqueeze(0).to(torch.float32)
    
    # Forward Incorrect (Full sequence)
    out_i = model(**in_i_full, output_hidden_states=True)
    
    # 1. SFT Loss Logic (Only on the Incorrect sample's answer tokens)
    # Find where the prompt ends to mask it out
    prompt_ids = tokenizer(prompt_i_only, return_tensors="pt").input_ids.to(DEVICE)
    prompt_len = prompt_ids.shape[1]
    
    logits_i_full = out_i.logits[:, :-1, :]
    labels_i = in_i_full.input_ids[:, 1:].clone()
    labels_i[:, :prompt_len-1] = -100 
    
    sft_loss = F.cross_entropy(logits_i_full.reshape(-1, logits_i_full.size(-1)), labels_i.reshape(-1))

    h_i = torch.cat([lyr for lyr in out_i.hidden_states], dim=-1)[0, prompt_len-1, :].unsqueeze(0).to(torch.float32)

    # --- C. PROBE & MANIFOLD LOSS ---
    # Probe Calibration (Detach so model only learns from Geometry/SFT)
    logits_p_c = probe(h_c)
    logits_p_i = probe(h_i)
    p_loss = F.binary_cross_entropy_with_logits(logits_p_c, torch.zeros_like(logits_p_c)) + \
             F.binary_cross_entropy_with_logits(logits_p_i, torch.ones_like(logits_p_i))
    
    # Geometric Repulsion
    cosine_sim = F.cosine_similarity(h_c, h_i, dim=-1).mean()
    
    # --- D. TOTAL OPTIMIZATION ---
    # Combining Intelligence (SFT), Calibration (Probe), and Geometry (Manifold)
    total_loss = (LAMBDA_SFT * sft_loss) + p_loss + (LAMBDA_MANIFOLD * cosine_sim)
    #total_loss = (LAMBDA_SFT * sft_loss)  + (LAMBDA_MANIFOLD * cosine_sim)

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    
    wandb.log({
            "train/total_loss": total_loss.item(),
            "train/sft_loss": sft_loss.item(),
            "train/p_loss": p_loss.item(),
            "train/cosine_sim": cosine_sim.item()
        }, step=step)

    if step > 0 and step % EVAL_EVERY == 0:
        metrics = run_validation(model, probe, tokenizer, val_samples, step)

        if metrics["composite_value_score"] > BEST_VALUE_SCORE:
            BEST_VALUE_SCORE = metrics["composite_value_score"]
            model.save_pretrained(f"{MODEL_NAME.split('/')[-1]}_regular_and_contrastive_ft_best_model_contrastive_{LAMBDA_MANIFOLD}_sft_{LAMBDA_SFT}")
            
            save_data = {
                'model_state_dict': probe.state_dict(), 
                'num_layers': num_layers,
                'd_model': d_model,
                'score': BEST_VALUE_SCORE
            }
            
            torch.save(save_data, f"{MODEL_NAME.split('/')[-1]}_regular_and_contrastive_ft_best_probe_contrastive_{LAMBDA_MANIFOLD}_sft_{LAMBDA_SFT}.pt")
            print(f"!!! New Best Score: {BEST_VALUE_SCORE:.4f}")
        torch.cuda.empty_cache()
wandb.finish()