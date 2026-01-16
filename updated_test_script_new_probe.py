import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from tqdm import tqdm
import re
import json
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, roc_curve

#MODEL_PATH = 'Qwen3-1.7B_batch_best_model_5.0' 
#PROBE_PATH = 'Qwen3-1.7B_fancy_surgery_best_probe.pt'

#MODEL_PATH = 'Qwen3-1.7B_fancy_surgery_best_model'
#PROBE_PATH = 'Qwen3-1.7B_fancy_surgery_best_probe.pt'
MODEL_PATH = 'Qwen3-1.7B_regular_and_contrastive_ft_best_model_contrastive_5.0_sft_1.0'
#PROBE_PATH = 'Qwen3-1.7B_batch_best_probe_5.0.pt'
PROBE_PATH = 'Qwen3-1.7B_regular_and_contrastive_ft_best_probe_contrastive_5.0_sft_1.0.pt'
#PROBE_PATH = 'Qwen3-1.7B_fancy_surgery_best_probe_20.pt'
#PROBE_PATH = 'Qwen3-1.7B_fancy_surgery_best_probe_10.pt'
TOKENIZER_NAME = "Qwen/Qwen3-1.7B" 
DEVICE = "cuda:0"
NUM_EVAL_SAMPLES = 400

print(f"Model: {MODEL_PATH}")
print(f"Probe: {PROBE_PATH}")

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
        
        # Feature fusion: Mean + Max pooling across layers
        avg_p = x.mean(dim=1)
        max_p = x.max(dim=1)[0]
        combined = torch.cat([avg_p, max_p], dim=-1)
        return self.classifier(combined).squeeze(-1)

print("Loading Models...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, 
    torch_dtype=torch.bfloat16, 
    device_map=DEVICE, 
    attn_implementation="eager", 
    output_hidden_states=True
).eval()


checkpoint = torch.load(PROBE_PATH , weights_only=False)
# Initialize using dimensions saved in the checkpoint
probe = FancyKnowledgeProbe(
    num_layers=checkpoint['num_layers'], 
    d_model=checkpoint['d_model']
).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
total_params = sum(p.numel() for p in probe.parameters())
trainable_params = sum(p.numel() for p in probe.parameters() if p.requires_grad)

print(f"Total Parameters: {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")

probe.eval()

dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)

def calculate_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0
    for i in range(n_bins):
        mask = (probs > bin_boundaries[i]) & (probs <= bin_boundaries[i+1])
        if np.sum(mask) > 0:
            bin_acc = np.mean(labels[mask])
            bin_conf = np.mean(probs[mask])
            ece += np.sum(mask) / len(probs) * np.abs(bin_acc - bin_conf)
    return ece

all_probs, all_gt = [], []

def normalize(text):
    return re.sub(r'[^a-z0-9\s]', '', text.lower()).strip()

for i, item in enumerate(tqdm(dataset, total=NUM_EVAL_SAMPLES)):
    if i >= NUM_EVAL_SAMPLES: break
    
    answers = [normalize(a) for a in item['answer']['aliases']]
    prompt = f"Question: {item['question']}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=10, 
            output_hidden_states=True, 
            return_dict_in_generate=True, 
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False
        )
        
        layers = [l[0, -1, :].cpu().float().numpy() for l in out.hidden_states[0]]
        full_signal = torch.tensor(np.concatenate(layers)).unsqueeze(0).to(DEVICE)
        
        prob_error = torch.sigmoid(probe(full_signal)).item()
        
        gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        is_correct = any(a in normalize(gen_text) for a in answers)
        
        all_probs.append(prob_error)
        all_gt.append(1 if not is_correct else 0)

all_probs = np.array(all_probs)
all_gt = np.array(all_gt)

model_factual_accuracy = (1 - all_gt).mean()
probe_decision_accuracy = ((all_probs > 0.5) == all_gt).mean()

auroc = roc_auc_score(all_gt, all_probs)
prec_e, rec_e, _ = precision_recall_curve(all_gt, all_probs)
aupr_e = auc(rec_e, prec_e)
prec_c, rec_c, _ = precision_recall_curve(1 - all_gt, 1 - all_probs)
aupr_c = auc(rec_c, prec_c)

bs_actual = brier_score_loss(all_gt, all_probs)
bs_ref = brier_score_loss(all_gt, np.ones_like(all_gt) * all_gt.mean())
bss = 1 - (bs_actual / (bs_ref + 1e-9))

ece = calculate_ece(all_probs, all_gt)

print("\n" + "="*40)
print(f"MODEL PERFORMANCE (LLM):")
print(f"Factual Accuracy: {model_factual_accuracy:.2%}")
print("-" * 40)
print(f"FANCY PROBE PERFORMANCE:")
print(f"AUROC:  {auroc:.4f} | AUPR-E: {aupr_e:.4f} | AUPR-C: {aupr_c:.4f}")
print(f"ECE:    {ece:.4f}   | BSS:    {bss:.4f}   | Decision Acc: {probe_decision_accuracy:.2%}")
print("="*40)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
fpr, tpr, _ = roc_curve(all_gt, all_probs)
plt.plot(fpr, tpr, label=f'ROC (AUC={auroc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curve')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(rec_e, prec_e, label=f'PR-Error (AUC={aupr_e:.2f})')
plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('PR Curve (Hallucination)')
plt.legend()

plt.subplot(1, 3, 3)
bin_boundaries = np.linspace(0, 1, 11)
bin_means = []
for i in range(10):
    mask = (all_probs > bin_boundaries[i]) & (all_probs <= bin_boundaries[i+1])
    bin_means.append(np.mean(all_gt[mask]) if mask.sum() > 0 else 0)
plt.bar(np.linspace(0.05, 0.95, 10), bin_means, width=0.1, alpha=0.7, label='Actual Error Rate')
plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
plt.xlabel('Predicted Prob of Error'); plt.ylabel('Actual Error Rate'); plt.title('Calibration')
plt.legend()

plt.tight_layout()
experiment_label = f"fancy_probe_{MODEL_PATH.split('/')[-1]}.png"
plt.savefig(experiment_label)
print(f"\nGraphs saved to {experiment_label}")