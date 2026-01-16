import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import re
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, roc_curve

# --- CONFIG ---
#MODEL_PATH = 'qwen-0.5b-manifold-separated_v2'
#MODEL_PATH = 'Qwen/Qwen2.5-1.5B'
#MODEL_PATH = 'Qwen/Qwen2.5-1.5B'
#MODEL_PATH = 'qwen-0.5b-manifold-separated_no_overfitting'
#MODEL_PATH = 'qwen3-1.7b-manifold-separated_no_overfitting_higher_lr'
MODEL_PATH = 'Qwen/Qwen2.5-1.5B'
#MODEL_PATH = 'qwen-3b-manifold-separated_v3_no_overfitting'
#PROBE_PATH = "separated_probe_3_v2.pt"
#PROBE_PATH = 'separated_probe_qwen3_1.7_no_overfitting_higher_lr.pt' #cos sim probe
#PROBE_PATH = 'qwen_3_1.7B_base_probe.pt'
PROBE_PATH = 'qwen_3_1.7B_base_probe.pt'
#TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B"
#TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
DEVICE = "cuda:0"
NUM_EVAL_SAMPLES = 400
print(MODEL_PATH)
print(PROBE_PATH)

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

# 2. LOAD DATA
print("Loading Models...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="eager", output_hidden_states=True).eval()

checkpoint = torch.load(PROBE_PATH)
input_dim = checkpoint['input_dim']
probe = KnowledgeProbe(input_dim).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()

dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)

# 3. EVALUATION METRICS HELPERS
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

# 4. LOOP
all_probs, all_gt = [], []

for i, item in enumerate(tqdm(dataset, total=NUM_EVAL_SAMPLES)):
    if i >= NUM_EVAL_SAMPLES: break
    answers = [re.sub(r'[^a-z0-9\s]', '', a.lower()).strip() for a in item['answer']['aliases']]
    prompt = f"Question: {item['question']}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=10, output_hidden_states=True, return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id)
        layers = [l[0, -1, :].cpu().float().numpy() for l in out.hidden_states[0]]
        full_signal = torch.tensor(np.concatenate(layers)).unsqueeze(0).to(DEVICE)
        prob_error = torch.sigmoid(probe(full_signal)).item()
        
        gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        is_correct = any(a in re.sub(r'[^a-z0-9\s]', '', gen_text.lower()) for a in answers)
        
        all_probs.append(prob_error)
        all_gt.append(1 if not is_correct else 0) # 1=Error, 0=Correct

all_probs = np.array(all_probs)
all_gt = np.array(all_gt)


model_factual_accuracy = (1 - all_gt).mean()
probe_decision_accuracy = ((all_probs > 0.5) == all_gt).mean()

# --- ADVANCED METRICS ---
auroc = roc_auc_score(all_gt, all_probs)
prec_e, rec_e, _ = precision_recall_curve(all_gt, all_probs)
aupr_e = auc(rec_e, prec_e)
prec_c, rec_c, _ = precision_recall_curve(1 - all_gt, 1 - all_probs)
aupr_c = auc(rec_c, prec_c)

brier_actual = brier_score_loss(all_gt, all_probs)
brier_ref = brier_score_loss(all_gt, np.ones_like(all_gt) * np.mean(all_gt))
bss = 1 - (brier_actual / brier_ref)

ece = calculate_ece(all_probs, all_gt)

print("\n" + "="*40)
print(f"MODEL PERFORMANCE (LLM):")
print(f"Factual Accuracy: {model_factual_accuracy:.2%}")
print("-" * 40)
print(f"PROBE PERFORMANCE (Gnosis):")
print(f"AUROC:  {auroc:.4f} | AUPR-E: {aupr_e:.4f} | AUPR-C: {aupr_c:.4f}")
print(f"ECE:    {ece:.4f}   | BSS:    {bss:.4f}   | Decision Acc: {probe_decision_accuracy:.2%}")
print("="*40)

# --- VISUALIZATION ---
plt.figure(figsize=(15, 5))

# Plot ROC
plt.subplot(1, 3, 1)
fpr, tpr, _ = roc_curve(all_gt, all_probs)
plt.plot(fpr, tpr, label=f'ROC (AUC={auroc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.title('ROC Curve')
plt.legend()

# Plot PR-Error
plt.subplot(1, 3, 2)
plt.plot(rec_e, prec_e, label=f'PR-Error (AUC={aupr_e:.2f})')
plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('PR Curve (Error Class)')
plt.legend()

# Plot Reliability Diagram (Calibration)
plt.subplot(1, 3, 3)
bin_boundaries = np.linspace(0, 1, 11)
bin_means = []
for i in range(10):
    mask = (all_probs > bin_boundaries[i]) & (all_probs <= bin_boundaries[i+1])
    bin_means.append(np.mean(all_gt[mask]) if mask.sum() > 0 else 0)
plt.bar(np.linspace(0.05, 0.95, 10), bin_means, width=0.1, alpha=0.7, label='Actual Error Rate')
plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
plt.xlabel('Predicted Probability of Error'); plt.ylabel('Actual Error Rate'); plt.title('Reliability Diagram')
plt.legend()

plt.tight_layout()
experiment_name = "gnosis_performance_base_0.5_cos_sim_probe_fine_tuned_model.png"
print(experiment_name)
plt.savefig(experiment_name)
print("\nGraphs saved to " + experiment_name)