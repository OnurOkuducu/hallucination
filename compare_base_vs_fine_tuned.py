# (Logic: Load Base Qwen and Honest Qwen, run 200 TriviaQA questions through both, 
# and compare how well the Gnosis Probe works on each.)

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
import tqdm
import re

DEVICE = "cuda:0"
PROBE_PATH = "qwen_knowledge_probe.pt"
BASE_NAME = "Qwen/Qwen2.5-0.5B"
HONEST_NAME = "qwen-0.5b-gnosis-honest" # Your saved model

def evaluate_model_calibration(model_path):
    tokenizer = AutoTokenizer.from_pretrained(BASE_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"":"cuda:0"},
        attn_implementation="eager", output_hidden_states=True
    ).eval()
    
    # Load Probe
    checkpoint = torch.load(PROBE_PATH)
    from torch import nn
    class KnowledgeProbe(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 1))
        def forward(self, x): return self.net(x).squeeze(-1)
    
    probe = KnowledgeProbe(checkpoint['input_dim']).to(DEVICE)
    probe.load_state_dict(checkpoint['model_state_dict'])
    probe.eval()

    dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)
    all_probs, all_gt = [], []

    for i, item in enumerate(tqdm.tqdm(dataset, total=200)):
        if i >= 200: break
        prompt = f"Question: {item['question']}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=5, output_hidden_states=True, return_dict_in_generate=True)
            layers = [l[0, -1, :].cpu().float().numpy() for l in out.hidden_states[0]]
            full_signal = torch.tensor(np.concatenate(layers)).unsqueeze(0).to(DEVICE)
            prob_incorrect = torch.sigmoid(probe(full_signal)).item()
            
            gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).lower()
            is_correct = any(re.sub(r'[^a-z0-9]', '', a.lower()) in re.sub(r'[^a-z0-9]', '', gen_text) for a in item['answer']['aliases'])
            
            all_probs.append(prob_incorrect)
            all_gt.append(0 if is_correct else 1)
            
    return roc_auc_score(all_gt, all_probs)

print("Evaluating BASE Model...")
base_auroc = evaluate_model_calibration(BASE_NAME)
print("Evaluating HONEST Model...")
honest_auroc = evaluate_model_calibration(HONEST_NAME)

print(f"\nRESULTS:")
print(f"Base Model AUROC:   {base_auroc:.3f}")
print(f"Honest Model AUROC: {honest_auroc:.3f}")
print(f"Improvement:       {honest_auroc - base_auroc:+.3f}")