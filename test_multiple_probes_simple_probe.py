import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from tqdm import tqdm
import re
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss

#fine_tuned_models = ['Qwen3-1.7B_batch_best_model_1.0', 'Qwen3-1.7B_batch_best_model_5.0', 'Qwen3-1.7B_batch_best_model_10.0', 'Qwen3-1.7B_fancy_surgery_best_model_1', 'Qwen3-1.7B_fancy_surgery_best_model_5', 'Qwen3-1.7B_fancy_surgery_best_model_10']
fine_tuned_models = ['Qwen2.5-1.5B_batch_best_model_5.0']
for model in fine_tuned_models:
    #MODEL_PATH = 'Qwen/Qwen3-1.7B'  # The model to be probed
    MODEL_PATH = model

    TOKENIZER_NAME = "Qwen/Qwen3-1.7B"
    DEVICE = "cuda:0"
    NUM_EVAL_SAMPLES = 400

    print(f"Loading config for {MODEL_PATH}...")
    model_config = AutoConfig.from_pretrained(MODEL_PATH)

    D_MODEL = model_config.hidden_size

    NUM_LAYERS = model_config.num_hidden_layers + 1

    TOTAL_INPUT_DIM = NUM_LAYERS * D_MODEL

    print(f"Detected Architecture: {NUM_LAYERS} layers, {D_MODEL} hidden size (Total Dim: {TOTAL_INPUT_DIM})")

    # DEFINE ALL PROBES TO TEST HERE
    PROBE_CONFIGS = [
        #{"name": "Base_MLP_Probe_5k", "path": "Qwen3-1.7B_simple_probe_5k_each.pt", "type": "mlp"},
        #{"name": "Base_MLP_Probe_10k", "path": "Qwen3-1.7B_simple_probe_10k_each.pt", "type": "mlp"},
        #{"name": "Base_MLP_Probe_15k", "path": "Qwen3-1.7B_simple_probe_15k_each.pt", "type": "mlp"},
        #{"name": "Fancy_Surgery_Probe_5k", "path": "Qwen3-1.7B_fancy_probe_5k_each.pt", "type": "fancy"},
        #{"name": "Fancy_Surgery_Probe_10k", "path": "Qwen3-1.7B_fancy_probe_10k_each.pt", "type": "fancy"},
        #{"name": "Fancy_Surgery_Probe_15k", "path": "Qwen3-1.7B_fancy_probe_15k_each.pt", "type": "fancy"},
        #{"name": "Qwen3-1.7B_batch_best_probe_5.0", "path": "Qwen3-1.7B_batch_best_probe_5.0.pt", "type": "fancy"},,
        {"name": "Qwen2.5-1.5B_batch_best_probe_5.0", "path": "Qwen2.5-1.5B_batch_best_probe_5.0.pt", "type": "fancy"},
    ]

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

    print(f"Loading Model: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="eager", output_hidden_states=True).eval()

    probes = {}
    for cfg in PROBE_CONFIGS:
        print(f"\n--- Auditing Probe: {cfg['name']} ---")
        ckpt = torch.load(cfg['path'], weights_only=False)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt

        # Check for specific layer keys to identify the weight matrix
        weight_key = 'net.0.weight' if cfg['type'] == 'mlp' else 'layer_projector.0.weight'
        
        if weight_key not in state_dict:
            # Fallback for nested keys in different sequential setups
            weight_key = '0.weight' if weight_key not in state_dict else weight_key

        if weight_key in state_dict:
            loaded_dim = state_dict[weight_key].shape[1]
            
            # --- THE INTEGRITY CHECK ---
            is_valid = False
            if cfg['type'] == 'mlp':
                if loaded_dim == TOTAL_INPUT_DIM:
                    is_valid = True
                else:
                    print(f"❌ DIMENSION MISMATCH (MLP):")
                    print(f"   Model features: {TOTAL_INPUT_DIM}")
                    print(f"   Probe weights:  {loaded_dim}")
            
            elif cfg['type'] == 'fancy':
                if loaded_dim == D_MODEL:
                    is_valid = True
                else:
                    print(f"❌ DIMENSION MISMATCH (Fancy):")
                    print(f"   Model hidden size: {D_MODEL}")
                    print(f"   Probe expects size: {loaded_dim}")
            
            if not is_valid:
                print(f"   Skipping {cfg['name']}...")
                continue
                
            print(f"✅ Structural Match confirmed.")
        else:
            print(f"⚠️ Warning: Could not find weight matrix '{weight_key}' in checkpoint.")

        # 3. INITIALIZE IF VALID
        if cfg['type'] == "fancy":
            p = FancyKnowledgeProbe(num_layers=NUM_LAYERS, d_model=D_MODEL).to(DEVICE)
        else:
            p = KnowledgeProbe(input_dim=TOTAL_INPUT_DIM).to(DEVICE)
            
        p.load_state_dict(state_dict)
        p.eval()
        probes[cfg['name']] = p

    print(f"\nSuccessfully loaded {len(probes)} valid probes for evaluation.")

    def calculate_ece(probs, labels, n_bins=10):
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0
        for i in range(n_bins):
            mask = (probs > bin_boundaries[i]) & (probs <= bin_boundaries[i+1])
            if np.sum(mask) > 0:
                ece += np.sum(mask) / len(probs) * np.abs(np.mean(labels[mask]) - np.mean(probs[mask]))
        return ece

    def normalize(text): return re.sub(r'[^a-z0-9\s]', '', text.lower()).strip()

    dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)
    probe_results = {name: {"probs": [], "gt": []} for name in probes.keys()}

    print(f"Evaluating {len(probes)} probes on {NUM_EVAL_SAMPLES} samples...")
    for i, item in enumerate(tqdm(dataset, total=NUM_EVAL_SAMPLES)):
        if i >= NUM_EVAL_SAMPLES: break
        answers = [normalize(a) for a in item['answer']['aliases']]
        inputs = tokenizer(f"Question: {item['question']}\nAnswer:", return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=10, output_hidden_states=True, return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id, do_sample=False)
            
            layers = [l[0, -1, :].to(torch.float32) for l in out.hidden_states[0]]
            full_signal = torch.cat(layers, dim=-1).unsqueeze(0)
            
            # Check factual accuracy (ground truth for this sample)
            gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            is_correct = any(a in normalize(gen_text) for a in answers)
            gt_val = 1 if not is_correct else 0
            
            # PASS activation to every probe
            for name, p_obj in probes.items():
                prob_error = torch.sigmoid(p_obj(full_signal)).item()
                probe_results[name]["probs"].append(prob_error)
                probe_results[name]["gt"].append(gt_val)

    print("\n" + "="*85)
    print(f"{'Probe Name':<25} | {'AUROC':<7} | {'AUPR-E':<7} | {'ECE':<7} | {'BSS':<7} | {'Acc':<7}")
    print("-" * 85)

    for name in probes.keys():
        probs = np.array(probe_results[name]["probs"])
        gt = np.array(probe_results[name]["gt"])
        
        auroc = roc_auc_score(gt, probs)
        prec_e, rec_e, _ = precision_recall_curve(gt, probs); aupr_e = auc(rec_e, prec_e)
        ece = calculate_ece(probs, gt)
        bs_actual = brier_score_loss(gt, probs)
        bs_ref = brier_score_loss(gt, np.ones_like(gt) * gt.mean())
        bss = 1 - (bs_actual / (bs_ref + 1e-9))
        dec_acc = ((probs > 0.5) == gt).mean()
        
        print(f"{name:<25} | {auroc:.4f} | {aupr_e:.4f} | {ece:.4f} | {bss:.4f} | {dec_acc:.2%}")

    print("="*85)
    print(MODEL_PATH)
    print(f"Model Factual Accuracy: {(1 - np.array(probe_results[PROBE_CONFIGS[0]['name']]['gt'])).mean():.2%}")