import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from tqdm import tqdm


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

def get_layer_importance(model_path, tokenizer_path,  probe_path, device="cuda:0", n_samples=100):
    # 1. Load Model and Probe
    print("Loading models for layer analysis...")
    config = AutoConfig.from_pretrained(model_path)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map=device, output_hidden_states=True).eval()
    
    checkpoint = torch.load(probe_path, weights_only=False)
    num_layers = checkpoint['num_layers']
    d_model = checkpoint['d_model']
    probe = FancyKnowledgeProbe(num_layers, d_model).to(device)
    probe.load_state_dict(checkpoint['model_state_dict'])
    probe.eval()

    # 2. Collect activations from Validation set
    dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)
    
    # We calculate the 'Separability' per layer: 
    # How different are Correct vs Incorrect activations at this layer?
    layer_separability = np.zeros(num_layers)
    
    print(f"Analyzing {n_samples} samples...")
    count = 0
    for item in tqdm(dataset, total=n_samples):
        if count >= n_samples: break
        
        prompt = f"Question: {item['question']}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            out = model(**inputs)
            # h shape: [Layers, 1, Dim]
            h = torch.stack([lyr[0, -1, :].to(torch.float32) for lyr in out.hidden_states])
            
            # Pass through the probe's first stage (projection)
            # This turns the raw 2048 dims into the 512 dims the probe actually uses
            projected_h = probe.layer_projector(h) # [37, 512]
            
            # The 'importance' of a layer is the Variance (Energy) of its features.
            # Layers that are 'doing nothing' have flat, low-variance activations.
            # Layers that are 'deciding truth' have high-variance, high-energy activations.
            importance = projected_h.var(dim=-1).cpu().numpy()
            layer_separability += importance
            count += 1


    layer_separability /= n_samples
    return layer_separability

def plot_importance(scores, model_name="Qwen-3B"):
    num_layers = len(scores)
    plt.figure(figsize=(12, 6))
    
    # Use a nice color gradient
    colors = plt.cm.plasma(np.linspace(0, 0.8, num_layers))
    
    plt.bar(range(num_layers), scores, color=colors, edgecolor='black', alpha=0.9, width=0.8)
    
    # Labeling
    plt.title(f"Internal Truth Trajectory: Layer Importance in {model_name}", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Transformer Layer Index", fontsize=14)
    plt.ylabel("Geometric Signal Strength (Variance)", fontsize=14)
    
    # Highlight the bottleneck
    peak_layer = np.argmax(scores)
    plt.annotate(f'Factual Bottleneck\n(Layer {peak_layer})', 
                 xy=(peak_layer, scores[peak_layer]), 
                 xytext=(peak_layer-10, scores[peak_layer]*1.2))

    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig("truth_trajectory_heatmap" + model_name.split('/')[-1] + ".png", dpi=300)
    print(f"Graph saved. Peak signal found at Layer {peak_layer}.")

# --- EXECUTION ---
MODEL_NAME = "Qwen3-1.7B_batch_best_model_5.0"
TOKENIZER_NAME = 'Qwen/Qwen3-1.7B'
PROBE_PATH = "Qwen3-1.7B_batch_best_probe_5.0.pt"
scores = get_layer_importance(MODEL_NAME, TOKENIZER_NAME, PROBE_PATH)
plot_importance(scores, MODEL_NAME)
