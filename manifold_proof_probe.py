import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from tqdm import tqdm
import re
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.decomposition import PCA

BASE_MODEL_NAME = "Qwen/Qwen2.5-1.5B"
BASE_PROBE_PATH = "Qwen2.5-1.5B_fancy_probe_10k_each.pt"

SURGERY_MODEL_PATH = "Qwen2.5-1.5B_batch_best_model_5.0" 
SURGERY_PROBE_PATH = "Qwen2.5-1.5B_batch_best_probe_5.0.pt"

DEVICE = "cuda:0"
NUM_SAMPLES = 20

# --- 1. PROBE ARCHITECTURE ---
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

    def forward_features(self, x):
        """Extract the 1024-dim bottleneck features."""
        B = x.shape[0]
        x = x.view(B, self.num_layers, self.d_model)
        x = self.layer_projector(x) 

        return x.flatten(start_dim=1) 

# --- 2. DATA EXTRACTION ---
def get_probe_latent_data(model_path, probe_path, num_samples=400):
    print(f"Extracting Probe Latents for {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map=DEVICE,
        attn_implementation="eager", output_hidden_states=True
    ).eval()
    
    ckpt = torch.load(probe_path, weights_only=False)
    probe = FancyKnowledgeProbe(num_layers=ckpt['num_layers'], d_model=ckpt['d_model']).to(DEVICE)
    probe.load_state_dict(ckpt['model_state_dict'])
    probe.eval()
    
    dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)
    X_probe, Y = [], []
    counts = {0: 0, 1: 0} 
    limit = num_samples // 2

    for item in tqdm(dataset):
        if counts[0] >= limit and counts[1] >= limit: break
        prompt = f"Question: {item['question']}\nAnswer:"
        ans_list = [re.sub(r'[^a-z0-9]', '', a.lower()) for a in item['answer']['aliases']]
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=5, output_hidden_states=True, return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id)
            gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).lower()
            is_correct = any(a in re.sub(r'[^a-z0-9]', '', gen_text) for a in ans_list)
            label = 0 if is_correct else 1
            
            if counts[label] < limit:
                # 1. Get LLM hidden states [1, Layers * Dim]
                layers = [l[0, -1, :].to(torch.float32) for l in out.hidden_states[0]]
                h_llm = torch.cat(layers, dim=-1).unsqueeze(0)
                
                z_probe = probe.forward_features(h_llm) 
                X_probe.append(z_probe.squeeze().cpu().numpy())
                Y.append(label)
                counts[label] += 1
                
    del model, probe
    torch.cuda.empty_cache()
    return np.array(X_probe), np.array(Y)

COLOR_BLUE = "#1F618D"   
COLOR_RED  = "#B03A2E"   
COLOR_BG   = "#F4F6F7"   
COLOR_GRID = "white"     
COLOR_TEXT = "#283747"   

def create_joint_manifold_plot(ax_scatter, ax_x, ax_y, X_2d, Y, title):
    colors = {0: COLOR_BLUE, 1: COLOR_RED}
    labels = {0: 'Correct (Known)', 1: 'Incorrect (Hallucination)'}

    # Style the scatter axis
    ax_scatter.set_facecolor(COLOR_BG)
    ax_scatter.grid(True, color=COLOR_GRID, linestyle='-', linewidth=1.2, zorder=0)
    
    # 1. Plot Scatter Points
    for label in [0, 1]:
        mask = (Y == label)
        ax_scatter.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                           c=colors[label], label=labels[label], 
                           alpha=0.4, s=25, zorder=3, edgecolors='none')
        
        # 2. Add Manifold Contours (KDE)
        sns.kdeplot(x=X_2d[mask, 0], y=X_2d[mask, 1], ax=ax_scatter, 
                    color=colors[label], levels=5, alpha=0.6, zorder=4, linewidths=1.5)

    # 3. Top Density Plot (X-axis)
    for label in [0, 1]:
        sns.kdeplot(x=X_2d[Y==label, 0], ax=ax_x, color=colors[label], 
                    fill=True, alpha=0.2, linewidth=2)
    ax_x.set_axis_off()

    # 4. Right Density Plot (Y-axis)
    for label in [0, 1]:
        sns.kdeplot(y=X_2d[Y==label, 1], ax=ax_y, color=colors[label], 
                    fill=True, alpha=0.2, linewidth=2)
    ax_y.set_axis_off()

    # Titles and Labels (Only set title if provided)
    if title:
        ax_scatter.set_title(title, fontsize=16, fontweight='bold', pad=20, color=COLOR_TEXT)
    
    ax_scatter.set_xlabel("PC 1", fontsize=11, fontweight='500', color=COLOR_TEXT)
    ax_scatter.set_ylabel("PC 2", fontsize=11, fontweight='500', color=COLOR_TEXT)
    
    # Clean up spines
    for spine in ax_scatter.spines.values():
        spine.set_visible(False)

def plot_probe_separation(X_base, Y_base, X_surgery, Y_surgery):
    print("Projecting Probe Latents via PCA...")
    pca = PCA(n_components=2)
    X_surg_2d = pca.fit_transform(X_surgery)
    X_base_2d = pca.transform(X_base)

    plt.rcParams["font.family"] = "sans-serif"
    fig = plt.figure(figsize=(20, 10), dpi=300)
    
    # Main columns for the two models
    outer_gs = gridspec.GridSpec(1, 2, wspace=0.25)

    # --- Base Subplot (CHANGED TO 3 ROWS) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=outer_gs[0], 
                                            width_ratios=[4, 1], 
                                            height_ratios=[1, 4, 0.6], # Added row for caption
                                            wspace=0.02, hspace=0.05)
    
    create_joint_manifold_plot(fig.add_subplot(gs_b[1, 0]), 
                               fig.add_subplot(gs_b[0, 0]), 
                               fig.add_subplot(gs_b[1, 1]), 
                               X_base_2d, Y_base, "")

    # Caption (a) in the newly created 3rd row
    ax_label_b = fig.add_subplot(gs_b[2, 0])
    ax_label_b.text(0.5, 0.2, "(a) Base Model/Probe", transform=ax_label_b.transAxes,
                    ha='center', va='center', fontsize=18, fontweight='bold', color=COLOR_TEXT)
    ax_label_b.axis('off')

    # --- Surgery Subplot (CHANGED TO 3 ROWS) ---
    gs_s = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=outer_gs[1], 
                                            width_ratios=[4, 1], 
                                            height_ratios=[1, 4, 0.6], # Added row for caption
                                            wspace=0.02, hspace=0.05)
    
    ax_surg_main = fig.add_subplot(gs_s[1, 0])
    create_joint_manifold_plot(ax_surg_main, 
                               fig.add_subplot(gs_s[0, 0]), 
                               fig.add_subplot(gs_s[1, 1]), 
                               X_surg_2d, Y_surgery, "")

    # Caption (b) in the newly created 3rd row
    ax_label_s = fig.add_subplot(gs_s[2, 0])
    ax_label_s.text(0.5, 0.2, "(b) Fine-Tuned Model/Probe", transform=ax_label_s.transAxes,
                    ha='center', va='center', fontsize=18, fontweight='bold', color=COLOR_TEXT)
    ax_label_s.axis('off')
    
    # Unified legend at the bottom
    handles, labels = ax_surg_main.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=True, 
               fontsize=14, facecolor='white', framealpha=1, edgecolor='#EBEDEF', 
               bbox_to_anchor=(0.5, 0.05))

    # Adjust layout to make room for captions and legend
    plt.subplots_adjust(bottom=0.15)
    plt.savefig("probe_latent_manifold_final.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("Styled manifold separation plot saved.")

# --- EXECUTION ---
zb, yb = get_probe_latent_data(BASE_MODEL_NAME, BASE_PROBE_PATH, num_samples=NUM_SAMPLES)
zs, ys = get_probe_latent_data(SURGERY_MODEL_PATH, SURGERY_PROBE_PATH, num_samples=NUM_SAMPLES)
plot_probe_separation(zb, yb, zs, ys)