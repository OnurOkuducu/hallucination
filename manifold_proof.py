import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import re

# --- CONFIG ---
#BASE_MODEL_NAME = "Qwen/Qwen3-1.7B"
#SURGERY_MODEL_PATH = "qwen3-1.7b-manifold-separated_no_overfitting_higher_lr" 
BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B"
SURGERY_MODEL_PATH = "qwen2.5-0.5b-manifold-separated_no_overfitting_cos_sim"

DEVICE = "cuda:0"
NUM_SAMPLES = 100 # Increased for better density curves

# 1. HELPER: EXTRACT ACTIVATIONS (Remains same, but with validation split)
def get_manifold_data(model_path, num_samples=400):
    print(f"Extracting activations from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map=DEVICE,
        attn_implementation="eager", output_hidden_states=True
    ).eval()
    
    # Using Validation set as per your requirement for scientific rigor
    dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)
    
    X, Y = [], []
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
                layers = [l[0, -1, :].cpu().float().numpy() for l in out.hidden_states[0]]
                X.append(np.concatenate(layers))
                Y.append(label)
                counts[label] += 1
                
    del model
    torch.cuda.empty_cache()
    return np.array(X), np.array(Y)

# 2. ADVANCED PLOTTING FUNCTION (Corrected Typo)
def create_joint_manifold_plot(ax_scatter, ax_x, ax_y, X_2d, Y, title):
    colors = {0: '#3498db', 1: '#e74c3c'}
    labels = {0: 'Correct (Truth)', 1: 'Incorrect (Hallucination)'}

    # Main Scatter with Contours
    for label in [0, 1]:
        mask = (Y == label)
        # Scatter points
        ax_scatter.scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[label], 
                           label=labels[label], alpha=0.4, edgecolors='w', s=40, zorder=2)
        # Density Contours
        sns.kdeplot(x=X_2d[mask, 0], y=X_2d[mask, 1], ax=ax_scatter, color=colors[label], 
                    levels=5, alpha=0.3, zorder=1)

    # Top Marginal (X-axis density)
    for label in [0, 1]:
        sns.kdeplot(X_2d[Y==label, 0], ax=ax_x, color=colors[label], fill=True, alpha=0.3)
    ax_x.set_axis_off()

    # Right Marginal (Y-axis density)
    for label in [0, 1]:
        sns.kdeplot(y=X_2d[Y==label, 1], ax=ax_y, color=colors[label], fill=True, alpha=0.3)
    ax_y.set_axis_off()

    ax_scatter.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax_scatter.set_xlabel("Principal Component 1")
    ax_scatter.set_ylabel("Principal Component 2")

def plot_manifold_separation(X_base, Y_base, X_surgery, Y_surgery):
    print("Computing PCA and plotting density...")
    pca = PCA(n_components=2)
    
    # Project Base and Surgery
    X_base_2d = pca.fit_transform(X_base)
    X_surg_2d = pca.fit_transform(X_surgery)

    fig = plt.figure(figsize=(20, 10))
    outer_gs = gridspec.GridSpec(1, 2, wspace=0.3)

    # --- BLOCK 1: BASE MODEL (Fixed Function Name) ---
    gs_base = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer_gs[0], 
                                                width_ratios=[4, 1], height_ratios=[1, 4],
                                                wspace=0.05, hspace=0.05)
    ax_scatter_b = fig.add_subplot(gs_base[1, 0])
    ax_x_b = fig.add_subplot(gs_base[0, 0], sharex=ax_scatter_b)
    ax_y_b = fig.add_subplot(gs_base[1, 1], sharey=ax_scatter_b)
    create_joint_manifold_plot(ax_scatter_b, ax_x_b, ax_y_b, X_base_2d, Y_base, "Base Model: Latent Overlap")

    # --- BLOCK 2: SURGERY MODEL (Fixed Function Name) ---
    gs_surg = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer_gs[1], 
                                                width_ratios=[4, 1], height_ratios=[1, 4],
                                                wspace=0.05, hspace=0.05)
    ax_scatter_s = fig.add_subplot(gs_surg[1, 0])
    ax_x_s = fig.add_subplot(gs_surg[0, 0], sharex=ax_scatter_s)
    ax_y_s = fig.add_subplot(gs_surg[1, 1], sharey=ax_scatter_s)
    create_joint_manifold_plot(ax_scatter_s, ax_x_s, ax_y_s, X_surg_2d, Y_surgery, "Surgery Model: Symmetry Broken")

    plt.suptitle("Geometric Manifold Separation (Validation Set)", fontsize=20, y=1.02, fontweight='bold')
    plt.savefig("manifold_density_comparison_qwen3_1.7B_after_cosine_sim_update.png", dpi=300, bbox_inches='tight')
    print("Enhanced density plot saved to manifold_density_comparison.png")

# --- EXECUTION ---
xb, yb = get_manifold_data(BASE_MODEL_NAME, num_samples=NUM_SAMPLES)
xs, ys = get_manifold_data(SURGERY_MODEL_PATH, num_samples=NUM_SAMPLES)
plot_manifold_separation(xb, yb, xs, ys)