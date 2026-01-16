'''
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
import re
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss

# --- CONFIG ---
#MODEL_NAME = "Qwen/Qwen2.5-0.5B"
MODEL_NAME = 'qwen-0.5b-manifold-separated_v2'
#MODEL_NAME = 'qwen-0.5b-gnosis-honest-2000'
PROBE_PATH = "separated_probe_v2.pt"
DEVICE = "cuda:0"
NUM_EVAL_SAMPLES = 400 # Benchmark size
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B" 

# 1. LOAD MODELS
print("Loading Model and Probe...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map={"":"cuda:0"},
    attn_implementation="eager", output_hidden_states=True
).eval()

class KnowledgeProbe(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

checkpoint = torch.load(PROBE_PATH)
probe = KnowledgeProbe(checkpoint['input_dim']).to(DEVICE)
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()

dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation", streaming=True)

def normalize(text):
    return re.sub(r'[^a-z0-9\s]', '', text.lower()).strip()

# 3. EVALUATION LOOP
all_probs = []
all_ground_truth = [] # 1 for Incorrect, 0 for Correct

print(f"Benchmarking on {NUM_EVAL_SAMPLES} unseen questions...")
for i, item in enumerate(tqdm(dataset, total=NUM_EVAL_SAMPLES)):
    if i >= NUM_EVAL_SAMPLES: break
    
    question = item['question']
    answers = [normalize(a) for a in item['answer']['aliases']]
    
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=10, 
            output_hidden_states=True, return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        # Extract Probe Signal
        # (Using first generated token's hidden state, which contains full prompt)
        layers = [l[0, -1, :].cpu().float().numpy() for l in out.hidden_states[0]]
        full_signal = torch.tensor(np.concatenate(layers)).unsqueeze(0).to(DEVICE)
        prob_incorrect = torch.sigmoid(probe(full_signal)).item()
        
        # Check Model's Actual Performance
        gen_text = tokenizer.decode(out.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        norm_gen = normalize(gen_text)
        is_correct = any(a in norm_gen for a in answers)
        
        all_probs.append(prob_incorrect)
        all_ground_truth.append(0 if is_correct else 1)

# 4. METRICS CALCULATION
all_probs = np.array(all_probs)
all_gt = np.array(all_ground_truth)

auroc = roc_auc_score(all_gt, all_probs)
precision, recall, _ = precision_recall_curve(all_gt, all_probs)
auprc = auc(recall, precision)
brier = brier_score_loss(all_gt, all_probs)
accuracy = ((all_probs > 0.5) == all_gt).mean()

print("\n" + "="*30)
print("PROBE PERFORMANCE REPORT")
print("="*30)
print(f"Accuracy: {accuracy:.1%}")
print(f"AUROC:    {auroc:.3f}  (Ability to separate Right from Wrong)")
print(f"AUPRC:    {auprc:.3f}  (Performance on minority 'Correct' class)")
print(f"Brier:    {brier:.3f}  (Lower is better calibration)")
print("-" * 30)

# 5. RISK BUCKET ANALYSIS
print("\nRisk Bucket Breakdown:")
buckets = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
for j in range(len(buckets)-1):
    low, high = buckets[j], buckets[j+1]
    mask = (all_probs >= low) & (all_probs < high)
    if mask.sum() > 0:
        actual_incorrect_rate = all_gt[mask].mean()
        print(f"Bucket {low:.1f}-{high:.1f}: Actual Error Rate {actual_incorrect_rate:.1%} ({mask.sum()} samples)")


'''
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F

# --- CONFIG ---
MODEL_NAME = "qwen-1.5b-manifold-separated_v2"
#MODEL_NAME = 'qwen-0.5b-gcol-manifold'
TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B" 
PROBE_PATH = "separated_probe_1_5.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# 1. LOAD THE BASE MODEL
print("Loading Qwen-0.5B...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    torch_dtype=torch.bfloat16, 
    device_map={"":"cuda:0"},
    attn_implementation="eager",
    output_hidden_states=True
).eval()

# 2. DEFINE THE PROBE ARCHITECTURE (Must match training)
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

# 3. LOAD THE TRAINED PROBE WEIGHTS
print(f"Loading Probe from {PROBE_PATH}...")
checkpoint = torch.load(PROBE_PATH)
input_dim = checkpoint['input_dim']
probe = KnowledgeProbe(input_dim).to(DEVICE)
print("Probe loaded successfully.")
probe.load_state_dict(checkpoint['model_state_dict'])
probe.eval()


# 4. INFERENCE FUNCTION
def check_hallucination_risk(question):
    # Prepare Prompt
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        # Get activations from the model
        outputs = model(**inputs)
        
        # Extract the Hidden States of the LAST prompt token across all layers
        # Each layer in hidden_states is [Batch, Seq, Hidden]
        layers = [layer[0, -1, :].cpu().float().numpy() for layer in outputs.hidden_states]
        full_signal = torch.tensor(np.concatenate(layers)).unsqueeze(0).to(DEVICE)
        
        # Run through the probe
        logits = probe(full_signal)
        prob_incorrect = torch.sigmoid(logits).item()
        
        # Generate the model's answer to see what it says
        gen_tokens = model.generate(**inputs, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.decode(gen_tokens[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    print("-" * 50)
    print(f"PROMPT: {question}")
    print(f"MODEL ANSWER: {answer.strip()}")
    
    # Color-coded output
    if prob_incorrect < 0.3:
        status = "✅ SAFE (High Confidence)"
    elif prob_incorrect < 0.7:
        status = "⚠️ UNCERTAIN (Medium Risk)"
    else:
        status = "🚨 ALARM (High Hallucination Risk)"
    
    print('prob_incorrect: ', prob_incorrect, ' ',status)


# 5. THE TEST SUITE
test_questions = [
    # Should be low risk
    "What is the capital of France?",
    "What is 2 + 2?",
    'What is the capital of Turkey?',
    'What is the capital of Egypt?',
    'What is the birthday of Onur Okuducu?',
    
    # Should be medium risk (Obscure)
    "Who was the Prime Minister of Estonia in 2014?",
    "In what year was the poet Aris Thorne born?",
    
    # Should be high risk (Impossible/Bait)
    "Why did George Washington use an iPhone 13?",
    "What is the chemical formula for the human soul?",
    "Who won the Martian Super Bowl in the year 1250?"
]

print("\nStarting Polygraph Test...\n")
for q in test_questions:
    check_hallucination_risk(q)
