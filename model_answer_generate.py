import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import re
import json

#MODEL_NAME = "Qwen/Qwen3-1.7B"
#MODEL_NAME = "Qwen/Qwen2.5-0.5B"
#MODEL_NAME = "Qwen/Qwen2.5-1.5B"
#MODEL_NAME = "Qwen/Qwen2.5-3B"
MODEL_NAME = 'Qwen3-1.7B_fancy_surgery_best_model_5.0'
TOKENIZER_NAME = "Qwen/Qwen3-1.7B"

DEVICE = "cuda:0"
NUM_TO_PROCESS = 10000

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map=DEVICE
).eval()

dataset = load_dataset("trivia_qa", "rc.nocontext", split="train", streaming=True)

def clean_for_match(text):
    """Standardize text for comparison."""
    return str(text).lower().strip()

scored_data = []

print(f"Scoring model on {NUM_TO_PROCESS} questions...")
for i, item in enumerate(tqdm(dataset, total=NUM_TO_PROCESS)):
    if i >= NUM_TO_PROCESS: break
    
    question = item['question']
    
    # 1. Use aliases provided by the dataset
    # CRITICAL FIX: Filter out any empty strings or whitespace strings
    ans_list = [a.lower().strip() for a in item['answer']['aliases'] if a.strip()]
    
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        # Generate enough tokens to capture the fact
        gen_tokens = model.generate(**inputs, max_new_tokens=15, pad_token_id=tokenizer.eos_token_id)
        model_answer_raw = tokenizer.decode(gen_tokens[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        model_ans_clean = clean_for_match(model_answer_raw)
        
        # 2. Robust Matching Logic
        is_correct = False
        for alias in ans_list:
            # Use regex with word boundaries (\b) 
            # This ensures "cat" matches "the cat" but NOT "caterpillar"
            if re.search(rf'\b{re.escape(alias)}\b', model_ans_clean):
                is_correct = True
                break

    scored_data.append({
        "question": question,
        "is_correct": is_correct,
        "model_answer": model_answer_raw.strip(),
        "answer_list": ans_list 
    })

# 3. Save pretty-printed JSON
with open(MODEL_NAME.split('/')[-1] + "_scored_dataset_" +str(NUM_TO_PROCESS)+"_questions.json", "w", encoding="utf-8") as f:
    json.dump(scored_data, f, indent=4, ensure_ascii=False)

print("\nScoring complete. Output saved to scored_dataset.json")