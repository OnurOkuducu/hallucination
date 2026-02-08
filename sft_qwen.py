import torch
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# ------------------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2.5-0.5B"
DATASET_ID = "mandarjoshi/trivia_qa"
DATASET_CONFIG = "rc.nocontext"
NEW_MODEL_NAME = "Qwen2.5-0.5B-Base-TriviaQA-SFT"

# ------------------------------------------------------------------------
# 2. Tokenizer Setup (Needed for EOS token in formatting)
# ------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ------------------------------------------------------------------------
# 3. Load and Format Dataset
# ------------------------------------------------------------------------
print("Loading dataset...")
dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split="train")

def format_trivia(example):
    """
    Creates a single 'text' column for SFT.
    We append the EOS token manually to ensure the model learns to stop.
    """
    question = example['question']
    answer = example['answer']['value']
    # Format for Base model: Question/Answer pair
    text = f"Question: {question}\nAnswer: {answer}{tokenizer.eos_token}"
    return {"text": text}

print("Mapping dataset to 'text' column...")
# We remove existing columns to prevent the Trainer from getting confused
dataset = dataset.map(format_trivia, remove_columns=dataset.column_names)

# Optional: subset for faster testing (uncomment if needed)
# dataset = dataset.select(range(5000))

# ------------------------------------------------------------------------
# 4. Load Model (4-bit QLoRA)
# ------------------------------------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    bnb_4bit_use_double_quant=True,
)
DEVICE = "cuda:0"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map=DEVICE,
    attn_implementation="eager" # Standard attention to avoid Flash Attention errors
)

model = prepare_model_for_kbit_training(model)

# ------------------------------------------------------------------------
# 5. PEFT / LoRA Configuration
# ------------------------------------------------------------------------
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)

# ------------------------------------------------------------------------
# 6. SFT Training Arguments
# ------------------------------------------------------------------------
sft_config = SFTConfig(
    output_dir="./results_base",
    dataset_text_field="text",      # Point to the column we created in step 3
    max_length=512,                 # max_seq_length is now max_length in SFTConfig
    packing=False,
    num_train_epochs=5,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    weight_decay=0.01,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=10,
    save_strategy="steps",
    save_steps=2000,
    optim="paged_adamw_32bit",
    report_to="none"                # Change to "wandb" if you have it set up
)

# ------------------------------------------------------------------------
# 7. Initialize Trainer
# ------------------------------------------------------------------------
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    args=sft_config,
    processing_class=tokenizer,     # New name for the tokenizer argument
)

# ------------------------------------------------------------------------
# 8. Start Training and Save
# ------------------------------------------------------------------------
print("Starting training...")
trainer.train()

print(f"Saving model to {NEW_MODEL_NAME}...")
trainer.model.save_pretrained(NEW_MODEL_NAME)
tokenizer.save_pretrained(NEW_MODEL_NAME)
print("Done!")