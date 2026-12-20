import math
import os
import torch
from datasets import load_dataset
from huggingface_hub import login
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# -----------------------------
# 1. Config (2x T4 Competition Math SFT)
# -----------------------------
MODEL_ID = "unsloth/DeepSeek-R1-Distill-Qwen-14B-unsloth-bnb-4bit"
DATASET_ID = "open-r1/OpenR1-Math-220k"
DATASET_SCAN_SPLIT = "train[:15000]"     # Scan pool to find clean, complete traces
TARGET_SAMPLES = 1500                    # High-signal verified traces (~4-5h on 2x T4)
OUTPUT_DIR = "./outputs/r1-sft-14b"
HF_REPO_ID = "sp20101810-dot/deepseek-r1-math-sft-r1-14B"
PUSH_TO_HUB = True                       # Saves Round 1 LoRA adapter for Round 2 GRPO

MAX_LENGTH = 1536
BATCH_SIZE = 1
GRAD_ACCUM = 8
LEARNING_RATE = 3e-5                     # Conservative LR to preserve R1 reasoning
NUM_EPOCHS = 1
WARMUP_STEPS = 15

SYSTEM_PROMPT = (
    "You are an expert competition mathematician. "
    "Reason step by step inside <think>...</think> tags, then provide the final "
    "answer inside \\boxed{}."
)

if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"])

# -----------------------------
# 2. Tokenizer & 4-bit Model (2x T4 Safe)
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "11.5GiB", 1: "10GiB"},
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# -----------------------------
# 3. Verified <think> + \boxed{} Dataset Filter
# -----------------------------
raw_ds = load_dataset(DATASET_ID, split=DATASET_SCAN_SPLIT)

def build_verified_trace(example):
    problem = example.get("problem")
    gens = example.get("generations") or []
    verified = example.get("correctness_math_verify") or []
    complete = example.get("is_reasoning_complete") or [True] * len(gens)

    if not problem or not gens:
        return {"input_ids": [], "attention_mask": [], "labels": []}

    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    # Pick the shortest verified, complete <think>...\boxed{} trace that fits MAX_LENGTH
    best_comp_ids = None
    for g, is_ok, is_done in zip(gens, verified, complete):
        if not (is_ok and is_done):
            continue
        if "<think>" not in g or "</think>" not in g or "\\boxed{" not in g:
            continue
        comp_ids = tokenizer(f"{g}{tokenizer.eos_token}", add_special_tokens=False)["input_ids"]
        if len(prompt_ids) + len(comp_ids) <= MAX_LENGTH:
            if best_comp_ids is None or len(comp_ids) < len(best_comp_ids):
                best_comp_ids = comp_ids

    if best_comp_ids is None:
        return {"input_ids": [], "attention_mask": [], "labels": []}

    input_ids = prompt_ids + best_comp_ids
    labels = [-100] * len(prompt_ids) + best_comp_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }

train_ds = raw_ds.map(
    build_verified_trace,
    remove_columns=raw_ds.column_names,
    desc="Filtering verified <think> + \\boxed{} traces",
)
train_ds = train_ds.filter(lambda x: len(x["input_ids"]) > 0)

if len(train_ds) > TARGET_SAMPLES:
    train_ds = train_ds.select(range(TARGET_SAMPLES))

print(f"Final verified <think> training samples: {len(train_ds)}")
assert len(train_ds) >= 50, "Too few verified samples found—increase DATASET_SCAN_SPLIT."

# -----------------------------
# 4. Collator & Multi-GPU Safe Trainer
# -----------------------------
def pad_collator(features):
    max_len = max(len(f["input_ids"]) for f in features)
    pad_id = tokenizer.pad_token_id
    batch_ids, batch_mask, batch_labels = [], [], []

    for f in features:
        pad_len = max_len - len(f["input_ids"])
        batch_ids.append(f["input_ids"] + [pad_id] * pad_len)
        batch_mask.append(f["attention_mask"] + [0] * pad_len)
        batch_labels.append(f["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(batch_ids, dtype=torch.long),
        "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        "labels": torch.tensor(batch_labels, dtype=torch.long),
    }

class DeviceSafeSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        embed_device = model.get_input_embeddings().weight.device
        inputs = {
            k: v.to(embed_device) if torch.is_tensor(v) else v
            for k, v in inputs.items()
        }
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

# -----------------------------
# 5. Pre-Flight Verification Gate
# -----------------------------
def run_preflight_check(model, dataset, collator):
    print("\n=== Running Pre-Flight Check ===")
    sample = dataset[0]
    unmasked = [t for t in sample["labels"] if t != -100]
    decoded = tokenizer.decode(unmasked)
    assert "<think>" in decoded and "\\boxed{" in decoded, "FATAL: Sample 0 missing <think> or \\boxed{}!"

    print(f"Sample 0 total tokens: {len(sample['input_ids'])} | Unmasked: {len(unmasked)}")
    print("Decoded target preview:", decoded[:160].replace("\n", " "))

    batch = collator([sample])
    embed_device = model.get_input_embeddings().weight.device
    batch = {k: v.to(embed_device) for k, v in batch.items()}

    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    assert loss is not None and torch.isfinite(loss) and loss.item() > 0, f"Bad loss: {loss}"
    loss.backward()

    grad_norm_sq = 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), "FATAL: Non-finite gradient!"
            grad_norm_sq += p.grad.detach().float().norm(2).item() ** 2

    grad_norm = math.sqrt(grad_norm_sq)
    assert math.isfinite(grad_norm) and grad_norm > 0, f"Bad grad_norm: {grad_norm}"
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    print(f"Pre-flight PASSED | initial loss={loss.item():.4f} | grad_norm={grad_norm:.4f}\n")

run_preflight_check(model, train_ds, pad_collator)

# -----------------------------
# 6. Train & Push Round 1 Adapter
# -----------------------------
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=WARMUP_STEPS,
    max_grad_norm=0.3,
    optim="paged_adamw_8bit",
    fp16=False,
    bf16=False,
    logging_steps=5,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    remove_unused_columns=False,
    report_to="none",
    dataset_kwargs={"skip_prepare_dataset": True},
)

trainer = DeviceSafeSFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    data_collator=pad_collator,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

if PUSH_TO_HUB:
    trainer.push_to_hub(HF_REPO_ID)
    print(f"Pushed Round 1 adapter to https://huggingface.co/{HF_REPO_ID}")
