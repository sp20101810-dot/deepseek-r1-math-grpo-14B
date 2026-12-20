import os
import sys
import torch
from datasets import load_dataset
from huggingface_hub import login
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rewards import accuracy_reward, format_reward

BASE_MODEL_ID = "unsloth/DeepSeek-R1-Distill-Qwen-14B-unsloth-bnb-4bit"
R1_ADAPTER_ID = "sp20101811/r1-sft-14b"
HF_REPO_ID = "sp20101811/r2-grpo-14b"
OUTPUT_DIR = "./outputs/r2-grpo-14b"

SYSTEM_PROMPT = (
    "You are an expert competition mathematician. "
    "Reason step by step inside <think>...</think> tags, then provide the final "
    "answer inside \\boxed{}."
)

if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"])

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "13GiB", 1: "9.5GiB"},
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
base_model.config.use_cache = False

model = PeftModel.from_pretrained(base_model, R1_ADAPTER_ID, is_trainable=True)
model.print_trainable_parameters()

raw_ds = load_dataset("open-r1/OpenR1-Math-220k", split="train[15000:15200]")

def format_grpo(example):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["problem"]},
        ],
        "answer": str(example["answer"]),
    }

train_ds = raw_ds.filter(lambda x: bool(x.get("problem")) and bool(x.get("answer")))
train_ds = train_ds.map(format_grpo, remove_columns=raw_ds.column_names)

training_args = GRPOConfig(
    output_dir=OUTPUT_DIR,
    hub_model_id=HF_REPO_ID,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=4,
    max_prompt_length=512,
    max_completion_length=768,
    learning_rate=1e-5,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    max_grad_norm=0.3,
    beta=0.04,
    temperature=0.7,
    optim="paged_adamw_8bit",
    fp16=False,
    bf16=False,
    logging_steps=5,
    save_strategy="steps",
    save_steps=10,
    save_total_limit=2,
    gradient_checkpointing=True,
    report_to="none",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[format_reward, accuracy_reward],
    args=training_args,
    train_dataset=train_ds,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
trainer.push_to_hub(commit_message="Round 2 GRPO math-verify checkpoint")
print(f"Pushed Round 2 GRPO adapter to https://huggingface.co/{HF_REPO_ID}")
