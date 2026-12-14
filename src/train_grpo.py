import json
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from src.agent_loop import TOOL_SYSTEM_PROMPT
from src.verifier import grpo_reward_func


def load_rlvr_dataset(jsonl_path: str) -> Dataset:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            prompt = (
                f"{TOOL_SYSTEM_PROMPT}\n\n"
                f"Issue: {item['issue']}\n"
                f"Repository Files: {list(item['files'].keys())}\n"
                f"Inspect the files and submit your patch."
            )
            records.append({
                "prompt": prompt,
                "task_meta": item,
            })
    return Dataset.from_list(records)


def main():
    model_id = "Qwen/Qwen2.5-Coder-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_rlvr_dataset("data/tasks.jsonl")

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    training_args = GRPOConfig(
        output_dir="./checkpoints/qwen-repo-rlvr",
        learning_rate=1e-5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=5,          # 5 rollouts per prompt
        max_prompt_length=1024,
        max_completion_length=1024,
        beta=0.04,                  # KL divergence penalty against frozen reference model
        num_train_epochs=3,
        logging_steps=1,
        bf16=True,
    )

    def reward_wrapper(prompts, completions, **kwargs):
        task_metas = kwargs.get("task_meta", [])
        return grpo_reward_func(completions, task_metas)

    trainer = GRPOTrainer(
        model=model_id,
        reward_funcs=reward_wrapper,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model("./checkpoints/qwen-repo-rlvr-final")


if __name__ == "__main__":
    main()
