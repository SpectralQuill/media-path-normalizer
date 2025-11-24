import os
import csv
import yaml
import logging
import torch
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, TaskType
import matplotlib.pyplot as plt
import argparse

# ------------------------------
# Load configuration
# ------------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

# Setup logging
os.makedirs(os.path.dirname(cfg["log_file"]), exist_ok=True)
logging.basicConfig(
    filename=cfg["log_file"],
    filemode='w',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

# ------------------------------
# Load CSV dataset
# ------------------------------
def load_csv_dataset(csv_file: str, instruction: str) -> List[Dict]:
    dataset = []
    with open(csv_file, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset.append({
                "instruction": instruction,
                "input": row["input_path"],
                "output": row["output_path"]
            })
    return dataset

# ------------------------------
# Tokenization
# ------------------------------
def prepare_dataset(tokenizer, dataset, max_length=512):
    inputs, labels = [], []
    for item in dataset:
        prompt = f"{item['instruction']}\nInput: {item['input']}\nOutput:"
        target = f" {item['output']}"
        inputs.append(prompt)
        labels.append(target)
    tokenized = tokenizer(inputs, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    with tokenizer.as_target_tokenizer():
        labels_tokenized = tokenizer(labels, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    tokenized["labels"] = labels_tokenized["input_ids"]
    return tokenized

# ------------------------------
# Smart Zero Padding Utilities
# ------------------------------
def compute_padding(series_counts: Dict[str, int]) -> Dict[str, int]:
    """Compute padding length per series based on max season/episode count."""
    padding = {}
    for series, counts in series_counts.items():
        season_len = len(str(max(counts["seasons"])))
        episode_len = len(str(max(counts["episodes"])))
        padding[series] = {"season": season_len, "episode": episode_len}
    return padding

# Example usage later during post-processing: "S02E01" instead of "S2E1"

# ------------------------------
# Train LoRA Model
# ------------------------------
def train_lora_model():
    logging.info("Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_model"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        device_map="auto",
        load_in_8bit=True
    )

    logging.info("Setting up LoRA configuration...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )
    model = get_peft_model(model, lora_config)

    logging.info(f"Loading dataset from {cfg['dataset_csv']}...")
    dataset = load_csv_dataset(cfg["dataset_csv"], cfg["instruction"])
    tokenized_dataset = prepare_dataset(tokenizer, dataset)

    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        fp16=cfg["fp16"],
        save_strategy="epoch",
        logging_dir=cfg["metrics_dir"],
        logging_steps=10,
        save_total_limit=2
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    logging.info("Starting training...")
    trainer.train()
    logging.info("Training complete. Saving model...")
    model.save_pretrained(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])

    # Plot loss
    if trainer.state.log_history:
        losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
        plt.figure()
        plt.plot(losses)
        plt.xlabel("Step")
        plt.ylabel("Loss")
        os.makedirs(cfg["metrics_dir"], exist_ok=True)
        plt.savefig(os.path.join(cfg["metrics_dir"], "training_loss.png"))
        plt.close()
        logging.info("Training loss graph saved.")

# ------------------------------
# Prediction
# ------------------------------
def predict_normalized_path(input_path: str, model_dir: str = cfg["output_dir"]) -> str:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto")
    model.eval()

    prompt = f"{cfg['instruction']}\nInput: {input_path}\nOutput:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=100)
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    # Extract only path after 'Output:'
    if "Output:" in decoded:
        normalized = decoded.split("Output:")[-1].strip()
    else:
        normalized = decoded.strip()
    return normalized

# ------------------------------
# MAIN
# ------------------------------
def main():
    parser = argparse.ArgumentParser(description="MediaPathNormalizer CLI")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the LoRA model on the dataset specified in config.yaml"
    )
    parser.add_argument(
        "--predict",
        type=str,
        help="Predict normalized path for the given input file path"
    )
    args = parser.parse_args()

    if args.train:
        print("Starting training...")
        train_lora_model()
        print("Training complete!")
    elif args.predict:
        input_path = args.predict
        print(f"Predicting normalized path for: {input_path}")
        normalized = predict_normalized_path(input_path)
        print(f"Predicted normalized path: {normalized}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
