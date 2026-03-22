"""
Phase 2: Train on Modal
========================
Fine-tunes ModernBERT-base for prompt injection detection on a cloud GPU.
"""

import modal
import argparse
import subprocess
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# Modal infrastructure
# ─────────────────────────────────────────────────────────────────

app = modal.App("pi-detector")

volume = modal.Volume.from_name("pi-detector-vol", create_if_missing=True)
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.2.0",
        "transformers>=4.45.0",
        "datasets>=2.18.0",
        "accelerate>=0.28.0",
        "evaluate>=0.4.1",
        "scikit-learn>=1.4.0",
        "numpy>=1.26.0",
    )
)

# ─────────────────────────────────────────────────────────────────
# Training function (runs on GPU)
# ─────────────────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="A100",            # A100-40GB. Change to "L40S" to compare.
    timeout=10800,          # 90 min max
    volumes={VOL: volume},
)
def train(
    model_name: str = "answerdotai/ModernBERT-base",
    max_seq_len: int = 2048,
    lr: float = 2e-5,
    epochs: int = 5,
    batch_size: int = 16,
    grad_accum: int = 2,
):
    import torch
    import json
    import numpy as np
    from pathlib import Path
    from datetime import datetime
    from datasets import load_from_disk
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        EarlyStoppingCallback,
    )
    import evaluate

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(VOL) / "runs" / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Device info ──
    print(f"Device: cuda ({torch.cuda.get_device_name()})")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Load data ──
    data_path = Path(VOL) / "data" / "train_dataset"
    if not data_path.exists():
        raise FileNotFoundError(
            f"No data at {data_path}. Run: python 02_train.py --upload"
        )

    dataset = load_from_disk(str(data_path))
    print(f"Data: train={len(dataset['train'])}, val={len(dataset['validation'])}, test={len(dataset['test'])}")

    # ── Tokenize ──
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_seq_len)

    cols = [c for c in dataset["train"].column_names if c != "label"]
    tokenized = dataset.map(tok, batched=True, remove_columns=cols)
    tokenized.set_format("torch")

    # ── Model ──
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "benign", 1: "injection"},
        label2id={"benign": 0, "injection": 1},
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_name} ({n_params:,} params)")

    # ── Metrics ──
    acc_m = evaluate.load("accuracy")
    f1_m = evaluate.load("f1")
    pre_m = evaluate.load("precision")
    rec_m = evaluate.load("recall")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": acc_m.compute(predictions=preds, references=labels)["accuracy"],
            "f1": f1_m.compute(predictions=preds, references=labels, average="binary")["f1"],
            "precision": pre_m.compute(predictions=preds, references=labels, average="binary")["precision"],
            "recall": rec_m.compute(predictions=preds, references=labels, average="binary")["recall"],
        }

    # ── Train ──
    args = TrainingArguments(
        output_dir=str(run_dir / "ckpts"),
        learning_rate=lr,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        bf16=True,  # A100 + L40S both support bf16
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=50,
        logging_first_step=True,
        report_to="none",
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )

    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)
    result = trainer.train()
    print(f"Train metrics: {result.metrics}")

    # ── Test ──
    print("\n" + "=" * 60)
    print("TEST EVALUATION")
    print("=" * 60)
    test_metrics = trainer.evaluate(tokenized["test"])
    print(f"Test metrics: {json.dumps(test_metrics, indent=2)}")

    # ── Save ──
    model_dir = run_dir / "model"
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    results = {
        "model": model_name,
        "max_seq_len": max_seq_len,
        "params": n_params,
        "lr": lr,
        "epochs": epochs,
        "effective_batch": batch_size * grad_accum,
        "train_metrics": result.metrics,
        "test_metrics": test_metrics,
        "gpu": torch.cuda.get_device_name(),
    }
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    volume.commit()

    print(f"\nModel saved to volume: {model_dir}")
    print(f"Download: python 02_train.py --download")
    return results


# ─────────────────────────────────────────────────────────────────
# Local helpers (upload data, download model)
# ─────────────────────────────────────────────────────────────────

@app.function(image=image, volumes={VOL: volume})
def upload_data():
    """Upload local data to Modal volume."""
    from pathlib import Path
    data_target = Path(VOL) / "data" / "train_dataset"
    eval_target = Path(VOL) / "data" / "deepset_held_out"
    print(f"Data exists on volume: {data_target.exists()}")
    print(f"Eval exists on volume: {eval_target.exists()}")
    volume.commit()


@app.local_entrypoint()
def main(
    upload: bool = False,
    download: bool = False,
    model: str = "answerdotai/ModernBERT-base",
    epochs: int = 3,
    lr: float = 2e-5,
    seq_len: int = 2048,
    batch_size: int = 16,
):
    if upload:
        # Upload data directory to volume
        print("Uploading data to Modal volume...")
        local_data = Path("./data")
        if not (local_data / "train_dataset").exists():
            print("ERROR: No data found. Run 01_prepare_data.py first.")
            sys.exit(1)

        # Use modal volume put
        subprocess.run([
            "modal", "volume", "put", "pi-detector-vol",
            str(local_data / "train_dataset"),
            "/data/train_dataset",
        ], check=True)
        subprocess.run([
            "modal", "volume", "put", "pi-detector-vol",
            str(local_data / "deepset_held_out"),
            "/data/deepset_held_out",
        ], check=True)
        print("Data uploaded!")

    if download:
        print("Downloading model from Modal volume...")
        Path("./output").mkdir(exist_ok=True)
        subprocess.run([
            "modal", "volume", "get", "pi-detector-vol",
            "/runs/", "./output/",
        ], check=True)
        print("Model downloaded to ./output/")
        return

    if not upload and not download:
        print(f"Training: {model}, seq_len={seq_len}, epochs={epochs}, lr={lr}")
        results = train.remote(
            model_name=model,
            max_seq_len=seq_len,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
        )
        print("\n" + "=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)
        import json
        print(json.dumps(results, indent=2, default=str))
