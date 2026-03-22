import multiprocessing
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import DatasetDict, concatenate_datasets, load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torchvision.transforms import (
    ColorJitter, Compose, GaussianBlur, Normalize,
    RandomGrayscale, RandomHorizontalFlip, RandomResizedCrop,
    RandomRotation, ToTensor,
)
from transformers import (
    AutoImageProcessor, AutoModelForImageClassification,
    EarlyStoppingCallback, Trainer, TrainingArguments,
)

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME  = "google/siglip2-base-patch16-224"
OUTPUT_DIR  = "./roadwork-siglip2"
FOCAL_GAMMA = 2.0
USE_ZOD     = False

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ── Dataset ───────────────────────────────────────────────────────────────────

natix = load_dataset("imagefolder", data_dir="clean_dataset")

if USE_ZOD:
    zod = load_dataset("imagefolder", data_dir="clean_dataset_zod")
    dataset = DatasetDict({
        "train": concatenate_datasets([natix["train"], zod["train"]]),
        "test":  concatenate_datasets([natix["test"],  zod["test"]]),
    })
else:
    dataset = natix

# ── Transforms ────────────────────────────────────────────────────────────────

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
normalize  = Normalize(mean=processor.image_mean, std=processor.image_std)
size = (
    processor.size["shortest_edge"]
    if "shortest_edge" in processor.size
    else (processor.size["height"], processor.size["width"])
)

_transforms = Compose([
    RandomResizedCrop(size, scale=(0.7, 1.0)),
    RandomHorizontalFlip(),
    RandomRotation(10),
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05),
    GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    RandomGrayscale(p=0.02),
    ToTensor(),
    normalize,
])


def transform(batch):
    batch["pixel_values"] = [_transforms(x.convert("RGB")) for x in batch["image"]]
    del batch["image"]
    return batch


dataset = dataset.with_transform(transform)

# ── Model ─────────────────────────────────────────────────────────────────────

model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "negative", 1: "positive"},
    label2id={"negative": 0, "positive": 1},
    ignore_mismatched_sizes=True,
)

# ── Training args ─────────────────────────────────────────────────────────────

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    bf16=True,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=2,
    dataloader_num_workers=min(8, multiprocessing.cpu_count()),
    dataloader_pin_memory=True,
    torch_compile=True,
    num_train_epochs=100,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    remove_unused_columns=False,
    report_to="tensorboard",
)

# ── Focal loss ────────────────────────────────────────────────────────────────

class FocalLoss(torch.nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


_focal = FocalLoss(gamma=FOCAL_GAMMA)


class FocalTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.get("labels")
        outputs = model(**inputs)
        loss    = _focal(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f1}


# ── Trainer ───────────────────────────────────────────────────────────────────

trainer = FocalTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=10)],
)

# ── Entry point ───────────────────────────────────────────────────────────────

def latest_checkpoint(output_dir: str) -> str | None:
    checkpoints = sorted(
        Path(output_dir).glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[1])
    )
    return str(checkpoints[-1]) if checkpoints else None


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        ckpt = latest_checkpoint(OUTPUT_DIR)
        print(f"{'Resuming from ' + ckpt if ckpt else 'Starting fresh'}")
        trainer.train(resume_from_checkpoint=ckpt)
        trainer.save_model(OUTPUT_DIR)
        print(f"Done. Model saved to {OUTPUT_DIR}")
    else:
        trainer.evaluate()


if __name__ == "__main__":
    main()
