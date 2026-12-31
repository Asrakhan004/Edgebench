"""Train a ResNet18 pet classifier on the CPU."""

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import torch
import torchvision

from edgebench.config import ExperimentConfig
from edgebench.data.loaders import make_dataloader
from edgebench.data.torch_dataset import PetDataset
from edgebench.models.resnet import load_resnet18, resnet_backbone
from edgebench.training.runner import fit
from edgebench.training.setup import make_plateau_scheduler, make_training_components


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/example.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/oxford_pets"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr-scheduler", choices=("none", "plateau"), default="none")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/checkpoints/resnet18_pet_best.pt")
    )
    parser.add_argument("--torch-cache", type=Path, default=Path("artifacts/torch_cache"))
    args = parser.parse_args()

    if args.epochs < 1 or args.threads < 1 or args.patience < 1:
        parser.error("--epochs, --threads and --patience must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be a positive finite number")
    history_path = args.checkpoint.with_suffix(".history.json")
    if args.checkpoint.exists() or history_path.exists():
        parser.error("Output already exists. Choose a new --checkpoint path.")

    config = ExperimentConfig.from_json(args.config)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(args.threads)
    torch.hub.set_dir(str(args.torch_cache / "hub"))

    train_data = PetDataset(args.data_dir, "train", seed=config.seed)
    val_data = PetDataset(args.data_dir, "validation", seed=config.seed)
    train_loader = make_dataloader(train_data, config.batch_size, config.seed)
    val_loader = make_dataloader(val_data, config.batch_size, config.seed)
    model = load_resnet18(num_classes=37)
    loss_fn, optimizer = make_training_components(model, args.learning_rate)
    scheduler = make_plateau_scheduler(optimizer) if args.lr_scheduler == "plateau" else None

    split_hash = hashlib.sha256((args.data_dir / "split.json").read_bytes()).hexdigest()
    annotation_hash = hashlib.sha256(
        (args.data_dir / "annotations" / "trainval.txt").read_bytes()
    ).hexdigest()
    metadata = {
        "model": "resnet18",
        "pretrained_weights": "IMAGENET1K_V1",
        "num_classes": 37,
        "config": asdict(config),
        "learning_rate": args.learning_rate,
        "epochs_requested": args.epochs,
        "early_stopping_patience": args.patience,
        "lr_scheduler": args.lr_scheduler,
        "scheduler_config": {"factor": 0.5, "patience": 1} if scheduler else None,
        "threads": args.threads,
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "split_sha256": split_hash,
        "trainval_sha256": annotation_hash,
    }
    history = fit(
        model,
        train_loader,
        val_loader,
        loss_fn,
        optimizer,
        epochs=args.epochs,
        checkpoint_path=args.checkpoint,
        metadata=metadata,
        frozen_backbone=resnet_backbone(model),
        patience=args.patience,
        scheduler=scheduler,
    )
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {args.checkpoint}")
    print(f"Epoch history: {history_path}")


if __name__ == "__main__":
    main()
