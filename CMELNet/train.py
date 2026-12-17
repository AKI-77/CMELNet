"""Train CMELNet or evaluate a saved validation-selected checkpoint."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from cmelnet import CMELNet, CMELoss


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root containing train, val and test folders")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--eval", type=Path, metavar="CHECKPOINT", help="Evaluate only")
    parser.add_argument("--weights", default="imagenet", help="imagenet (download), local path or none")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cm-weight", type=float, default=0.2, help="Auxiliary weight (lambda)")
    parser.add_argument("--max-margin", type=float, default=0.3, help="Maximum margin (M)")
    parser.add_argument("--topk-fraction", type=float, default=0.1, help="Selection fraction (rho)")
    parser.add_argument("--local-weight", type=float, default=1.0, help="Residual weight (beta)")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Require positive epochs and batch size, and nonnegative workers")
    return args


def image_loader(args, folder):
    train = folder == "train"
    spatial = [
        transforms.RandomRotation(90), transforms.Resize((256, 256)),
        transforms.RandomCrop(224), transforms.RandomHorizontalFlip(),
    ] if train else [transforms.Resize((224, 224))]
    transform = transforms.Compose([
        *spatial, transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    images = ImageFolder(args.data / folder, transform=transform)
    return DataLoader(images, batch_size=args.batch_size, shuffle=train,
                      num_workers=args.workers, pin_memory=args.device.startswith("cuda"))


def metrics(matrix):
    """Rows are reference classes, columns predicted classes. Return fractions."""
    tp = matrix.diagonal()
    support = matrix.sum(1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(support + matrix.sum(0), 1)
    return {
        "macro_f1": float(f1.mean()),
        "macro_recall": float(recall.mean()),
        "g_mean": float(np.exp(np.log(recall.clip(1e-12, 1)).mean())),
    }


@torch.inference_mode()
def evaluate(model, loader, device, num_classes):
    model.eval()
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for images, targets in loader:
        predictions = model(images.to(device)).argmax(1)
        np.add.at(matrix, (targets.numpy(), predictions.cpu().numpy()), 1)
    return metrics(matrix)


def fit(args, classes, train, val, checkpoint):
    counts = np.bincount(train.dataset.targets).tolist()
    options = dict(topk_fraction=args.topk_fraction, local_weight=args.local_weight)
    weights = None if args.weights == "none" else args.weights
    model = CMELNet(len(classes), weights=weights, **options).to(args.device)
    criterion = CMELoss(counts, args.cm_weight, args.max_margin).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.set_training_epoch(epoch)
        total = 0.0
        for images, targets in train:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(args.device)), targets.to(args.device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)
        scores = evaluate(model, val, args.device, len(classes))
        scheduler.step()
        print(json.dumps({"epoch": epoch, "loss": total / len(train.dataset),
                          "validation": scores}), flush=True)
        if scores["g_mean"] > best:
            best = scores["g_mean"]
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "model_kwargs": options,
                        "classes": classes, "epoch": epoch, "validation": scores,
                        "train_counts": counts, "seed": args.seed,
                        "cm_weight": args.cm_weight, "max_margin": args.max_margin}, tmp)
            tmp.replace(checkpoint)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    test = image_loader(args, "test")
    checkpoint = args.eval or args.output / "best.pth"
    if not args.eval:
        args.output.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists():
            raise FileExistsError(f"{checkpoint} exists; choose a new --output directory")
        train = image_loader(args, "train")
        val = image_loader(args, "val")
        classes = train.dataset.classes
        if val.dataset.classes != classes or test.dataset.classes != classes:
            raise ValueError("Use the same class folders in train, val and test")
        fit(args, classes, train, val, checkpoint)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes = saved["classes"]
    if classes != test.dataset.classes:
        raise ValueError("The dataset class order differs from the checkpoint")
    options = saved["model_kwargs"]
    model = CMELNet(len(classes), topk_fraction=options["topk_fraction"],
                    local_weight=options["local_weight"])
    model.load_state_dict(saved["model"])
    scores = evaluate(model.to(args.device), test, args.device, len(classes))
    print(json.dumps({"selected_epoch": saved["epoch"], "test": scores}))
    if not args.eval:
        (args.output / "test_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
