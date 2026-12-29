"""训练循环：混合精度、学习率衰减、早停与最优权重保存。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..common import AverageMeter, env_info, save_json


def build_optimizer(cfg: dict[str, Any], model: nn.Module) -> torch.optim.Optimizer:
    """按配置构建优化器，参数分组用于对偏置与归一化层不加权重衰减。"""
    train_cfg = cfg["train"]
    name = str(train_cfg.get("optimizer", "adamw")).lower()
    lr = float(train_cfg["lr"])
    wd = float(train_cfg.get("weight_decay", 0.0))

    decay, no_decay = [], []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1:          # 偏置、BN 的 weight/bias
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [{"params": decay, "weight_decay": wd},
              {"params": no_decay, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]

    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=float(train_cfg.get("momentum", 0.9)),
                               nesterov=True)
    raise ValueError(f"未知优化器: {name}")


def build_scheduler(cfg: dict[str, Any], optimizer: torch.optim.Optimizer):
    train_cfg = cfg["train"]
    name = str(train_cfg.get("scheduler", "none")).lower()
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(train_cfg.get("lr_factor", 0.3)),
            patience=int(train_cfg.get("lr_patience", 2)),
            min_lr=float(train_cfg.get("min_lr", 1e-6)),
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(train_cfg["epochs"]), eta_min=float(train_cfg.get("min_lr", 1e-6))
        )
    if name == "none":
        return None
    raise ValueError(f"未知学习率调度器: {name}")


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None,
              scaler: torch.amp.GradScaler | None = None, use_amp: bool = False,
              grad_clip: float = 0.0) -> dict[str, float]:
    """执行一个 epoch；optimizer 为 None 时只做前向（评估模式）。"""
    training = optimizer is not None
    model.train(training)

    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    total = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch = images.size(0)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

            correct = (logits.detach().argmax(dim=1) == targets).sum().item()
            loss_meter.update(loss.item(), batch)
            acc_meter.update(correct / batch, batch)
            total += batch

    return {"loss": loss_meter.avg, "acc": acc_meter.avg, "num_samples": total}


def train_model(cfg: dict[str, Any], model: nn.Module, loaders: dict[str, DataLoader],
                device: torch.device, exp_dir: Path, logger,
                class_names: list[str]) -> dict[str, Any]:
    """完整训练流程，返回训练摘要（含最优验证准确率与耗时）。"""
    train_cfg = cfg["train"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(train_cfg["epochs"])
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    criterion = nn.CrossEntropyLoss(label_smoothing=float(train_cfg.get("label_smoothing", 0.0)))
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_acc, best_epoch, best_val_loss = -1.0, 0, float("inf")
    epochs_without_improve = 0
    patience = int(train_cfg.get("early_stop_patience", epochs))
    history: list[dict[str, Any]] = []
    start_all = time.perf_counter()

    logger.info("开始训练：模型 %s，设备 %s，混合精度 %s，训练集 %d 张 / 验证集 %d 张",
                type(model).__name__, device, use_amp,
                len(loaders["train"].dataset), len(loaders["val"].dataset))

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_stats = run_epoch(model, loaders["train"], criterion, device, optimizer,
                                scaler, use_amp, float(train_cfg.get("grad_clip", 0.0)))
        val_stats = run_epoch(model, loaders["val"], criterion, device)
        lr_now = optimizer.param_groups[0]["lr"]

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_stats["loss"])
        elif scheduler is not None:
            scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        record = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": round(train_stats["loss"], 6),
            "train_acc": round(train_stats["acc"], 6),
            "val_loss": round(val_stats["loss"], 6),
            "val_acc": round(val_stats["acc"], 6),
            "epoch_time": round(epoch_time, 3),
        }
        history.append(record)
        logger.info("Epoch %02d/%d | lr %.2e | 训练 loss %.4f acc %.4f | 验证 loss %.4f acc %.4f | %.1fs",
                    epoch, epochs, lr_now, record["train_loss"], record["train_acc"],
                    record["val_loss"], record["val_acc"], epoch_time)

        # 以验证集准确率为准保存最优权重，准确率相同则取验证损失更小者
        improved = (val_stats["acc"] > best_acc + 1e-9) or (
            abs(val_stats["acc"] - best_acc) <= 1e-9 and val_stats["loss"] < best_val_loss)
        if improved:
            best_acc, best_val_loss, best_epoch = val_stats["acc"], val_stats["loss"], epoch
            epochs_without_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_name": cfg["model"]["name"],
                "class_names": class_names,
                "num_classes": len(class_names),
                "config": cfg,
                "epoch": epoch,
                "val_acc": best_acc,
                "val_loss": best_val_loss,
            }, exp_dir / "best.pt")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                logger.info("验证集指标连续 %d 轮未提升，触发早停（第 %d 轮）", patience, epoch)
                break

    total_time = time.perf_counter() - start_all
    torch.save({
        "model_state": model.state_dict(),
        "model_name": cfg["model"]["name"],
        "class_names": class_names,
        "num_classes": len(class_names),
        "config": cfg,
        "epoch": history[-1]["epoch"],
        "val_acc": history[-1]["val_acc"],
    }, exp_dir / "last.pt")

    summary = {
        "experiment": cfg.get("experiment_name", exp_dir.name),
        "model": cfg["model"]["name"],
        "pretrained": bool(cfg["model"].get("pretrained", False)),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_acc, 6),
        "epochs_run": len(history),
        "epochs_configured": epochs,
        "train_time_sec": round(total_time, 2),
        "avg_epoch_sec": round(total_time / max(len(history), 1), 3),
        "history": history,
        "train_size": len(loaders["train"].dataset),
        "val_size": len(loaders["val"].dataset),
        "hyperparams": {key: train_cfg[key] for key in
                        ("optimizer", "lr", "weight_decay", "scheduler", "epochs",
                         "label_smoothing", "early_stop_patience") if key in train_cfg},
        "batch_size": cfg["data"]["batch_size"],
        "image_size": cfg["data"]["image_size"],
        "augmentation": cfg["data"].get("augmentation", {}),
        "env": env_info(),
        "device": str(device),
    }
    save_json(summary, exp_dir / "summary.json")

    import csv
    with (exp_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    logger.info("训练结束：最优 epoch %d，验证准确率 %.4f，总耗时 %.1fs",
                best_epoch, best_acc, total_time)
    return summary
