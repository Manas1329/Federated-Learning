import os
import sys
import copy
from pathlib import Path
from typing import Optional, Dict, Any, Union, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import ChestCNN
from device_utils import get_device


def execute_baseline_unlearning(
    global_model_path: str,
    target_loader: DataLoader,
    target_client: str = "Hospital_B",
    surviving_loaders: Optional[list[DataLoader]] = None,
    lr: float = 1e-4,
    unlearn_epochs: int = 2,
    finetune_epochs: int = 1,
    max_grad_norm: Optional[float] = None,
    return_stats: bool = False,
) -> Union[ChestCNN, Tuple[ChestCNN, Dict[str, Any]]]:
    """
    Perform gradient-ascent unlearning on ``target_client``'s data.

    Objective (unchanged): minimize ``-CrossEntropyLoss(model(x), y)`` using SGD
    over ``target_loader``, optionally applying L2 gradient-norm clipping
    (``max_grad_norm``) before each step and enforcing finite checks on losses,
    gradients, and model parameters.

    Args:
        global_model_path : path to the converged global model .pth file
                            (supports bare state_dict or wrapped {'state_dict': ...})
        target_loader     : DataLoader for the client being unlearned
        target_client     : name string used only for logging (default: 'Hospital_B')
        surviving_loaders : list of DataLoaders for the surviving clients
                            (used for optional fine-tuning, pass [] to skip)
        lr                : learning rate for gradient ascent (> 0)
        unlearn_epochs    : number of gradient-ascent epochs (>= 1)
        finetune_epochs   : number of fine-tuning epochs on surviving clients (>= 0)
        max_grad_norm     : optional L2 gradient clipping threshold; falls back to
                            UNLEARN_MAX_GRAD_NORM env var if set (<= 0 disables clipping)
        return_stats      : if True, returns ``(model, stats_dict)``
    """
    if surviving_loaders is None:
        surviving_loaders = []
    if lr <= 0:
        raise ValueError(f"Unlearning learning rate must be > 0, got {lr!r}")
    if unlearn_epochs < 1:
        raise ValueError(f"unlearn_epochs must be >= 1, got {unlearn_epochs!r}")
    if finetune_epochs < 0:
        raise ValueError(f"finetune_epochs must be >= 0, got {finetune_epochs!r}")

    if max_grad_norm is None:
        raw_clip = os.environ.get("UNLEARN_MAX_GRAD_NORM", "").strip()
        if raw_clip:
            max_grad_norm = float(raw_clip)
    if max_grad_norm is not None:
        max_grad_norm = float(max_grad_norm)
        if not torch.isfinite(torch.tensor(max_grad_norm)):
            raise ValueError(f"max_grad_norm must be finite, got {max_grad_norm!r}")
        if max_grad_norm <= 0.0:
            max_grad_norm = None

    print("=" * 60)
    print("Initiating Standard Federated Unlearning (Baseline)")
    print(f"Target: Erasing {target_client}'s Contribution")
    print("=" * 60)

    device = get_device()
    print(f"Using device: {device}")

    model = ChestCNN().to(device)
    loaded = torch.load(global_model_path, map_location=device)
    if isinstance(loaded, dict) and "state_dict" in loaded:
        loaded = loaded["state_dict"]
    model.load_state_dict(loaded)
    initial_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    # ==================================================
    # Phase 1: Gradient Ascent on Target Client (The Erasure)
    # ==================================================
    clip_desc = f"clip_max_norm={max_grad_norm}" if max_grad_norm is not None else "clipping=disabled"
    print(
        f"\n[Phase 1] Executing Gradient Ascent on {target_client}'s data "
        f"(objective=-CrossEntropy, opt=SGD, lr={lr}, epochs={unlearn_epochs}, {clip_desc})..."
    )

    stats: Dict[str, Any] = {
        "target_client": target_client,
        "objective": "gradient_ascent_negative_cross_entropy",
        "optimizer": "SGD",
        "lr": float(lr),
        "unlearn_epochs": int(unlearn_epochs),
        "max_grad_norm": max_grad_norm,
        "total_steps": 0,
        "epoch_history": [],
        "param_l2_delta": 0.0,
        "all_losses_finite": True,
        "all_grads_finite": True,
        "all_params_finite": True,
    }

    for epoch in range(unlearn_epochs):
        epoch_loss = 0.0
        max_batch_loss = 0.0
        batches = 0
        pre_clip_norms: list[float] = []
        post_clip_norms: list[float] = []

        for images, labels in target_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if not torch.isfinite(loss):
                stats["all_losses_finite"] = False
                raise RuntimeError(
                    f"Non-finite loss encountered during gradient-ascent unlearning "
                    f"(epoch={epoch + 1}, batch={batches + 1}, lr={lr}). Reduce UNLEARN_LR."
                )

            # NEGATIVE loss pushes the model weights away from the target client's features
            (-loss).backward()

            sq_grad_sum = 0.0
            for param_name, param in model.named_parameters():
                if param.grad is None:
                    continue
                if not torch.all(torch.isfinite(param.grad)):
                    stats["all_grads_finite"] = False
                    raise RuntimeError(
                        f"Non-finite gradient in {param_name!r} during gradient-ascent unlearning "
                        f"(epoch={epoch + 1}, batch={batches + 1}, lr={lr})."
                    )
                g_norm = float(param.grad.detach().norm(2).item())
                sq_grad_sum += g_norm * g_norm
            pre_norm = sq_grad_sum ** 0.5
            pre_clip_norms.append(pre_norm)

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                post_sq = 0.0
                for param in model.parameters():
                    if param.grad is not None:
                        gn = float(param.grad.detach().norm(2).item())
                        post_sq += gn * gn
                post_clip_norms.append(post_sq ** 0.5)
            else:
                post_clip_norms.append(pre_norm)

            optimizer.step()
            loss_val = float(loss.item())
            epoch_loss += loss_val
            max_batch_loss = max(max_batch_loss, loss_val)
            batches += 1
            stats["total_steps"] += 1

        avg_loss = epoch_loss / max(batches, 1)
        mean_pre_grad = sum(pre_clip_norms) / max(len(pre_clip_norms), 1)
        max_pre_grad = max(pre_clip_norms) if pre_clip_norms else 0.0
        mean_post_grad = sum(post_clip_norms) / max(len(post_clip_norms), 1)

        ep_record = {
            "epoch": epoch + 1,
            "batches": batches,
            "avg_target_loss": float(avg_loss),
            "max_target_loss": float(max_batch_loss),
            "mean_pre_clip_grad_norm": float(mean_pre_grad),
            "max_pre_clip_grad_norm": float(max_pre_grad),
            "mean_post_clip_grad_norm": float(mean_post_grad),
        }
        stats["epoch_history"].append(ep_record)
        print(
            f"  [Unlearn] Epoch {epoch + 1}/{unlearn_epochs} | avg_target_loss={avg_loss:.4f} | "
            f"grad_norm(pre/post)={mean_pre_grad:.4f}/{mean_post_grad:.4f} | max_pre={max_pre_grad:.4f}"
        )

    sq_param_diff = 0.0
    for name, param in model.state_dict().items():
        if not torch.all(torch.isfinite(param)):
            stats["all_params_finite"] = False
            raise RuntimeError(
                f"Non-finite parameter {name!r} after unlearning (lr={lr}, epochs={unlearn_epochs}). "
                "Reduce UNLEARN_LR or UNLEARN_STEPS."
            )
        diff = (param.detach().float() - initial_state[name].detach().float()).reshape(-1)
        sq_param_diff += float(torch.dot(diff, diff).item())
    stats["param_l2_delta"] = float(sq_param_diff ** 0.5)
    print(f"{target_client} gradient-ascent erasure phase completed (param L2 delta={stats['param_l2_delta']:.6f}).")

    # ==================================================
    # Phase 2: Fine-Tuning on Surviving Clients (Optional)
    # ==================================================
    if finetune_epochs > 0 and surviving_loaders:
        print(f"\n[Phase 2] Executing Standard Fine-Tuning on {len(surviving_loaders)} surviving client(s)...")
        for loader in surviving_loaders:
            for _ in range(finetune_epochs):
                for images, labels in loader:
                    images, labels = images.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
    else:
        print("\n[Phase 2] Skipped fine-tuning (finetune_epochs=0 or no surviving loaders provided).")

    print("\nBaseline Unlearning Complete.")
    return (model, stats) if return_stats else model


if __name__ == "__main__":
    print("Starting unlearn_baseline.py script...")

    from paths import MODELS_DIR
    from utils import load_partitions

    use_dp = os.environ.get("USE_DP", "0") == "1"
    use_quant = os.environ.get("USE_QUANTIZATION", "1") == "1"
    suffix = "c_dp" if use_dp else ("b_quantized" if use_quant else "a_pure")
    global_model_path = str(MODELS_DIR / f"global_model_{suffix}.pth")

    unlearn_lr = float(os.environ.get("UNLEARN_LR", "0.0001"))
    unlearn_steps = int(os.environ.get("UNLEARN_STEPS", "2"))

    print("Loading Hospital datasets...")
    trainloader_b, _, _ = load_partitions(client_id="Hospital_B")

    unlearned_model = execute_baseline_unlearning(
        global_model_path=global_model_path,
        target_loader=trainloader_b,
        target_client="Hospital_B",
        surviving_loaders=[],
        lr=unlearn_lr,
        unlearn_epochs=unlearn_steps,
        finetune_epochs=0,
    )

    out_path = MODELS_DIR / f"unlearned_baseline_{suffix}.pth"
    torch.save(unlearned_model.state_dict(), str(out_path))
    print(f"Baseline Unlearned model saved to {out_path}")
