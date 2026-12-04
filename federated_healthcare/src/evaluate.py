import os
import random
from typing import cast
import numpy as np
import torch
import matplotlib.pyplot as plt

# Load environment variables from .env file if present (search cwd, src, parent, project root)
from pathlib import Path
_curr = Path(__file__).resolve().parent
_candidates = [
    Path.cwd() / ".env",
    _curr / ".env",
    _curr.parent / ".env",
    _curr.parent.parent / ".env",
]
for _cand in _candidates:
    if _cand.exists():
        with open(_cand) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    k = key.strip()
                    if k not in os.environ:
                        os.environ[k] = val.strip()
        break


from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

import sys
# Ensure 'src' package is importable regardless of where the script is run from
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import resolve_data_path, MODELS_DIR, PLOTS_DIR, REPORTS_DIR, RUNS_MODELS_DIR, APPROVED_MODELS_DIR
from checkpoint_manager import load_raw_state_dict

from model import ChestCNN
from utils import load_hospital_data

# -------------------------------
# Device
# -------------------------------

from device_utils import get_device
device = get_device()
print(f"Using device: {device}")

# -------------------------------
# Paths & Config
# -------------------------------

USE_QUANTIZATION = os.environ.get("USE_QUANTIZATION", "1") == "1"
USE_DP = os.environ.get("USE_DP", "0") == "1"
if USE_DP:
    SUFFIX = "c_dp"
elif USE_QUANTIZATION:
    SUFFIX = "b_quantized"
else:
    SUFFIX = "a_pure"

RUN_ID = os.environ.get("RUN_ID", "").strip() or SUFFIX

_run_best = RUNS_MODELS_DIR / RUN_ID / "best_model.pth"
_run_final = RUNS_MODELS_DIR / RUN_ID / "final_model.pth"
_legacy_model = MODELS_DIR / f"global_model_{SUFFIX}.pth"
_approved_model = APPROVED_MODELS_DIR / "global_model.pth"

if _run_best.exists():
    MODEL_PATH = _run_best
elif _run_final.exists():
    MODEL_PATH = _run_final
elif _legacy_model.exists():
    MODEL_PATH = _legacy_model
else:
    MODEL_PATH = _approved_model

OUTPUT_DIR = PLOTS_DIR / RUN_ID
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORTS_DIR / f"classification_report_{RUN_ID}.md"

# -------------------------------
# Load Model
# -------------------------------

model = ChestCNN().to(device)

state_dict, _ = load_raw_state_dict(MODEL_PATH, map_location=str(device))
model.load_state_dict(state_dict)

model.eval()

print("Global model loaded successfully.")

# -------------------------------
# Load Test Data
# -------------------------------

DATA_PATH = resolve_data_path(
    os.environ.get("DATA_PATH"),
    os.environ.get("CLIENT_NAME")
)
_, _, testloader = load_hospital_data(DATA_PATH)

print("Test dataset loaded.")

# -------------------------------
# Prediction
# -------------------------------

all_labels = []
all_predictions = []
all_probabilities = []
all_images = []

with torch.no_grad():

    for images, labels in testloader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        _, predicted = torch.max(outputs, 1)

        all_images.extend(images.cpu())

        all_labels.extend(labels.cpu().numpy())

        all_predictions.extend(predicted.cpu().numpy())

        all_probabilities.extend(
            probabilities[:, 1].cpu().numpy()
        )

all_labels = np.array(all_labels)

all_predictions = np.array(all_predictions)

all_probabilities = np.array(all_probabilities)

print("Prediction completed.")

# -------------------------------
# Confusion Matrix
# -------------------------------

cm = confusion_matrix(all_labels, all_predictions)

plt.figure(figsize=(6, 6))
plt.imshow(cm, cmap="Blues")

plt.title("Confusion Matrix")
plt.colorbar()

classes = ["NORMAL", "PNEUMONIA"]

plt.xticks(np.arange(2), classes)
plt.yticks(np.arange(2), classes)

plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="black",
            fontsize=12,
        )

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

print("Confusion Matrix saved.")

# -------------------------------
# ROC Curve
# -------------------------------

fpr, tpr, _ = roc_curve(
    all_labels,
    all_probabilities
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    "--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.grid(True)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "roc_curve.png"
    ),
    dpi=300
)

plt.close()

print("ROC Curve saved.")

# -------------------------------
# Precision Recall Curve
# -------------------------------

precision, recall, _ = precision_recall_curve(
    all_labels,
    all_probabilities
)

ap = average_precision_score(
    all_labels,
    all_probabilities
)

plt.figure(figsize=(7, 6))

plt.plot(
    recall,
    precision,
    linewidth=2,
    label=f"AP = {ap:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision Recall Curve")

plt.grid(True)

plt.legend()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "pr_curve.png"
    ),
    dpi=300
)

plt.close()

print("Precision Recall Curve saved.")

# -------------------------------
# Sample Predictions
# -------------------------------

plt.figure(figsize=(12, 12))

indices = random.sample(
    range(len(all_images)),
    min(9, len(all_images))
)

for i, idx in enumerate(indices):

    image = all_images[idx].squeeze().numpy()

    actual = classes[all_labels[idx]]

    predicted = classes[all_predictions[idx]]

    plt.subplot(3, 3, i + 1)

    plt.imshow(image, cmap="gray")

    plt.title(
        f"Actual : {actual}\nPred : {predicted}",
        fontsize=9
    )

    plt.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "predictions.png"
    ),
    dpi=300
)

plt.close()

print("Sample Predictions saved.")

# -------------------------------
# Classification Report
# -------------------------------

report = classification_report(
    all_labels,
    all_predictions,
    target_names=classes,
    digits=4,
    output_dict=False,
)
report_text = cast(str, report)

with open(REPORT_PATH, "w") as f:
    f.write("# Chest X-ray Pneumonia Classification Report\n\n")
    f.write("```text\n")
    f.write(report_text)
    f.write("\n```\n")

print("\nClassification Report")
print("=" * 60)
print(report_text)

print(f"\nClassification report saved to:\n{REPORT_PATH}")

# -------------------------------
# Overall Metrics
# -------------------------------

cm = confusion_matrix(all_labels, all_predictions)

TN = cm[0, 0]
FP = cm[0, 1]
FN = cm[1, 0]
TP = cm[1, 1]

accuracy = (TP + TN) / cm.sum()

precision = TP / (TP + FP) if (TP + FP) > 0 else 0

recall = TP / (TP + FN) if (TP + FN) > 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0
    else 0
)

print("\n")
print("=" * 60)
print("FINAL EVALUATION RESULTS")
print("=" * 60)

print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")
print(f"ROC AUC  : {roc_auc:.4f}")
print(f"PR AUC   : {ap:.4f}")

print("\nGenerated Files")
print("-" * 60)

print(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
print(os.path.join(OUTPUT_DIR, "roc_curve.png"))
print(os.path.join(OUTPUT_DIR, "pr_curve.png"))
print(os.path.join(OUTPUT_DIR, "predictions.png"))
print(REPORT_PATH)

print("\nEvaluation Completed Successfully.")
print("=" * 60)