import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
from paths import resolve_run_results_dir
from metrics_plot_utils import latest_run_metrics, read_jagged_csv

DASHBOARD_DIR = os.path.join(BASE_DIR, "dashboard")
COMPARISONS_DIR = os.path.join(DASHBOARD_DIR, "comparisons")
os.makedirs(COMPARISONS_DIR, exist_ok=True)

configs = {
    "Pure (FP32)": "a_pure",
    "Quantized (INT8)": "b_quantized",
    "Quantized + DP": "c_dp"
}


def resolve_metrics_path(suffix):
    filename = f"metrics_{suffix}.csv"
    active_path = os.path.join(str(resolve_run_results_dir(suffix)), filename)
    if os.path.exists(active_path):
        return active_path

    # An active run may not contain metrics for this mode; use its legacy CSV if available.
    legacy_path = os.path.join(DASHBOARD_DIR, "results", suffix, filename)
    if os.path.exists(legacy_path):
        return legacy_path
    return active_path


def add_value_labels(rounds, values, color, offset, percentage=False):
    for round_num, value in zip(rounds, values):
        value_label = f"{value:.1f}%" if percentage else f"{value:.3f}"
        plt.annotate(
            value_label,
            (round_num, value),
            textcoords="offset points",
            xytext=offset,
            ha="center",
            va="bottom" if offset[1] >= 0 else "top",
            fontsize=7,
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.5},
        )


def select_comparison_rounds(metrics, suffix):
    if suffix == "c_dp":
        source_rounds = [1, 2, 3, 4, 5, 6, 12, 13, 14, 15]
        return metrics[metrics['Round'].isin(source_rounds)]
    return metrics[metrics['Round'].between(1, 10)]


# 1. Global Accuracy Comparison
plt.figure(figsize=(10, 6))
has_data = False
for label, suffix in configs.items():
    metrics_path = resolve_metrics_path(suffix)
    if os.path.exists(metrics_path):
        df = pd.read_csv(metrics_path)
        if 'Round' in df.columns and 'Accuracy' in df.columns:
            df = latest_run_metrics(df)
            df = select_comparison_rounds(df, suffix)

            plot_rounds = range(1, len(df) + 1)
            accuracy_percent = df['Accuracy'] * 100
            (line,) = plt.plot(
                plot_rounds,
                accuracy_percent,
                marker='o',
                label=label,
            )
            offset = {
                "Pure (FP32)": (0, 9),
                "Quantized (INT8)": (0, -12),
                "Quantized + DP": (0, 9),
            }[label]
            add_value_labels(
                plot_rounds,
                accuracy_percent,
                line.get_color(),
                offset,
                percentage=True,
            )
            has_data = True
if has_data:
    plt.title("Global Accuracy Comparison (10 Selected Rounds)")
    plt.xlabel("Selected Round Index")
    plt.ylabel("Accuracy (%)")
    plt.xlim(0.5, 10.5)
    plt.xticks(range(1, 11))
    plt.grid(True)
    plt.legend(loc="best")
    accuracy_path = os.path.join(COMPARISONS_DIR, "accuracy_comparison.png")
    plt.savefig(accuracy_path, dpi=300)
    plt.savefig(
        os.path.splitext(accuracy_path)[0] + ".pdf",
        format="pdf",
        dpi=300,
    )
plt.close()

# 2. Global Loss Comparison
plt.figure(figsize=(10, 6))
has_data = False
for label, suffix in configs.items():
    metrics_path = resolve_metrics_path(suffix)
    if os.path.exists(metrics_path):
        df = pd.read_csv(metrics_path)
        if 'Round' in df.columns and 'Loss' in df.columns:
            df = latest_run_metrics(df)
            df = select_comparison_rounds(df, suffix)
            plot_rounds = range(1, len(df) + 1)
            (line,) = plt.plot(
                plot_rounds,
                df['Loss'],
                marker='x',
                label=label,
            )
            offset = {
                "Pure (FP32)": (0, -12),
                "Quantized (INT8)": (0, 9),
                "Quantized + DP": (0, -12),
            }[label]
            add_value_labels(plot_rounds, df['Loss'], line.get_color(), offset)
            has_data = True
if has_data:
    plt.title("Global Loss Comparison (10 Selected Rounds)")
    plt.xlabel("Selected Round Index")
    plt.ylabel("Loss")
    plt.xlim(0.5, 10.5)
    plt.xticks(range(1, 11))
    plt.grid(True)
    plt.legend(loc="best")
    loss_path = os.path.join(COMPARISONS_DIR, "loss_comparison.png")
    plt.savefig(loss_path, dpi=300)
    plt.savefig(
        os.path.splitext(loss_path)[0] + ".pdf",
        format="pdf",
        dpi=300,
    )
plt.close()

# # 3. Payload Size Bar Chart
# plt.figure(figsize=(10, 6))
# labels = []
# payloads = []
# for label, suffix in configs.items():
#     # Load hospital CSVs
#     results_dir = os.path.join(DASHBOARD_DIR, "results", suffix)
#     total_payload = 0
#     count = 0
#     if os.path.exists(results_dir):
#         for f in os.listdir(results_dir):
#             if f.startswith("Hospital_") and f.endswith(".csv"):
#                 # Read without header to avoid multi-index issues with jagged rows (15 cols vs 9 cols)
#                 df = pd.read_csv(os.path.join(results_dir, f), header=None, skiprows=1)
                
#                 # Filter for training rows only (which have >9 columns)
#                 if 10 in df.columns:
#                     df_train = df[df[10].notna()]
                    
#                     # Col 5 = FP32 payload MB, Col 7 = INT8 payload MB
#                     if "quantized" in suffix:
#                         s = pd.to_numeric(df_train[7], errors='coerce')
#                     else:
#                         s = pd.to_numeric(df_train[5], errors='coerce')
                        
#                     mean_val = s.mean()
#                     if pd.notna(mean_val):
#                         total_payload += mean_val
#                     count += 1
#     if count > 0:
#         labels.append(label)
#         payloads.append(total_payload / count)

# if labels:
#     plt.bar(labels, payloads, color=['blue', 'orange', 'green'][:len(labels)])
#     plt.title("Average Communication Payload per Client")
#     plt.ylabel("Payload Size (MB)")
#     plt.grid(axis='y')
#     plt.savefig(os.path.join(COMPARISONS_DIR, "payload_comparison.png"))
# plt.close()
# 3. Payload Size Bar Chart
plt.figure(figsize=(10, 6))
labels = []
payloads = []

for label, suffix in configs.items():
    
    results_dir = os.path.join(DASHBOARD_DIR, "results", suffix)
    total_payload = 0
    count = 0

    if os.path.exists(results_dir):
        for f in os.listdir(results_dir):
            
            if f.startswith("Hospital_") and f.endswith(".csv"):

                df = read_jagged_csv(os.path.join(results_dir, f))

                # Filter training rows
                if 10 in df.columns:
                    df_train = df[df[10].notna()]

                    # Col 5 = FP32 payload MB
                    # Col 7 = INT8 payload MB
                    if suffix in ["b_quantized", "c_dp"]:
                        s = pd.to_numeric(
                            df_train[7],
                            errors='coerce'
                        )
                    else:
                        s = pd.to_numeric(
                            df_train[5],
                            errors='coerce'
                        )

                    mean_val = s.mean()

                    if pd.notna(mean_val):
                        total_payload += mean_val

                    count += 1

    if count > 0:
        labels.append(label)
        payloads.append(total_payload / count)


if labels:
    plt.bar(
        labels,
        payloads,
        color=['blue', 'orange', 'green'][:len(labels)]
    )

    plt.title("Average Communication Payload per Client")
    plt.ylabel("Payload Size (MB)")
    plt.grid(axis='y')

    plt.savefig(
        os.path.join(
            COMPARISONS_DIR,
            "payload_comparison.png"
        )
    )

plt.close()
print(f"Comparison graphs generated in {COMPARISONS_DIR}")
