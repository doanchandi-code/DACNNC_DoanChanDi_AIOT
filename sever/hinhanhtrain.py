import torch
import matplotlib.pyplot as plt

# Load checkpoint on CPU
ckpt = torch.load("fire_smoke.pt", map_location="cpu", weights_only=False)
results = ckpt.get("train_results")
metrics = ckpt.get("train_metrics", {})

if results and "metrics/mAP50(B)" in results:
    epochs = range(1, len(results["metrics/mAP50(B)"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. mAP Progression
    axes[0, 0].plot(epochs, results["metrics/mAP50(B)"], label="mAP@50", color="#1f77b4", linewidth=2)
    axes[0, 0].plot(epochs, results["metrics/mAP50-95(B)"], label="mAP@50-95", color="#ff7f0e", linewidth=2)
    axes[0, 0].set_title("mAP Progression over Epochs", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    # 2. Precision & Recall
    if "metrics/precision(B)" in results and "metrics/recall(B)" in results:
        axes[0, 1].plot(epochs, results["metrics/precision(B)"], label="Precision", color="#2ca02c", linewidth=2)
        axes[0, 1].plot(epochs, results["metrics/recall(B)"], label="Recall", color="#d62728", linewidth=2)
        axes[0, 1].set_title("Precision and Recall Curves", fontsize=12, fontweight="bold")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Score")
        axes[0, 1].legend()
        axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    # 3. Validation Losses
    for key, label in [("val/box_loss", "Box Loss"), ("val/cls_loss", "Class Loss"), ("val/dfl_loss", "DFL Loss")]:
        if key in results:
            axes[1, 0].plot(epochs, results[key], label=label, linewidth=2)
    axes[1, 0].set_title("Validation Loss Curves", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # 4. Training Losses
    for key, label in [("train/box_loss", "Box Loss"), ("train/cls_loss", "Class Loss"), ("train/dfl_loss", "DFL Loss")]:
        if key in results:
            axes[1, 1].plot(epochs, results[key], label=label, linewidth=2)
    axes[1, 1].set_title("Training Loss Curves", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss")
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=300)
    print("Saved epoch curves to 'training_curves.png'.")

else:
    # Fallback: Plot summary bar charts from best train_metrics if epoch history was stripped
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    metric_labels = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
    metric_values = [
        metrics.get("metrics/precision(B)", 0) * 100,
        metrics.get("metrics/recall(B)", 0) * 100,
        metrics.get("metrics/mAP50(B)", 0) * 100,
        metrics.get("metrics/mAP50-95(B)", 0) * 100,
    ]
    bars1 = axes[0].bar(metric_labels, metric_values, color=["#2ca02c", "#d62728", "#1f77b4", "#ff7f0e"], width=0.55)
    axes[0].set_title("Best Validation Evaluation Metrics (%)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, yval + 1.5, f"{yval:.2f}%", ha="center", fontweight="bold")

    loss_labels = ["Box Loss", "Class Loss", "DFL Loss"]
    loss_values = [
        metrics.get("val/box_loss", 0),
        metrics.get("val/cls_loss", 0),
        metrics.get("val/dfl_loss", 0),
    ]
    bars2 = axes[1].bar(loss_labels, loss_values, color=["#4c72b0", "#dd8452", "#55a868"], width=0.45)
    axes[1].set_title("Best Validation Loss Components", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Loss Value")
    axes[1].set_ylim(0, max(loss_values) * 1.25 if any(loss_values) else 1.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, yval + 0.03, f"{yval:.4f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig("validation_summary.png", dpi=300)
    print("Epoch history was stripped in this checkpoint. Saved summary chart to 'validation_summary.png'.")