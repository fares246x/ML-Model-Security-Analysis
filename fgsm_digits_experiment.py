"""Adversarial Machine Learning homework: a reproducible FGSM experiment.

Dataset: scikit-learn's built-in handwritten Digits (8x8, 1797 samples), NOT MNIST.
Dependencies: numpy, matplotlib, scikit-learn, torch.
Run: python fgsm_digits_experiment.py
Outputs: results.json, accuracy_vs_epsilon.png, fgsm_examples.png, model_weights.pth
"""


from __future__ import annotations
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
EPOCHS = 25
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPSILONS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30]
OUT = Path(__file__).resolve().parent


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64), nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


def fgsm_attack(model, images, labels, epsilon):
    """Untargeted white-box FGSM: x_adv=clip(x + eps * sign(dLoss/dx))."""
    if epsilon == 0:
        return images.clone()
    x = images.clone().detach().requires_grad_(True)
    loss = nn.functional.cross_entropy(model(x), labels)
    gradient = torch.autograd.grad(loss, x)[0]
    return (x + epsilon * gradient.sign()).clamp(0, 1).detach()


def evaluate(model, images, labels, epsilon):
    model.eval()
    adv = fgsm_attack(model, images, labels, epsilon)
    with torch.no_grad():
        clean_pred = model(images).argmax(dim=1)
        adv_pred = model(adv).argmax(dim=1)
    correct_clean = clean_pred.eq(labels)
    success = correct_clean & adv_pred.ne(labels)
    clean_count = int(correct_clean.sum().item())
    return {
        "epsilon": epsilon,
        "accuracy_percent": round(100 * adv_pred.eq(labels).float().mean().item(), 2),
        "attack_success_on_originally_correct_percent": round(
            100 * int(success.sum().item()) / clean_count, 2
        ) if clean_count else 0,
        "successful_attacks": int(success.sum().item()),
        "originally_correct": clean_count,
    }, adv, adv_pred, correct_clean


def main():
    set_seed()
    raw = load_digits()
    # Pixels originally range 0..16; scale them to 0..1 for FGSM epsilon.
    pixels = (raw.images.astype(np.float32) / 16.0)[:, None, :, :]
    x_train, x_test, y_train, y_test = train_test_split(
        pixels, raw.target.astype(np.int64), test_size=0.2,
        random_state=SEED, stratify=raw.target
    )
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    x_test_t = torch.from_numpy(x_test)
    y_test_t = torch.from_numpy(y_test)

    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    print("Training CNN on scikit-learn Digits (8x8), NOT MNIST...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
        history.append(round(running / len(train_ds), 5))
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:2d}/{EPOCHS}  train loss={history[-1]:.4f}")

    results = []
    for epsilon in EPSILONS:
        row, _, _, _ = evaluate(model, x_test_t, y_test_t, epsilon)
        results.append(row)
        print(f"eps={epsilon:.2f} test accuracy={row['accuracy_percent']:.2f}% "
              f"attack success (initially correct)={row['attack_success_on_originally_correct_percent']:.2f}%")

    summary = {
        "dataset": "scikit-learn Digits 8x8 (NOT MNIST)",
        "samples_total": len(raw.images),
        "train_size": len(x_train),
        "test_size": len(x_test),
        "seed": SEED,
        "model": "small convolutional neural network (CNN)",
        "attack": "untargeted, white-box FGSM; pixel range [0,1]",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "train_loss_final": history[-1],
        "results": results,
        "note": "Accuracy and attack-success metrics are from this run, not the Goodfellow paper.",
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), OUT / "model_weights.pth")

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(EPSILONS, [r["accuracy_percent"] for r in results], "o-", lw=2.8, color="#137F8C", markersize=8)
    ax.set_ylim(0, 105)
    ax.set_xlabel("FGSM perturbation strength (epsilon)", fontsize=11)
    ax.set_ylabel("Test accuracy (%)", fontsize=11)
    ax.set_title("CNN accuracy under FGSM attack", loc="left", fontsize=16, weight="bold")
    ax.grid(axis="y", alpha=0.2)
    for r in results:
        ax.annotate(f"{r['accuracy_percent']:.1f}%", (r["epsilon"],r["accuracy_percent"]),
                    textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_vs_epsilon.png", dpi=175, facecolor="white")
    plt.close(fig)

    epsilon_example = 0.20
    _, adv, pred_adv, correct_clean = evaluate(model, x_test_t, y_test_t, epsilon_example)
    with torch.no_grad():
        pred_clean = model(x_test_t).argmax(dim=1)
    changed = torch.where(correct_clean & pred_adv.ne(y_test_t))[0].tolist()
    chosen = changed[:5] if len(changed) >= 5 else list(range(5))
    fig, axes = plt.subplots(2, 5, figsize=(11.2, 6.3))
    for j, i in enumerate(chosen):
        axes[0, j].imshow(x_test[i, 0], cmap="gray", interpolation="nearest", vmin=0, vmax=1)
        axes[0, j].set_title(f"True {int(y_test_t[i])} | Pred {int(pred_clean[i])}", fontsize=10)
        axes[1, j].imshow(adv[i, 0].numpy(), cmap="gray", interpolation="nearest", vmin=0, vmax=1)
        axes[1, j].set_title(f"Attacked | Pred {int(pred_adv[i])}", fontsize=10)
        for row in (0, 1):
            axes[row, j].set_xticks([])
            axes[row, j].set_yticks([])
    fig.suptitle(f"Original vs. FGSM-adversarial digits (epsilon={epsilon_example})", fontsize=14, weight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91), h_pad=2.1, w_pad=0.8)
    fig.savefig(OUT / "fgsm_examples.png", dpi=175, facecolor="white")
    plt.close(fig)
    print("Saved results.json, charts, model_weights.pth")


if __name__ == "__main__":
    main()
