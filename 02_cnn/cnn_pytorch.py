"""
A small CNN in PyTorch, compared with an MLP on the same images.

Task (dummy data): 16x16 noisy images containing ONE shape at a random
position: a horizontal bar, a vertical bar, or a diagonal line.
Because the position is random, the model must recognise the shape anywhere.
That is exactly what convolution + weight sharing is good at.

Run:  python 02_cnn/cnn_pytorch.py
Outputs: outputs/cnn_samples.png, outputs/cnn_learned_filters.png
"""

from pathlib import Path

import torch
import torch.nn as nn

torch.manual_seed(0)
OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)

SIZE, BAR = 16, 6
CLASSES = ["horizontal", "vertical", "diagonal"]


def make_batch(n):
    imgs = torch.randn(n, 1, SIZE, SIZE) * 0.4         # background noise
    labels = torch.randint(0, 3, (n,))
    for k in range(n):
        r, c = torch.randint(0, SIZE - BAR, (2,)).tolist()
        if labels[k] == 0:
            imgs[k, 0, r, c:c + BAR] += 1.5
        elif labels[k] == 1:
            imgs[k, 0, r:r + BAR, c] += 1.5
        else:
            for d in range(BAR):
                imgs[k, 0, r + d, c + d] += 1.5
    return imgs, labels


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # (B, 8, 16, 16)  8 learned 3x3 filters
            nn.ReLU(),
            nn.MaxPool2d(2),                             # (B, 8, 8, 8)
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # (B, 16, 8, 8)  combines first-layer features
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(1),                     # (B, 16, 1, 1)  "was this feature found ANYWHERE?"
        )
        self.classifier = nn.Linear(16, 3)               # a tiny FFN head

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                                # 16x16 -> 256 numbers, spatial layout lost
            nn.Linear(SIZE * SIZE, 64), nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.net(x)


N_TRAIN = 300
train_x, train_y = make_batch(N_TRAIN)                 # a small, FIXED training set (like real life)


def train(model, steps=800):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_TRAIN, (64,))
        x, y = train_x[idx], train_y[idx]
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        train_acc = (model(train_x).argmax(1) == train_y).float().mean().item()
        x, y = make_batch(2000)                        # NEW images, shapes at new positions
        test_acc = (model(x).argmax(1) == y).float().mean().item()
    return train_acc, test_acc


n_params = lambda m: sum(p.numel() for p in m.parameters())
cnn, mlp = SmallCNN(), MLP()
print(f"CNN parameters: {n_params(cnn):>6}")
print(f"MLP parameters: {n_params(mlp):>6}\n")

print(f"Training both on the same {N_TRAIN} images, testing on 2000 new ones:")
for name, model in [("CNN", cnn), ("MLP", mlp)]:
    tr, te = train(model)
    print(f"  {name}: train acc {tr:.2%}   test acc {te:.2%}")
print("The CNN uses far fewer parameters and generalises better, because it re-uses the")
print("same small filters at every position instead of learning each position separately.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = make_batch(8)
    fig, axes = plt.subplots(1, 8, figsize=(12, 2))
    for ax, img, lab in zip(axes, x, y):
        ax.imshow(img[0], cmap="gray"); ax.set_title(CLASSES[lab], fontsize=8); ax.axis("off")
    fig.savefig(OUT / "cnn_samples.png", dpi=120, bbox_inches="tight")

    filters = cnn.features[0].weight.detach()[:, 0]      # (8, 3, 3)
    fig, axes = plt.subplots(1, 8, figsize=(12, 2))
    for i, ax in enumerate(axes):
        ax.imshow(filters[i], cmap="bwr"); ax.set_title(f"filter {i}", fontsize=8); ax.axis("off")
    fig.suptitle("First-layer filters learned by the CNN (look for line / edge detectors)")
    fig.savefig(OUT / "cnn_learned_filters.png", dpi=120, bbox_inches="tight")
    print(f"\nSaved plots to {OUT}/cnn_samples.png and cnn_learned_filters.png")
except ImportError:
    print("matplotlib not installed, skipping plots")
