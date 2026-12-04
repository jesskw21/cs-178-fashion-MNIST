"""
small convolutional neural network (lecture 13) for fashion-mnist, in pytorch.

used by notebooks/03_neural_nets.ipynb (tuning) and notebooks/04_final_test.ipynb
(final retrain + test). kept here so both notebooks build the exact same network.

run it on a gpu if you can: in colab, runtime > change runtime type > t4 gpu.
it also works on a cpu, just much slower.
"""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.prep import SEED


class SmallCNN(nn.Module):
    """
    two convolution blocks followed by a small fully connected classifier.

    input: a batch of 1 x 28 x 28 grayscale images
    block 1: c1 filters of size 3 x 3 -> relu -> 2 x 2 max pooling   (28 x 28 -> 14 x 14)
    block 2: c2 filters of size 3 x 3 -> relu -> 2 x 2 max pooling   (14 x 14 -> 7 x 7)
    classifier: flatten -> dropout -> 128 hidden units -> relu -> dropout -> 10 class scores

    each filter learns to detect a small local pattern (an edge, a corner, a strap)
    anywhere in the image, which is what the other models can't do.
    dropout randomly zeroes units during training, a form of regularization.
    """

    def __init__(self, c1=32, c2=64, dropout=0.25):
        super().__init__()
        self.features = nn.Sequential(
            # padding=1 keeps the image size the same after a 3 x 3 filter
            nn.Conv2d(1, c1, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(c2 * 7 * 7, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_device():
    """uses the gpu if there is one (colab with a gpu runtime), otherwise the cpu."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _to_tensor(X):
    # our data is stored as flat rows of 784 pixels. a cnn needs (batch, channels, height, width)
    return torch.tensor(np.asarray(X).reshape(-1, 1, 28, 28), dtype=torch.float32)


def predict(model, X, batch_size=2000):
    """class predictions (0 to 9) for flat pixel rows X."""
    dev = next(model.parameters()).device
    model.eval()  # turns dropout off
    out = []
    with torch.no_grad():
        Xt = _to_tensor(X)
        for i in range(0, len(Xt), batch_size):
            out.append(model(Xt[i:i + batch_size].to(dev)).argmax(dim=1).cpu().numpy())
    return np.concatenate(out)


def accuracy(model, X, y):
    return float((predict(model, X) == np.asarray(y)).mean())


def train_cnn(X_train, y_train, X_val=None, y_val=None, c1=32, c2=64, dropout=0.25,
              lr=1e-3, epochs=15, batch_size=128, seed=SEED, verbose=True):
    """
    trains SmallCNN with the adam optimizer and cross-entropy loss.

    if validation data is given, accuracy is checked after every epoch and the
    weights from the best epoch are kept at the end (early stopping). the returned
    history table has train and validation accuracy per epoch, for the training curve plot.

    if no validation data is given (the final retrain on train + validation), it simply
    trains for exactly `epochs` epochs. use the best epoch count found during tuning.
    """
    # fix every source of randomness so runs are repeatable (gpu results can still differ very slightly)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = get_device()
    model = SmallCNN(c1, c2, dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    Xt, yt = _to_tensor(X_train), torch.tensor(np.asarray(y_train), dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    history, best_acc, best_state, best_epoch = [], -1.0, None, epochs

    for ep in range(1, epochs + 1):
        model.train()  # turns dropout on
        # shuffle the training set every epoch, then take one gradient step per mini-batch
        perm = torch.randperm(len(yt), generator=gen)
        total_loss = 0.0
        for i in range(0, len(yt), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)

        row = {"epoch": ep, "loss": total_loss / len(yt), "train_acc": accuracy(model, X_train, y_train)}
        if X_val is not None:
            row["val_acc"] = accuracy(model, X_val, y_val)
            # remember the weights from the epoch with the best validation accuracy
            if row["val_acc"] > best_acc:
                best_acc, best_epoch = row["val_acc"], ep
                best_state = copy.deepcopy(model.state_dict())
        history.append(row)
        if verbose:
            print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))

    if best_state is not None:
        model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    hist.attrs["best_epoch"] = best_epoch
    return model, hist
