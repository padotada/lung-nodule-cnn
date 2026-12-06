import time, argparse
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from medmnist import NoduleMNIST3D

def make_model():
    def block(cin, cout, pool=True):
        layers = [nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU()]
        if pool: layers.append(nn.MaxPool3d(2))
        return layers
    return nn.Sequential(
        *block(1, 16), *block(16, 32), *block(32, 64, pool=False),
        nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(64, 1),
    )

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        logits = model(x.float().to(device)).squeeze(1)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.squeeze(1).numpy())
    return np.concatenate(ys), np.concatenate(probs)

def train(lr, epochs, seed, batch_size=32, patience=10):
    start = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = NoduleMNIST3D(split="train", download=True, size=28)
    val_ds   = NoduleMNIST3D(split="val",   download=True, size=28)
    test_ds  = NoduleMNIST3D(split="test",  download=True, size=28)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=64)
    test_dl  = DataLoader(test_ds,  batch_size=64)

    model = make_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # class weight: upweight the rarer class (malignant is label 1)
    labels = train_ds.labels.squeeze()
    pos_weight = torch.tensor((labels == 0).sum() / (labels == 1).sum(), dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_auc, best_state, bad_epochs = -1, None, 0
    start = time.time()
    for epoch in range(epochs):
        model.train()
        total = 0
        for x, y in train_dl:
            x, y = x.float().to(device), y.squeeze(1).float().to(device)
            optimizer.zero_grad()
            loss = criterion(model(x).squeeze(1), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        val_y, val_p = predict(model, val_dl, device)
        val_auc = roc_auc_score(val_y, val_p)
        print(f"epoch {epoch+1}: train loss {total/len(train_ds):.4f}, val AUC {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc, bad_epochs = val_auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience: break
    train_time = time.time() - start

    model.load_state_dict(best_state)
    torch.save(best_state, f"model_3d_seed{seed}.pt")
    val_y, val_p = predict(model, val_dl, device)
    test_y, test_p = predict(model, test_dl, device)
    np.savez(f"models/preds_3d_seed{seed}.npz", model="3d", seed=seed, lr=lr,
             val_y=val_y, val_prob=val_p, test_y=test_y, test_prob=test_p,
             n_params=n_params, train_time=train_time)
    print(f"best val AUC {best_auc:.4f}, params {n_params}, time {train_time:.0f}s")
    tr_time = time.time() - start
    print(f"\nTrained for {tr_time} seconds.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.lr, a.epochs, a.seed)