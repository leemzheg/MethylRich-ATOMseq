# -*- coding: UTF-8 -*-
"""CNN model and single-fold training with inner-validation early stopping."""
import os

import numpy as np

def require_torch():
    try:
        import torch
    except ImportError:
        raise SystemExit("这台机器没装 PyTorch，先装 torch（CPU 版即可）")
    return torch


def focal_loss(logits, targets, alpha=0.6, gamma=1.5):
    torch = require_torch()
    import torch.nn.functional as F
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    pt = prob * targets + (1 - prob) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - pt) ** gamma * bce).mean()


def init_weights(module):
    import torch.nn as nn
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1.0)
        nn.init.constant_(module.bias, 0.0)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        nn.init.constant_(module.bias, 0.0)


def build_model(n_channel, device, seed, widths=(16, 32, 64, 128), dropout=0.05):
    torch = require_torch()
    import torch.nn as nn
    torch.manual_seed(seed)

    def conv_block(in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )

    layers = [conv_block(n_channel, widths[0])]
    for in_c, out_c in zip(widths[:-1], widths[1:]):
        layers.append(conv_block(in_c, out_c))
    layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
               nn.Linear(widths[-1], 1)]
    model = nn.Sequential(*layers)
    model.apply(init_weights)
    return model.to(device)


def compute_loss(logits, targets, opts, pos_weight):
    torch = require_torch()
    if opts.get("loss", "bce") == "focal":
        return focal_loss(logits, targets)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight)


def predict_proba(model, X, device):
    torch = require_torch()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X.to(device))).cpu().numpy().ravel()


def train_one_fold(X_train, y_train, X_valid, y_valid, opts, outdir=None):
    """一个折：内层早停；返回外层验证/内层概率、最优轮与状态。"""
    torch = require_torch()
    from torch.utils.data import DataLoader, TensorDataset
    from .data import standardize_by_channel
    from .metrics import roc_auc

    torch.manual_seed(opts["seed"])
    np.random.seed(opts["seed"])
    device = opts["device"]
    y_train = np.asarray(y_train).astype(int)
    inner_frac = float(opts.get("inner_frac", 0.0) or 0.0)

    inner_index = None
    if inner_frac > 0 and len(y_train) >= 20:
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y_train))
        fit_idx, es_idx = train_test_split(
            idx, test_size=inner_frac, stratify=y_train,
            random_state=int(opts["seed"]) * 1000 + int(opts.get("fold", 0)))
        fit_idx, es_idx = np.sort(fit_idx), np.sort(es_idx)
        X_fit, y_fit = X_train[fit_idx], y_train[fit_idx]
        X_es, y_es = X_train[es_idx], y_train[es_idx]
        inner_index = es_idx
    else:
        X_fit, y_fit = X_train, y_train
        X_es, y_es = X_valid, y_valid

    X_fit, X_es, X_valid = standardize_by_channel(X_fit, [X_es, X_valid])
    train_set = TensorDataset(torch.from_numpy(X_fit).float(),
                              torch.from_numpy(y_fit).float())
    train_iter = DataLoader(train_set, batch_size=opts["batch_size"], shuffle=True)

    pos = float(y_fit.sum())
    neg = float(len(y_fit) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32).to(device)

    model = build_model(X_fit.shape[1], device, opts["seed"],
                        widths=opts.get("widths", (16, 32, 64, 128)),
                        dropout=opts.get("dropout", 0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts["lr"],
                                  weight_decay=opts["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=opts["epochs"], eta_min=1e-6)
    es_x = torch.from_numpy(X_es).float()
    es_y_t = torch.from_numpy(y_es).float().unsqueeze(1).to(device)
    valid_x = torch.from_numpy(X_valid).float()

    best_auc, best_loss, best_epoch = -1.0, float("inf"), 0
    best_es_prob = best_train_prob = best_state = None
    history, counter = [], 0

    for epoch in range(1, opts["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in train_iter:
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = compute_loss(model(xb), yb, opts, pos_weight)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * xb.shape[0]
        train_loss = total / len(train_set)

        model.eval()
        with torch.no_grad():
            train_x = torch.from_numpy(X_fit).float().to(device)
            train_prob = torch.sigmoid(model(train_x)).cpu().numpy().ravel()
            logits = model(es_x.to(device))
            es_loss = float(compute_loss(logits, es_y_t, opts, pos_weight).item())
            es_prob = torch.sigmoid(logits).cpu().numpy().ravel()

        auc = roc_auc(y_es, es_prob)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                        "es_loss": round(es_loss, 4), "es_auc": round(float(auc), 4)})
        scheduler.step()

        better = auc > best_auc + 1e-6
        if not better and abs(auc - best_auc) <= 1e-6 and es_loss < best_loss:
            better = True
        if better:
            best_auc, best_loss, best_epoch = auc, es_loss, epoch
            best_es_prob, best_train_prob = es_prob, train_prob
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1
            if opts.get("patience") and counter >= opts["patience"]:
                break

    if best_state is not None and outdir and opts.get("save_models", True):
        os.makedirs(outdir, exist_ok=True)
        torch.save(best_state, os.path.join(outdir, "model.%s.pth" % opts["tag"]))

    valid_prob = None
    if best_state is not None:
        model.load_state_dict(best_state)
        valid_prob = predict_proba(model, valid_x, device)

    return {"prob": valid_prob, "inner_prob": best_es_prob,
            "inner_y": np.asarray(y_es), "inner_index": inner_index,
            "train_prob": best_train_prob, "auc": best_auc, "loss": best_loss,
            "epoch": best_epoch, "state": best_state, "history": history,
            "model": model}
