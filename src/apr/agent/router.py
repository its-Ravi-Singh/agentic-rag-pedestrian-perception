import torch
from torch import nn


class Router(nn.Module):
    # small mlp, 8 sigmoids not softmax because each adapter is its own yes/no

    def __init__(self, d_in, n_out=8, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, n_out),
        )
        # input scaling, set from the train set in train_router
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


def train_router(X, Y, Xv, Yv, epochs=40, lr=1e-3, bs=256, seed=0):
    torch.manual_seed(seed)
    X, Y = torch.from_numpy(X), torch.from_numpy(Y)
    Xv, Yv = torch.from_numpy(Xv), torch.from_numpy(Yv)

    model = Router(X.shape[1], Y.shape[1])
    # cls values and our small features are on very different scales
    model.mu.copy_(X.mean(0))
    model.sd.copy_(X.std(0).clamp_min(1e-4))
    # most targets are 0 so give the 1s more weight
    pos = Y.mean(0)
    pw = ((1 - pos) / (pos + 1e-6)).clamp(1, 20)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best, best_state, hist = 1e9, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]
            loss = loss_fn(model(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv), Yv).item()
        hist.append(v)
        if v < best:
            best = v
            best_state = {k: t.clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def mask_accuracy(model, X, Y, thr=0.5):
    # exact match and per bit error vs the target masks
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(X))).numpy() > thr
    exact = float((p == (Y > 0.5)).all(axis=1).mean())
    hamming = float((p != (Y > 0.5)).mean())
    return exact, hamming


def save_router(model, path, thr=0.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "d_in": model.net[0].in_features, "thr": thr}, path)


def load_router(path):
    ck = torch.load(path, weights_only=False)
    model = Router(ck["d_in"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck.get("thr", 0.5)
