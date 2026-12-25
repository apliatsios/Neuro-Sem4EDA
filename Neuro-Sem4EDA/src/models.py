import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest

torch.set_num_threads(2)
WIN = 30
FEATS = ["T_amb", "T_oper", "V_in", "I_load"]


def windows(ep, H, mu, sd):
    """All windows of one episode up to failure. Returns (Xw[n,WIN,4], y[n], t_index[n])."""
    X = (ep["X"] - mu) / sd
    end = ep["tf"] if ep["tf"] is not None else len(X)
    if end < WIN: return np.zeros((0, WIN, 4), np.float32), np.zeros(0), np.zeros(0, int)
    Xw = sliding_window_view(X[:end], WIN, axis=0).transpose(0, 2, 1)
    t = np.arange(WIN - 1, end)
    y = np.zeros(len(t)) if ep["tf"] is None else ((ep["tf"] - t) <= H).astype(float)
    return Xw.astype(np.float32), y, t


class RNN(nn.Module):
    def __init__(self, cell="lstm", h=32):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(4, h, batch_first=True)
        self.head = nn.Linear(h, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1]).squeeze(-1)   # logit; sigmoid -> P_anomaly in [0,1]


class TCN(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(4, h, 5, padding=4, dilation=1), nn.ReLU(),
                                 nn.Conv1d(h, h, 5, padding=8, dilation=2), nn.ReLU(),
                                 nn.Conv1d(h, h, 5, padding=16, dilation=4), nn.ReLU())
        self.head = nn.Linear(h, 1)

    def forward(self, x):
        z = self.net(x.transpose(1, 2))[:, :, :x.shape[1]]   # causal crop
        return self.head(z[:, :, -1]).squeeze(-1)


def train_net(model, Xw, y, seed, epochs=10, bs=256):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    X, Y = torch.from_numpy(Xw), torch.from_numpy(y.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); lossf(model(X[idx]), Y[idx]).backward(); opt.step()
    return model.eval()


@torch.no_grad()
def predict_net(model, Xw, bs=4096):
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(Xw[i:i + bs]))).numpy()
                           for i in range(0, len(Xw), bs)]) if len(Xw) else np.zeros(0)


def attribution_cause(model, xw):
    """Gradient x input attribution on one window -> dominant feature -> fault class (XAI baseline)."""
    x = torch.from_numpy(xw[None]).requires_grad_(True)
    model(x).sum().backward()
    a = (x.grad * x).detach().abs().sum(1)[0].numpy()
    return {0: "NON_DESIGN", 1: "THERMAL_DSP", 2: "DROOP_TIMING", 3: "OVERLOAD_LUT"}[int(a.argmax())], a


def summary_feats(Xw):
    """Per-window statistics for Isolation Forest: last value, slope, std per feature."""
    x = np.arange(WIN) - (WIN - 1) / 2
    sl = ((Xw - Xw.mean(1, keepdims=True)) * x[None, :, None]).sum(1) / (x ** 2).sum()
    return np.concatenate([Xw[:, -1], sl, Xw.std(1)], 1)


class IForest:
    def fit(self, Xw, seed):
        self.m = IsolationForest(n_estimators=200, random_state=seed).fit(summary_feats(Xw))
        return self

    def predict(self, Xw):
        if not len(Xw): return np.zeros(0)
        s = -self.m.score_samples(summary_feats(Xw))
        return 1 / (1 + np.exp(-(s - 0.5) * 12))  # monotone squashing to [0,1]; only ranks matter
