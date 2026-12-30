'''fit.py: loads the features made by feat.py and holds the parts the opponent models share. Imported by rich.py.'''
import sys, os, json, re, math, time
import numpy as np, torch
torch.set_num_threads(int(os.environ.get('T', 3))); torch.manual_seed(1); rng = np.random.default_rng(1)
M = json.load(open(sys.argv[1], encoding='utf-8')); D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feat')
ids = sorted((k for k in M if os.path.exists(f'{D}/{k}.npz')), key=int); names = sorted({M[k]['opp'] for k in ids}, key=lambda o: -[M[k]['rt'] for k in ids if M[k]['opp'] == o][-1])
oi = {o: i for i, o in enumerate(names)}; rt = np.array([[M[k]['rt'] for k in ids if M[k]['opp'] == o][-1] for o in names], float)
R = [np.load(f'{D}/{k}.npz')['r'] for k in ids]; X = np.concatenate(R); who = np.concatenate([np.full(len(r), oi[M[k]['opp']]) for k, r in zip(ids, R)]); mi = np.concatenate([np.full(len(r), i) for i, r in enumerate(R)])
print(len(ids), 'matches', len(names), 'opponents', len(X), 'decisions; 1800+:', int((rt >= 1800).sum()), 'opponents')
def style(mask):                         # fold to bets, bet, raise, strength when betting: each opponent against the rest, held back by 100 decisions
    x, w = X[mask], who[mask]; po = x[:, 0] > 0; op = po & (x[:, 1] < 2); fa = po & (x[:, 1] >= 2); n = len(names); c = lambda m, v=None: np.bincount(w[m], v, n)
    q = [(c(fa & (x[:, 3] == 0)), c(fa)), (c(op & (x[:, 3] == 2)), c(op)), (c(fa & (x[:, 3] == 2)), c(fa)), (c(op & (x[:, 3] == 2), x[op & (x[:, 3] == 2), 2]), c(op & (x[:, 3] == 2)))]
    raw = np.stack([(a + 100 * a.sum() / b.sum()) / (b + 100) for a, b in q], 1); seen = q[0][1] > 0; mu, sd = raw[seen].mean(0), raw[seen].std(0)
    return np.concatenate([np.clip((raw - mu) / sd, -2.5, 2.5), ((np.clip(rt, 1000, 2000) - 1650) / 250)[:, None]], 1).astype(np.float32)
def inputs(x, sx):
    e = x[:, 2:3]; return np.concatenate([e, e * e, np.maximum(0, e - .7) * 3, np.maximum(0, .3 - e) * 3, x[:, 6:17], sx, x[:, 17:19]], 1).astype(np.float32)
class Net(torch.nn.Module):
    def __init__(s, nh): super().__init__(); s.a = torch.nn.Linear(22, nh); s.b = torch.nn.Linear(nh, 3)
    def forward(s, x, f): o = s.b(torch.tanh(s.a(x))); return o.masked_fill(torch.stack([~f, ~f & False, ~f & False], 1), -1e9)
def train(st, mask, ST_, nh, wd, ep, wt):
    m = np.where(mask & (X[:, 0] == st))[0]; x = torch.tensor(inputs(X[m], ST_[who[m]])); y = torch.tensor(X[m, 3].astype(int)); f = torch.tensor(X[m, 5] > 0); w = torch.tensor(wt[who[m]].astype(np.float32))
    net = Net(nh); opt = torch.optim.Adam(net.parameters(), lr=4e-3); B = 1024; N = len(m); T = ep * (N // B); k = 0
    for _ in range(ep):
        p = torch.randperm(N)
        for i in range(0, N - B + 1, B):
            j = p[i:i + B]; k += 1
            for g in opt.param_groups: g['lr'] = 4e-3 * (1 - k / T) + 2e-5
            L = (torch.nn.functional.cross_entropy(net(x[j], f[j]), y[j], reduction='none') * w[j]).mean() + wd * sum((q * q).sum() for q in net.parameters()); opt.zero_grad(); L.backward(); opt.step()
    return net
def loss(net, st, mask, ST_):
    m = np.where(mask & (X[:, 0] == st))[0]
    with torch.no_grad(): return float(torch.nn.functional.cross_entropy(net(torch.tensor(inputs(X[m], ST_[who[m]])), torch.tensor(X[m, 5] > 0)), torch.tensor(X[m, 3].astype(int))))
wt = np.where(rt >= 1700, 1., np.where(rt >= 1500, .5, .2))
