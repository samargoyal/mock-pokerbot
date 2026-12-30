'''rich.py <matches.json> [export.bin]: opponent model that sees the whole hand (type, draws, earlier strength), with a profile per opponent and bet sizes.
Without export: error on unseen matches. One hidden layer of clipped sums, so the C trainer can add up the parts for hand, situation and opponent.'''
from fit import *
CE = torch.nn.functional.cross_entropy; t0 = time.time(); Z_ = [np.load(f'{D}3/{k}.npz') for k in ids]; G = np.concatenate([z['r'] for z in Z_]); NE = 12
CUT = {0: [.77, 1.3, 2.44], 1: [.65, 1.5], 2: [.65, 1.5], 3: [.65, 1.5]}
def hand(st, x, g):          # x: row of feat, g: extra facts
    e = x[:, 2:3]; p = lambda v, a, k: np.maximum(0, v - a) * k
    if st == 0: return np.concatenate([e, p(e, .55, 4), p(.45, e, 4), g[:, :5], p(g[:, :1], .75, 4), g[:, 3:4] * g[:, :1], g[:, 2:3] * g[:, :1]], 1).astype(np.float32)
    return np.concatenate([e, e * e, p(e, .7, 3), p(.3, e, 3), g[:, 0:1], g[:, 1:2], p(g[:, 1:2], .8, 4), g[:, 2:3], p(g[:, 2:3], .8, 4), np.eye(6)[np.minimum(5, np.round(g[:, 3] * 4).astype(int))], np.eye(4)[np.minimum(3, np.round(g[:, 4] * 4).astype(int))], g[:, 5:6], g[:, 8:9], g[:, 6:7], p(g[:, 6:7], .8, 4), g[:, 7:8]], 1).astype(np.float32)
def situ(st, x):
    c = x[:, 6:19].copy()
    if st == 0: c[:, 1] = np.minimum(6, np.exp(x[:, 9]) - 1); return np.concatenate([np.eye(7)[x[:, 1].astype(int)][:, :6], c[:, :6]], 1).astype(np.float32)
    return np.concatenate([c, np.eye(7)[x[:, 1].astype(int)]], 1).astype(np.float32)
def label(st, x): a = x[:, 3].astype(int); return np.where(a < 2, a, 2 + np.where(x[:, 4] == 99, len(CUT[st]) + 1, np.digitize(x[:, 4], CUT[st])))
class Rich(torch.nn.Module):
    def __init__(s, nin, nh, no): super().__init__(); s.a = torch.nn.Linear(nin + NE, nh); s.b = torch.nn.Linear(nh, no); s.e = torch.nn.Embedding(len(names), NE); torch.nn.init.normal_(s.e.weight, std=.01)
    def forward(s, x, f, w): o = s.b(torch.relu(s.a(torch.cat([x, s.e(w)], 1)))); return torch.cat([o[:, :1].masked_fill(~f[:, None], -1e9), o[:, 1:]], 1)
def data(st, m, S0): return torch.tensor(np.concatenate([hand(st, X[m], G[m]), situ(st, X[m]), S0[who[m]]], 1)), torch.tensor(X[m, 5] > 0), torch.tensor(who[m]), torch.tensor(label(st, X[m]))
def fitr(st, mask, S0, nh=64, ep=12, we=5e-3, wd=2e-6, seed=1):
    m = np.where(mask & (X[:, 0] == st))[0]; x, f, w, y = data(st, m, S0); q = torch.tensor(wt[who[m]].astype(np.float32)); torch.manual_seed(seed); n = Rich(x.shape[1], nh, 3 + len(CUT[st]) + 1); opt = torch.optim.Adam(n.parameters(), lr=3e-3); B = 1024; N = len(m); T = ep * (N // B); k = 0
    for _ in range(ep):
        p = torch.randperm(N)
        for i in range(0, N - B + 1, B):
            j = p[i:i + B]; k += 1
            for g in opt.param_groups: g['lr'] = 3e-3 * (1 - k / T) + 2e-5
            L = (CE(n(x[j], f[j], w[j]), y[j], reduction='none') * q[j]).mean() + wd * sum((v * v).sum() for nm, v in n.named_parameters() if nm[0] != 'e') + we * (n.e(w[j]) ** 2).sum(1).mean(); opt.zero_grad(); L.backward(); opt.step()
    return n
def ev(n, st, mask, S0):        # error on all classes, and on fold/pass/raise only
    m = np.where(mask & (X[:, 0] == st))[0]; x, f, w, y = data(st, m, S0)
    with torch.no_grad(): l = torch.log_softmax(n(x, f, w), 1); a = torch.cat([l[:, :2], torch.logsumexp(l[:, 2:], 1, True)], 1); return float(-l.gather(1, y[:, None]).mean()), float(-a.gather(1, torch.clamp(y, max=2)[:, None]).mean())
if __name__ == '__main__' and len(sys.argv) < 4:
    hn = X[:, 19]; hold = (hn % 5 == 0); S0 = style(~hold); hi = rt[who] >= 1700; o = int(sys.argv[2]) if len(sys.argv) > 2 else -1     # unseen hands of known opponents
    for st in ([o] if o >= 0 else (3, 2, 1, 0)):
        for nh, we, ep in ((48, 5e-3, 10), (96, 5e-3, 10), (96, 2e-3, 14)): n = fitr(st, ~hold, S0, nh, ep, we); print(['pre', 'flop', 'turn', 'river'][st], nh, we, ep, 'error with sizes %.4f, actions only %.4f' % ev(n, st, hold & hi, S0), 'train %.4f' % ev(n, st, ~hold & hi, S0)[0], '%.0fs' % (time.time() - t0), flush=True)
