'''pack.py: tighter packing of a strategy. Probabilities in steps of 1/L that sum to 1, the check/call share left out (it is the rest), one action at a time over all hand buckets.'''
import base64, lzma, sys
import numpy as np
SIZE = {0: 169, 1: 180, 2: 180, 3: 36}
def read(fn):
    raw = open(fn, 'rb').read(); nt, ni = np.frombuffer(raw[:8], np.int32)
    return raw, int(nt), int(ni), np.frombuffer(raw[8:8 + nt * 72], np.int32).reshape(nt, 18), np.frombuffer(raw[8 + nt * 72:], np.float32)
def quant(a, L, cut=.07):
    '''rows of weights -> integer rows summing to L (largest remainders); rows never trained stay "all check/call"'''
    t = a.sum(axis=1, keepdims=True); p = np.where(t > 0, a / np.where(t > 0, t, 1), 0); p = np.where(p < cut, 0, p); s = p.sum(axis=1, keepdims=True); p = np.where(s > 0, p / np.where(s > 0, s, 1), 0) * L
    q = np.floor(p + 1e-6).astype(int); left = L - q.sum(axis=1); order = np.argsort(-(p - q) * (p > 0), axis=1, kind='stable')
    rank = np.empty_like(order); np.put_along_axis(rank, order, np.arange(a.shape[1])[None, :].repeat(len(a), 0), 1)
    return np.where(t > 0, q + (rank < left[:, None]), 0)
def pack(fn, L=15, seen=None, cut=.07, thin=None):
    raw, nt, ni, nodes, av = read(fn); out = []; off = nodes[:, 5].copy(); n0 = 0; last = 0; full = np.zeros(ni, np.uint8)
    for i in np.nonzero((nodes[:, 0] == 0) | (nodes[:, 0] == 3))[0]:
        n = nodes[i]; na = int(n[2]); nb = 960 if n[0] == 3 else SIZE[int(n[3])]; o = int(n[5]); last = max(last, o + nb * na)
        a = av[o:o + nb * na].reshape(nb, na).astype(float); q = quant(a, L, cut)
        keep = 0 if n[0] == 3 else list(n[12:12 + na]).index(1)        # the action left out
        if seen is not None:
            z = seen[o:o + nb * na:na][:nb] == 0; q[z] = 0; q[z, keep] = L
        if thin is not None:
            z = thin[o:o + nb * na:na][:nb]; m = np.argmax(q, axis=1); q[z] = 0; q[z, m[z]] = L
        full[o:o + nb * na] = q.reshape(-1)
        off[i] = n0; w = np.delete(q, keep, axis=1).T.reshape(-1); out.append(w); n0 += len(w)
    assert last == ni, (last, ni)
    return nodes, off, np.concatenate(out).astype(np.uint8), full
def squeeze(b, lc=0): return lzma.compress(b, lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'preset': 9 | lzma.PRESET_EXTREME, 'dict_size': 1 << 24, 'lc': lc, 'lp': 0, 'pb': 0}])
if __name__ == '__main__':
    fn, seenf, L, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    nodes, off, s, _ = pack(fn, L, np.fromfile(seenf, np.uint8))
    if mode == 'nib':
        if len(s) % 2: s = np.append(s, np.uint8(0))
        b = squeeze((s[::2] << 4 | s[1::2]).astype(np.uint8).tobytes())
    else: b = squeeze((s << 4).astype(np.uint8).tobytes(), 4)
    print(f'levels {L} {mode}: {len(s)} symbols, {len(b) * 1.25 / 1e6:.3f} MB in the file')
