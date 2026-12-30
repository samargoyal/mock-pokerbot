'''build.py <strategy.bin> <reach file> <adapting net> <out.py>: packs a strategy and checks that the bot reads back exactly what was stored.'''
import base64, os, random, sys
import numpy as np
from pack import pack, squeeze, SIZE
fn, nodef, netf, dst = sys.argv[1:5]; HERE = os.path.dirname(os.path.abspath(__file__)); tpl = os.path.join(HERE, 'template.py')
nodes, off, s, full = pack(fn, 15, None)
assert nodes[:, 3].max() <= 4
nd = np.concatenate([nodes[:, :5], np.where(nodes[:, 2:3] * 0 + np.arange(6)[None, :] < np.where(nodes[:, 0:1] == 3, 4, np.where(nodes[:, 0:1] == 4, 1, nodes[:, 2:3])), nodes[:, 6:12] - np.arange(len(nodes))[:, None], 0), nodes[:, 12:18]], axis=1)
if len(s) % 2: s = np.append(s, np.uint8(0))
enc = lambda b: base64.b85encode(squeeze(b)).decode()
src = open(tpl, encoding='utf-8').read().replace('@TREE@', enc(len(nd).to_bytes(4, 'little') + nd.T.astype(np.int32).tobytes())).replace('@PROBS@', enc((s[::2] << 4 | s[1::2]).astype(np.uint8).tobytes()))
N = np.fromfile(nodef, np.float32).reshape(-1, 56); assert len(N) == len(nodes) and (N[:, 0].astype(int) == nodes[:, 0]).all() and (N[:, 3].astype(int) == nodes[:, 2]).all()
post = (N[:, 0] == 0) & (N[:, 1] > 0); sit = N[:, 13:26] * post[:, None]; top = np.maximum(sit.max(0), 1e-6); assert sit.min() >= 0, sit.min(0)
z = np.load(netf + '.npz'); spots = np.where(N[:, 0] == 0, N[:, 5], 0)
net = np.concatenate([np.asarray(v, np.float32).reshape(-1) for v in (z['base'], z['mu'], z['sd'], z['bp'], top, z['a.weight'], z['a.bias'], z['b.weight'], z['b.bias'], z['c.weight'], z['c.bias'])]).astype(np.float16); assert np.isfinite(net).all()
src = src.replace('@SITS@', enc(np.concatenate([spots[None], np.round(sit / top * 255).T]).astype(np.uint8).tobytes())).replace('@NET@', base64.b85encode(net.tobytes()).decode())
K = os.environ.get('POKERBOTS_KIT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'engine-guillotine'); sys.path[:0] = [K, os.path.join(K, 'bots')]
ns = {'__name__': 'x'}; exec(compile(src, dst, 'exec'), ns); t = ns['Table'](); rng = random.Random(1); ids = [i for i in range(len(nodes)) if nodes[i][0] in (0, 3)]
for _ in range(40000):
    i = rng.choice(ids); n = nodes[i]; nb = 960 if n[0] == 3 else SIZE[int(n[3])]; b = rng.randrange(nb); o = int(n[5]) + b * int(n[2])
    got = [round(x * 15) for x in t.probs(i, b)]; want = full[o:o + int(n[2])].tolist(); assert got == want or (sum(want) == 0 and got[0 if n[0] == 3 else list(n[12:12 + n[2]]).index(1)] == 15), (i, b, got, want)
open(dst, 'w', encoding='utf-8', newline='\n').write(src); print(dst, len(src.encode()), 'bytes, 40000 table entries read back correctly'); assert len(src.encode()) < 2_000_000
