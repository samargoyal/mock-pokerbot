'''play_matches.py <bot> <matches> <out.json> <opponents...>: plays matches and saves hands as [button, A cards, B cards, actions, board, A net], our seat with them.'''
import quiet
import sys, os, json
from concurrent.futures import ThreadPoolExecutor
K = os.environ.get('POKERBOTS_KIT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'engine-guillotine'); sys.path[:0] = [K, os.path.join(K, 'bots')]
from engine.limits import Limits
LIM = Limits(per_action_ms=20000, bank_ms=150000, startup_ms=90000)      # generous, so a busy PC does not cause timeouts; the contest allows 2 s an action and 30 s a match
from engine.engine import run_match
bot, n, out, opps = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
def one(a):
    o, i = a; sw = i % 2; r = run_match(*((o, bot) if sw else (bot, o)), seed=40000 + int(os.environ.get('S', 0)) + i, limits=LIM); H = []; q = r.stats(); bad = [x for x in 'ab' if r.outcome[x].category != 'ok' or q['timeouts'][x]]; bad and print('FAULT', o, i, bad, flush=True)
    for h in r.hands:
        s = {0: '', 3: '', 4: '', 5: ''}; g = {}
        for e in h.history:
            if e['action'] in ('keep', 'sacrifice'): g[e['seat']] = 'k' if e['action'] == 'keep' else e['card']; continue
            if e['action'] == 'blind': continue
            s[e['street']] += {'fold': 'f', 'check': 'k', 'call': 'c'}.get(e['action'], 'r%d' % e.get('to', 0))
        t = [s[0], s[3], s[4], ('x%s,%s%s' % (g['a'], g['b'], ('-' + h.cut) if h.cut else ('+' + h.doomed))) if g else '', s[5]]
        H.append([h.button.upper(), ''.join(h.dealt['a']), ''.join(h.dealt['b']), '/'.join(t[:{0: 1, 3: 2, 4: 3, 5: 5}[h.street]]), ''.join(h.dealt_board), h.net['a']])
    return dict(me='B' if sw else 'A', opp=os.path.basename(o)[:-3], net=r.net['b' if sw else 'a'], H=H)
with ThreadPoolExecutor(int(os.environ.get('W', 3))) as ex: json.dump(list(ex.map(one, [(o, i) for o in opps for i in range(n)])), open(out, 'w'))
