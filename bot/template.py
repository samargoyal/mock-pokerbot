'''
Guillotine Hold'em bot. Plays a strategy trained offline by self-play (MCCFR on
a bucketed version of the game), looked up from the table at the end of the file.
Off the table it falls back to equity against pot odds.
'''
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'     # numpy would start a thread per core; the server allows 32
import base64
import lzma
import random

import numpy as np
from eval52.batch import score_masks

from pkbot import (ActionCall, ActionCheck, ActionFold, ActionKeep, ActionRaise, ActionSacrifice,
                   BaseBot, parse_args, run_bot)

RANKS, SUITS = '23456789TJQKA', 'cdhs'
EQ = [0.12, 0.17, 0.21, 0.25, 0.29, 0.33, 0.36, 0.39, 0.42, 0.45, 0.48, 0.51, 0.54, 0.57, 0.6, 0.63, 0.66, 0.69, 0.72, 0.75, 0.78, 0.81, 0.84, 0.865, 0.89, 0.91, 0.93, 0.95, 0.97]
SG = [0.05, 0.12, 0.22, 0.4, 0.75]
GK = [.12, .25, .38, .5, .62, .74, .84, .92, .97]
GS = [.15, .35, .5, .65, .78, .9, .97]
GO = [.35, .55, .72, .86, .95]
RV = [.04, .08, .12, .16, .2, .24, .28, .32, .36, .4, .44, .48, .52, .56, .59, .62, .65, .68, .71, .74, .765, .79, .815, .84, .86, .88, .9, .92, .935, .95, .963, .975, .985, .992, .997]
BET, FOLD, SHOW, GUI, SCALE = 0, 1, 2, 3, 4
BPRE, BF, BG, BR = 169, 180, 480, 36
STACK = 5000

# one 4x13-bit mask row per card
MASK = np.zeros((52, 4), dtype=np.int64)
for _c in range(52):
    MASK[_c, _c & 3] = 1 << (_c >> 2)


# Share of random hands with at least this rollout equity, by street_cards.
SHARE = [.01, .02, .03, .05, .075, .1, .15, .2, .25, .3, .4, .5]
CURVE = {0: [.828, .783, .743, .664, .643, .629, .604, .587, .570, .555, .526, .499],
         3: [.942, .910, .873, .839, .814, .792, .746, .698, .650, .606, .536, .474],
         4: [.965, .950, .928, .887, .853, .827, .788, .745, .701, .654, .562, .481],
         5: [1 - x for x in SHARE]}


def need_equity(street_cards, share):
    '''Equity a hand needs to be in the top `share` of random hands.'''
    if street_cards == 0 and share > .5:
        return float(np.interp(share, [.5, .6, .7, .8, .9, 1], [.493, .475, .437, .405, .373, .3]))
    return float(np.interp(share, SHARE, CURVE[street_cards]))


def cid(c):
    return RANKS.index(c[0]) * 4 + SUITS.index(c[1])


def bin_(edges, x):
    x = np.float32(x)
    i = 0
    while i < len(edges) and x >= np.float32(edges[i]):
        i += 1
    return i


def doomed_index(board):
    k = 0
    for i in range(1, len(board)):
        if board[i] >> 2 > board[k] >> 2:
            k = i
    return k


def winrate(mine, theirs):
    return float(((mine > theirs) + 0.5 * (mine == theirs)).mean())


def rollout(hand, board, n, rng):
    '''(equity, chance of ending with trips or better), with a simple guillotine rule for both.'''
    dead = set(hand) | set(board)
    live = np.array([c for c in range(52) if c not in dead])
    need = 7 - len(board)
    # Uniform draws without replacement, by redrawing rows with a repeat.
    draw = rng.integers(0, len(live), size=(n * 2, need))
    s = np.sort(draw, axis=1)
    draw = live[draw[(s[:, 1:] != s[:, :-1]).all(axis=1)][:n]]
    n = len(draw)
    bd = np.concatenate([np.tile(np.array(board, dtype=np.int64), (n, 1)), draw[:, 2:]], axis=1)
    rows = np.arange(n)
    dk = np.argmax(bd >> 2, axis=1)            # argmax takes the first on a tie, as the rules do
    m5 = MASK[bd].sum(axis=1)
    m4 = m5 - MASK[bd[rows, dk]]
    h0, h1 = MASK[hand[0]], MASK[hand[1]]
    o0, o1 = MASK[draw[:, 0]], MASK[draw[:, 1]]
    sc = score_masks(np.concatenate([m4 + h0 + h1, m5 + h0 + h1, m5 + h0, m5 + h1,
                                     m4 + o0 + o1, m5 + o0 + o1, m5 + o0, m5 + o1])).reshape(8, n)
    ms1, os1 = np.maximum(sc[2], sc[3]), np.maximum(sc[6], sc[7])
    msac, osac = (ms1 >> 20) > (sc[0] >> 20), (os1 >> 20) > (sc[4] >> 20)
    same = msac == osac
    x = np.where(same, sc[0], np.where(msac, ms1, sc[1]))
    y = np.where(same, sc[4], np.where(msac, sc[5], os1))
    return winrate(x, y), float((x >> 20 >= 3).mean())


def score_one(cards):
    return int(score_masks(MASK[list(cards)].sum(axis=0)[None, :])[0])


def pairs_of(live):
    i, j = np.triu_indices(len(live), 1)
    return MASK[live[i]] + MASK[live[j]]


def unpack(text):
    return lzma.decompress(base64.b85decode(text), lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'preset': 9, 'lc': 0, 'lp': 0, 'pb': 0}])


class Table:
    def __init__(self):
        raw = unpack(TREE)
        nt = int.from_bytes(raw[:4], 'little')
        a = np.frombuffer(raw[4:], dtype=np.int32).reshape(17, nt)
        self.kind, self.pl, self.na, self.street, self.g = (r.tolist() for r in a[:5])
        self.ch = (a[5:11] + np.arange(nt)).T.tolist()       # stored relative to the parent
        self.f = a[11:17].T.tolist()
        width = np.where(a[0] == GUI, 2 * BG, np.array([BPRE, BF, BF, BR, 0])[a[3]]) * (a[2] - 1) * ((a[0] == BET) | (a[0] == GUI))
        self.off = (np.cumsum(width) - width).tolist()
        m = np.frombuffer(unpack(SITS), dtype=np.uint8).reshape(14, nt)
        self.spot = m[0].tolist()
        self.sit = m[1:].T
        self.p = unpack(PROBS)       # two 4-bit shares a byte, in 15ths; the check/call share is what is left

        self.chips = [0] * nt        # chips each player had in when the node's street began
        self.entry = {}      # (street or 'g', guillotine outcome) -> [(chips each has in, node)]
        stack, shared = [(0, 10, 20, 10, 20)], set()
        while stack:         # chips in at every node, with the trainer's own arithmetic
            n, a, b, wa, wb = stack.pop()
            if self.kind[n] == SCALE:        # pots of similar size share the nodes below: go on with that part's own chips
                n, a = self.ch[n][0], round(a * 1000 / self.f[n][0])
                if n in shared:
                    continue
                shared.add(n)
                b = a
            self.chips[n] = (a - wa, a, b)
            if self.kind[n] == GUI:
                self.entry.setdefault(('g', 0), []).append((a, n))
                stack += [(c, a, a, 0, 0) for c in self.ch[n][:4]]
            if self.kind[n] != BET:
                continue
            st, me = self.street[n], self.pl[n]
            if st and me == 1 and a == b and wa == wb == 0:
                self.entry.setdefault((st, self.g[n]), []).append((a, n))
            put, w = [a, b], [wa, wb]
            cost = w[1 - me] - w[me]
            for f, c in zip(self.f[n][:self.na[n]], self.ch[n]):
                if f == 0:
                    continue
                q, v = put[:], w[:]
                if f == 1:
                    q[me] += cost
                    v[me] += cost
                else:
                    to = STACK if f == 9999 else put[1 - me] + max(20, int(f / 100 * (a + b + cost) + .5))
                    v[me] += to - put[me]
                    q[me] = to
                if self.kind[c] != BET or self.street[c] != st:
                    v = [0, 0]
                stack.append((c, q[0], q[1], v[0], v[1]))

    def nearest(self, key, put):
        opts = self.entry.get(key)
        return min(opts, key=lambda o: abs(np.log(o[0] / put)))[1] if opts else None

    def probs(self, node, index):
        n = self.na[node]
        gui = self.kind[node] == GUI
        nb = 2 * BG if gui else (BPRE, BF, BF, BR)[self.street[node]]
        rest = 0 if gui else self.f[node].index(1)
        o = self.off[node] + index
        p = [0] * n
        for a in range(n):
            if a != rest:
                b = self.p[o >> 1]
                p[a] = b & 15 if o & 1 else b >> 4
                o += nb
        p[rest] = 15 - sum(p)
        return [x / 15 for x in p]


def steps(x, edges):
    i = 0
    while i < len(edges) and x >= edges[i]:
        i += 1
    return i


class Habits:
    """How often this opponent folds, bets and raises against the usual share in the same kind of spot."""

    def __init__(self):
        raw = np.frombuffer(base64.b85decode(NET), dtype=np.float16).astype(np.float32)
        self.w, i = {}, 0
        for name, shape in (('base', (28, 3)), ('mu', (7,)), ('sd', (7,)), ('bp', (7,)), ('top', (13,)),
                            ('a', (96, 67)), ('a0', (96,)), ('b', (48, 96)), ('b0', (48,)), ('c', (6, 48)), ('c0', (6,))):
            n = int(np.prod(shape))
            self.w[name] = raw[i:i + n].reshape(shape)
            i += n
        assert i == len(raw)
        self.gap, self.n = np.zeros(7), np.zeros(7)

    def add(self, cell, act):
        street, spot = divmod(cell, 7)
        if street == 0:
            g = [(5, 2)] if spot < 2 else [(6, 0)] if spot < 4 else []
        elif spot < 2:
            g = [(2 if street == 1 else 3, 2)]
        else:
            g = [(0 if street == 1 else 1, 0), (4, 2)]
        for i, a in g:
            self.gap[i] += (act == a) - self.w['base'][cell][a]
            self.n[i] += 1

    def style(self):
        w, n = self.w, self.n
        v = w['bp'] * (1 - w['bp'])
        seen = self.gap / np.maximum(n, 1) - w['mu']
        q = n / (n + v / w['sd'] ** 2)
        x = np.clip(seen * q / w['sd'], -2.5, 2.5) * (n > 0)
        far = (float(((x - BALANCED * q) ** 2).mean()) ** .5 - .4) / .8       # 0: plays like a balanced bot, 1: clear habits
        return x, 2 + 28 * min(1.0, max(0.0, far))

    def adapt(self, t, node, eq, strong, k, p, jam):
        w, st, x = self.w, t.street[node], np.zeros(67, dtype=np.float32)
        q = t.sit[node] / 255 * w['top']
        x[:13] = q
        x[13 + t.spot[node]] = 1
        x[20 + steps(np.exp(q[3]) - 1, (.01, .35, .6, .9, 1.4))] = 1
        x[26 + steps(q[1], (.1, .45, .75, 1.1))] = 1
        x[31 + steps(np.exp(q[11]) - 1, (.01, .6, 1.2))] = 1
        x[35 + steps(np.exp(q[12]) - 1, (.01, .6, 1.2))] = 1
        x[38 + st] = 1
        edges = RV if st == 3 else EQ
        b = bin_(edges, eq)
        e = ((edges[b - 1] if b else 0) + (edges[b] if b < len(edges) else 1)) / 2
        x[42] = e
        x[43:51] = np.maximum(0, e - np.array([.15, .3, .45, .6, .7, .8, .88, .94])) * 4
        x[51] = 0 if st == 3 else bin_(SG, strong) / 5
        x[52], x[53] = (k == 1, k == 2) if st == 3 else (0, 0)
        p = np.array([v if v >= .07 else 0 for v in p])
        p /= p.sum()
        cat = [0 if f == 0 else 1 if f == 1 else 5 if f == 9999 else 2 if f <= 65 else 3 if f <= 150 else 4 for f in t.f[node][:len(p)]]
        for c, v in zip(cat, p):
            x[54 + c] += v
        x[60:67], beta = self.style()
        o = w['c'] @ np.maximum(0, w['b'] @ np.maximum(0, w['a'] @ x + w['a0']) + w['b0']) + w['c0']
        o = o[cat]
        z = (p + .02) * np.exp(beta * (o - o.max()))
        z[z < .05 * z.max()] = 0
        z /= z.sum()
        if cat[-1] == 5 and jam > 1.5 and z[-1] > p[-1]:         # all-ins far over the pot have been losing in this match: add no more
            z[:-1] = z[:-1] * (1 - p[-1]) / (1 - z[-1]) if z[-1] < 1 - 1e-6 else p[:-1]
            z[-1] = p[-1]
        return z.tolist()


BALANCED = np.array([-0.472, -0.898, -0.638, -0.586, 0.144, 0.281, -0.253])       # habits of a balanced bot, in the units of style()


class Bot(BaseBot):
    def __init__(self):
        self.t = Table()
        self.rng = random.Random()
        self.np_rng = np.random.default_rng()
        self.chances = [0, 0]            # opponent actions seen: [pre-flop, post-flop]
        self.jams = [0, 0]               # of those, raises over 2.5 x pot
        self.habits = Habits()
        self.bad = 0                     # full stacks lost minus won in this match: adapting stops when it is not working
        self.jam_net = self.jam_top = 0  # chips won with our all-ins far over the pot, and the best that total has been
        self.new_hand()
        rollout([0, 5], [10, 20, 30], 300, self.np_rng)      # warm numpy up inside the startup allowance

    def new_hand(self):
        self.node = 0
        self.scale = 1.0         # real chips per chip of the tree, after a scale node
        self.seen = 0            # betting history entries already followed
        self.cache = {}
        self.sac = None
        self.noted = set()       # opponent actions already in the habit counts
        self.shoved = False      # we went all-in far over the pot
        self.watched = 0         # history entries already counted by observe

    def on_hand_start(self, info, s):
        self.new_hand()

    def opp_in(self, s):
        '''Chips the opponent has in this hand.'''
        return (s.pot - s.my_wager - s.opp_wager) // 2 + s.opp_wager

    def on_hand_end(self, info, s):
        try:
            self.follow(s)               # counts what they did after our last decision
        except Exception:
            pass
        if abs(s.payoff) >= 4000:
            self.bad += 1 if s.payoff < 0 else -1
        if self.shoved:
            self.jam_net += s.payoff
            self.jam_top = max(self.jam_top, self.jam_net)

    # --- card features

    def feats(self, s, info):
        '''(equity, strong) for the betting street, cached per street.'''
        key = (s.street_cards, len(s.board), len(s.my_hand))
        if key in self.cache:
            return self.cache[key]
        hand, board = [cid(c) for c in s.my_hand], [cid(c) for c in s.board]
        if s.street_cards < 5:
            left = info.time_bank / max(1, 1001 - info.round_num)
            n = 1200 if left > 0.022 else 600 if left > 0.014 else 300 if left > 0.008 else 120
            out = rollout(hand, board, n, self.np_rng)
        else:
            gone = [cid(c) for c in (s.cut_card, s.my_sacrificed_card, s.opp_sacrificed_card) if c]
            live = np.array([c for c in range(52) if c not in hand and c not in board and c not in gone])
            base = MASK[board].sum(axis=0)
            opp = MASK[live] if s.opp_sacrificed_card else pairs_of(live)
            out = (winrate(score_one(hand + board), score_masks(base + opp)), 0.0)
        self.cache[key] = out
        return out

    def guillotine_feats(self, s):
        hand, board = [cid(c) for c in s.my_hand], [cid(c) for c in s.board]
        k = doomed_index(board)
        cut = board[:k] + board[k + 1:]
        live = np.array([c for c in range(52) if c not in hand and c not in board])
        opp = pairs_of(live)
        m4, m5 = MASK[cut].sum(axis=0), MASK[board].sum(axis=0)
        n = len(opp)
        sc = score_masks(np.concatenate([m4 + opp, m5 + opp, m5 + MASK[live]]))
        s0, s1 = score_one([hand[0]] + board), score_one([hand[1]] + board)
        self.sac = s.my_hand[1] if s0 >= s1 else s.my_hand[0]
        return (winrate(score_one(hand + cut), sc[:n]), winrate(max(s0, s1), sc[n:2 * n]),
                winrate(score_one(hand + board), sc[2 * n:]))

    def bucket(self, s, info):
        if s.street_cards == 0:
            a, b = sorted((cid(c) >> 2 for c in s.my_hand), reverse=True)
            return a * 13 + b if s.my_hand[0][1] == s.my_hand[1][1] else b * 13 + a
        eq, strong = self.feats(s, info)
        if s.street_cards == 5:
            return bin_(RV, eq)
        return bin_(EQ, eq) * 6 + bin_(SG, strong)

    # --- what the opponent does

    def observe(self, s):
        '''Counts every opponent action once, whatever we then do about it.'''
        entries = [e for e in s.history if e['action'] != 'blind']
        put = {'me': 20 if s.is_bb else 10, 'opp': 10 if s.is_bb else 20}
        base = street = 0
        for k, e in enumerate(entries):
            if e['street_cards'] != street:
                street, base = e['street_cards'], put['me']
            if e['action'] in ('keep', 'sacrifice'):
                continue
            before = dict(put)
            if e['action'] in ('call', 'raise'):
                put[e['by']] = base + e['to']
            if k < self.watched or e['by'] != 'opp':
                continue
            post = street > 0
            self.chances[post] += 1
            if e['action'] == 'raise':
                self.jams[post] += (put['opp'] - before['me']) / (2 * before['me']) > 2.5
        self.watched = len(entries)

    # --- following the hand down the tree

    def follow(self, s):
        '''Moves self.node past everything in the history not yet followed.'''
        t = self.t
        entries = [e for e in s.history if e['action'] != 'blind']
        i = self.seen
        # Chips in before each entry, replayed from the start.
        put = {'me': 20 if s.is_bb else 10, 'opp': 10 if s.is_bb else 20}
        base, street = 0, 0
        for k, e in enumerate(entries):
            if e['street_cards'] != street:
                street, base = e['street_cards'], put['me']
            if e['action'] in ('keep', 'sacrifice'):
                if k >= i and self.node is not None and k + 1 < len(entries) and entries[k + 1]['action'] in ('keep', 'sacrifice'):
                    btn = 'opp' if s.is_bb else 'me'
                    pair = {e['by']: e['action'], entries[k + 1]['by']: entries[k + 1]['action']}
                    g = (pair[btn] == 'sacrifice') + 2 * (pair['me' if btn == 'opp' else 'opp'] == 'sacrifice')
                    self.node = t.ch[self.node][g] if t.kind[self.node] == GUI else None
                continue
            who, other = e['by'], 'opp' if e['by'] == 'me' else 'me'
            before = dict(put)
            if e['action'] in ('call', 'raise'):
                put[who] = base + e['to']
            if k < i or self.node is None:
                continue
            if t.kind[self.node] != BET:
                self.node = None
                continue
            fs, ch = t.f[self.node][:t.na[self.node]], t.ch[self.node]
            if who == 'opp' and k not in self.noted and t.pl[self.node] == (0 if s.is_bb else 1):
                self.noted.add(k)
                self.habits.add(t.street[self.node] * 7 + t.spot[self.node], {'fold': 0, 'raise': 2}.get(e['action'], 1))
            if e['action'] in ('check', 'call'):
                self.node = ch[fs.index(1)]
                if t.kind[self.node] == SCALE:
                    self.scale = t.f[self.node][0] / 1000
                    self.node = t.ch[self.node][0]
            elif e['action'] == 'raise':
                if who == 'me' and self.planned is not None:
                    self.node = self.planned
                else:
                    self.node = self.map_raise(fs, ch, before, who, other, put[who])
            else:
                self.node = None
        self.planned = None
        self.seen = len(entries)

    planned = None

    def resync(self, s):
        '''Off the tree: rejoin at the street's nearest pot size and follow this street again.'''
        if s.street_cards == 0:
            return
        put = (s.pot - s.my_wager - s.opp_wager) // 2
        self.scale = 1.0
        if s.phase == 'guillotine':
            self.node = self.t.nearest(('g', 0), put)
            return
        entries = [e for e in s.history if e['action'] != 'blind']
        g = 0
        if s.street_cards == 5:
            both = {e['by']: e['action'] == 'sacrifice' for e in entries if e['action'] in ('keep', 'sacrifice')}
            btn, bb = ('opp', 'me') if s.is_bb else ('me', 'opp')
            g = both[btn] + 2 * both[bb]
        self.node = self.t.nearest(({3: 1, 4: 2, 5: 3}[s.street_cards], g), put)
        self.seen = next((i for i, e in enumerate(entries) if e['street_cards'] == s.street_cards
                          and e['action'] not in ('keep', 'sacrifice')), len(entries))
        self.follow(s)

    def fits(self, s):
        t, n = self.t, self.node
        if n is None:
            return False
        if s.phase == 'guillotine':
            return t.kind[n] == GUI
        return t.kind[n] == BET and t.pl[n] == (1 if s.is_bb else 0) and t.street[n] == {0: 0, 3: 1, 4: 2, 5: 3}[s.street_cards]

    def map_raise(self, fs, ch, before, who, other, to):
        '''The tree's raise nearest to the one made (pseudo-harmonic mapping, randomised).'''
        opts = []
        pot = 2 * before[other]
        real = (to - before[other]) / pot
        top = (STACK - before[other]) / pot
        for f, c in zip(fs, ch):
            if f == 9999:
                opts.append((top, c))
            elif f > 1:
                opts.append((f / 100, c))
        if not opts:
            return None
        opts.sort()
        # A raise that leaves most of the stack behind is not an all-in: use the
        # largest normal size and let worth_calling judge the difference.
        if len(opts) > 1 and to < 0.35 * STACK:
            opts = [o for o in opts if o[0] != top] or opts
        if real <= opts[0][0]:
            return opts[0][1]
        for (a, ca), (b, cb) in zip(opts, opts[1:]):
            if a <= real <= b:
                if b <= a:
                    return cb
                p = (b - real) * (1 + a) / ((b - a) * (1 + real))
                return ca if self.rng.random() < p else cb
        return opts[-1][1]

    # --- decisions

    def get_move(self, info, s):
        try:
            return self.decide(info, s)
        except Exception:
            self.node = None
            if s.phase == 'guillotine':
                return ActionKeep()
            return self.fallback(info, s)

    def pick(self, probs):
        # Drop actions the training average only used by noise.
        probs = [p if p >= 0.07 else 0.0 for p in probs]
        x = self.rng.random() * sum(probs)
        for i, p in enumerate(probs):
            x -= p
            if x < 0:
                return i
        return max(range(len(probs)), key=probs.__getitem__)

    def decide(self, info, s):
        if info.time_bank < 0.3:
            return ActionKeep() if s.phase == 'guillotine' else self.cheap(s)
        self.observe(s)
        self.follow(s)
        if not self.fits(s) or self.drifted(s):
            self.resync(s)
        t, node = self.t, self.node
        if s.phase == 'guillotine':
            k, sv, o = self.guillotine_feats(s)
            if not self.fits(s):
                return ActionSacrifice(self.sac) if sv > k + 0.1 else ActionKeep()
            seat = 1 if s.is_bb else 0
            b = (bin_(GK, k) * 8 + bin_(GS, sv)) * 6 + bin_(GO, o)
            p = t.probs(node, seat * BG + b)
            if p is None:
                return ActionSacrifice(self.sac) if sv > k + 0.1 else ActionKeep()
            return ActionSacrifice(self.sac) if self.pick(p) else ActionKeep()
        if not self.fits(s):
            self.node = None
            return self.fallback(info, s)
        fs = t.f[node][:t.na[node]]
        p = t.probs(node, self.bucket(s, info))
        if p is None:
            self.node = None
            return self.fallback(info, s)
        if s.cost_to_call and p[fs.index(1)] == 1 and self.feats(s, info)[0] < s.cost_to_call / (s.pot + s.cost_to_call) + 0.03:
            return ActionFold()          # entries training never reached read as "always call"
        if s.street_cards and self.bad < 4:
            seat, g = 1 if s.is_bb else 0, t.g[node]
            k = 0 if g in (0, 3) else 1 if (g == 1) == (seat == 0) else 2
            p = self.habits.adapt(t, node, *self.feats(s, info), k, p, (STACK - self.opp_in(s)) / max(1, s.pot + s.cost_to_call) if self.jam_net < max(-7500, self.jam_top - 15000) else 0)
        if s.street_cards == 3 and fs[-1] == 9999 and p[-1] > 0 and STACK - self.opp_in(s) > 6 * (s.pot + s.cost_to_call):
            p = [float(v) for v in p[:len(fs)]]      # flop all-ins over six times the pot lost chips against every group of opponents
            p[-1] = 0.0
            if sum(p) < 1e-9:
                p[fs.index(1)] = 1.0
            p = [v / sum(p) for v in p]
        i = self.pick(p)
        f = fs[i]
        if f and s.cost_to_call and not self.worth_calling(info, s, node):
            return ActionFold()
        if f == 0:
            return ActionFold() if s.cost_to_call else ActionCheck()
        if f == 1 or not s.can_act(ActionRaise):
            return ActionCall() if s.cost_to_call else ActionCheck()
        self.planned = t.ch[node][i]
        lo, hi = s.raise_bounds
        to = hi if f == 9999 else s.opp_wager + round(f / 100 * (s.pot + s.cost_to_call))
        self.shoved = to >= hi and STACK - self.opp_in(s) > 1.5 * (s.pot + s.cost_to_call)
        return ActionRaise(min(hi, max(lo, to)))

    def worth_calling(self, info, s, node):
        '''Second look at bets well over the size the tree node stands for.'''
        me = 1 if s.is_bb else 0
        base, a, b = self.t.chips[node]
        mine, theirs = (b, a) if me else (a, b)
        known = (theirs - mine) / (2 * mine)
        real = s.cost_to_call / max(1, s.pot - s.cost_to_call)
        if real <= 2.5 and real <= 1.3 * max(known, 0.4):
            return True
        share = 1 / (1 + real)           # how often we must continue so that any-two bluffs don't profit
        if s.street_cards == 0 and real <= 2.5:
            share = min(1.0, 1.55 * share)      # a call here still sees three cheap streets, so defend wider
        if real > 2.5:
            # Real opponents under-bluff this size: defend less, unless this one does it a lot.
            # Being in the top half of their all-in hands is about a coin flip against them.
            post = s.street_cards > 0
            often = (max(0, self.jams[post] - 1) + 0.5) / (self.chances[post] + 20)      # not counting this one
            share = max(0.6 * share, min(0.45, 0.5 * often))
        return self.feats(s, info)[0] >= need_equity(s.street_cards, share)

    def drifted(self, s):
        '''True when the pot this street began with is far from the tree node's.'''
        if self.node is None or not s.street_cards:
            return False
        real = (s.pot - s.my_wager - s.opp_wager) / 2
        base = self.t.chips[self.node][0] * self.scale
        return not 0.7 < base / real < 1.4

    def cheap(self, s):
        '''Almost no thinking: only when the time bank is nearly gone.'''
        if s.can_act(ActionCheck):
            return ActionCheck()
        strong = s.street_cards and score_one([cid(c) for c in s.my_hand + s.board]) >> 20 >= 2
        return ActionCall() if strong else ActionFold()

    def fallback(self, info, s):
        '''Equity against pot odds, for spots the tree doesn't hold.'''
        if s.street_cards == 0:
            hi, lo = sorted((cid(c) >> 2 for c in s.my_hand), reverse=True)
            eq = 0.5 + hi / 32 + 0.05 if hi == lo else 0.3 + (hi + lo * 0.6) / 60
        else:
            eq = self.feats(s, info)[0]
        if s.cost_to_call:
            bet = s.cost_to_call / max(1, s.pot - s.cost_to_call)
            need = s.cost_to_call / (s.pot + s.cost_to_call) + 0.18 + 0.12 * min(1.5, bet)
            if eq > 0.95 and s.can_act(ActionRaise):
                lo, hi = s.raise_bounds
                return ActionRaise(min(hi, max(lo, s.opp_wager + s.pot + s.cost_to_call)))
            return ActionCall() if eq >= min(need, 0.93) else ActionFold()
        if eq > 0.75 and s.can_act(ActionRaise):
            lo, hi = s.raise_bounds
            return ActionRaise(min(hi, max(lo, s.my_wager + s.pot * 3 // 4)))
        return ActionCheck()


TREE = '@TREE@'
PROBS = '@PROBS@'
SITS = '@SITS@'
NET = '@NET@'

if __name__ == '__main__':
    run_bot(Bot(), parse_args())
