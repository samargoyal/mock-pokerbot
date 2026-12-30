'''add_solver.py <bot.py> <out.py>: puts the live river solver into a built bot.'''
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
s=open(sys.argv[1],encoding='utf-8').read()
def sub(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
sub("import random\n","import random\nimport time\n")
sub("BET, FOLD, SHOW, GUI, SCALE = 0, 1, 2, 3, 4\n","BET, FOLD, SHOW, GUI, SCALE = 0, 1, 2, 3, 4\nSOLVE_POT, SOLVE_TIME, KEEP_TIME, OWN_MIX, OPP_MIX = 800, .15, .014, .03, .15\nSTREETS = {0: 0, 3: 1, 4: 2, 5: 3}\n")
sub("def unpack(text):",open(os.path.join(HERE, 'solver.py'),encoding='utf-8').read()+"def unpack(text):")
sub("        self.p = unpack(PROBS)       #","        self.arr = np.frombuffer(unpack(PROBS), dtype=np.uint8)\n        self.p = self.arr.tobytes()       #")
sub("    def nearest(self, key, put):","""    def grid(self, node, first=0, count=None):
        '''probs() for a whole run of buckets at once, without the shares pick() drops.'''
        n, gui = self.na[node], self.kind[node] == GUI
        nb = 2 * BG if gui else (BPRE, BF, BF, BR)[self.street[node]]
        rest = 0 if gui else self.f[node].index(1)
        o = self.off[node] + first + np.arange(count or nb)
        q = np.zeros((len(o), n))
        for a in range(n):
            if a != rest:
                b = self.arr[o >> 1]
                q[:, a] = np.where(o & 1, b & 15, b >> 4)
                o = o + nb
        q[:, rest] = 15 - q.sum(axis=1)
        q[q < 1.05] = 0
        return q / q.sum(axis=1, keepdims=True)

    def nearest(self, key, put):""")
sub("        self.watched = 0         # history entries already counted by observe\n","        self.watched = 0         # history entries already counted by observe\n        self.path = {}           # what both players did: entry -> (street, node, seat, action)\n        self.dealt = None        # all five board cards in deal order\n        self.solved = None\n")
sub("                    self.node = t.ch[self.node][g] if t.kind[self.node] == GUI else None\n","                    if t.kind[self.node] == GUI:\n                        self.path[k] = ('g', self.node, None, g)\n                    self.node = t.ch[self.node][g] if t.kind[self.node] == GUI else None\n")
sub("            fs, ch = t.f[self.node][:t.na[self.node]], t.ch[self.node]\n            if who == 'opp' and k not in","            fs, ch, at = t.f[self.node][:t.na[self.node]], t.ch[self.node], self.node\n            if who == 'opp' and k not in")
sub("            if e['action'] in ('check', 'call'):\n                self.node = ch[fs.index(1)]\n","            if e['action'] in ('check', 'call'):\n                if t.street[at] == STREETS[e['street_cards']]:\n                    self.path[k] = (e['street_cards'], at, t.pl[at], fs.index(1))\n                self.node = ch[fs.index(1)]\n")
sub("                    self.node = self.map_raise(fs, ch, before, who, other, put[who])\n","                    self.node = self.map_raise(fs, ch, before, who, other, put[who])\n                if self.node in ch[:len(fs)] and t.street[at] == STREETS[e['street_cards']]:\n                    self.path[k] = (e['street_cards'], at, t.pl[at], ch.index(self.node))\n")
sub("        t, node = self.t, self.node\n        if s.phase == 'guillotine':\n","        t, node = self.t, self.node\n        if s.street_cards == 5 and s.phase == 'bet':\n            try:\n                move = self.solve_river(info, s)\n            except Exception:\n                move = None\n            if move is not None:\n                return move\n        if s.phase == 'guillotine':\n            self.dealt = [cid(c) for c in s.board]\n")
sub("    # --- card features\n",open(os.path.join(HERE, 'bot_methods.py'),encoding='utf-8').read()+"    # --- card features\n")
open(sys.argv[2],'w',encoding='utf-8',newline='\n').write(s); print(sys.argv[2],len(s.encode()),'bytes'); assert len(s.encode())<2_000_000
