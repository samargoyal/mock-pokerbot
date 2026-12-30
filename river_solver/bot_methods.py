    # --- solving big river pots live

    def ranges(self, s):
        '''How likely each two-card hand is for the button and the big blind when the river betting starts, from what both did.'''
        if 'ranges' in self.cache:
            return self.cache['ranges']
        t, board = self.t, self.dealt
        w = [np.where(HAS[board].any(axis=0), 0.0, 1.0) for _ in (0, 1)]
        bucket, us = {}, 1 if s.is_bb else 0

        def seen(seat, p):
            mix = OWN_MIX if seat == us else OPP_MIX
            w[seat] *= (1 - mix) * p + mix * float((w[seat] * p).sum() / max(1e-12, w[seat].sum()))
            w[seat] /= max(1e-12, w[seat].max())

        for k in sorted(self.path):
            street, node, seat, a = self.path[k]
            if street == 'g':
                b = all_cut_buckets(board)
                for st, x in ((0, a & 1), (1, a >> 1)):
                    seen(st, t.grid(node, st * BG, BG)[b][:, x])
            elif street < 5:
                if street not in bucket:
                    bucket[street] = PREB if street == 0 else all_buckets(board[:street], 24, self.np_rng)
                seen(seat, t.grid(node)[bucket[street]][:, a])
        self.cache['ranges'] = w
        return w

    def solve_river(self, info, s):
        '''The river action from a fresh solution of this exact spot, or None to use the table.'''
        base = (s.pot - s.my_wager - s.opp_wager) // 2
        stack = STACK - base
        if not self.dealt or len(self.dealt) != 5 or 2 * base < SOLVE_POT or stack <= 0:
            return None
        if info.time_bank < 1.5 + KEEP_TIME * (1001 - info.round_num):
            return None
        w = self.ranges(s)
        board = [cid(c) for c in s.board]
        m = MASK[board].sum(axis=0)
        us = 1 if s.is_bb else 0
        gone = [None, None]
        gone[us], gone[1 - us] = (cid(c) if c else None for c in (s.my_sacrificed_card, s.opp_sacrificed_card))
        hand = sorted(cid(c) for c in s.my_hand)
        parts = []
        for seat in (0, 1):
            ok = w[seat] > 0
            if gone[1 - seat] is not None:
                ok = ok & ~HAS[gone[1 - seat]]
            c = gone[seat]
            if c is None:
                i = np.nonzero(ok)[0]
                parts.append((HANDS[i], HMASK[i], w[seat][i]))
            else:
                i = np.nonzero(ok & HAS[c])[0]
                x = HANDS[i].sum(axis=1) - c
                sc = score_masks(m + MASK[np.append(x, c)])
                parts.append((np.stack([x, np.full(len(x), -1)], axis=1), MASK[x], w[seat][i] * np.where(sc[:-1] >= sc[-1], 1, .1)))
        if gone == [None, None]:
            cards, masks, r = parts[0][0], parts[0][1], [parts[0][2], parts[1][2]]      # the same hands on both sides: only the board is out
        else:
            cards, masks = np.concatenate([parts[0][0], parts[1][0]]), np.concatenate([parts[0][1], parts[1][1]])
            r = [np.concatenate([parts[0][2], np.zeros(len(parts[1][2]))]), np.concatenate([np.zeros(len(parts[0][2])), parts[1][2]])]
        want = hand if len(hand) == 2 else [hand[0], -1]
        mine = (cards == np.array(want)).all(axis=1)
        if mine.sum() != 1:
            return None
        r = [v / v.max() for v in r]
        r[us] = np.where(mine, np.maximum(r[us], .1), r[us])
        keep = (r[0] > .002) | (r[1] > .002) | mine
        cards, masks, r, mine = cards[keep], masks[keep], [v[keep] for v in r], mine[keep]
        path = []
        for e in s.history:
            if e['street_cards'] == 5 and e['action'] in ('check', 'raise'):
                path.append('check' if e['action'] == 'check' else e['to'])
        g = River(cards, score_masks(m + masks), 2 * base, stack, path)
        if g.here is None or g.nodes[g.here]['pl'] != 1 - us:
            return None
        self.rounds = g.solve(r[1], r[0], 400, SOLVE_TIME)
        nd = g.nodes[g.here]
        p = g.strat(nd, True)[:, np.nonzero(mine[g.order])[0][0]]
        self.solved = (nd['names'], p)
        a = nd['names'][self.pick(p.tolist())]
        if a == 'fold':
            return ActionFold()
        if a == 'check':
            return ActionCheck()
        if a == 'call' or not s.can_act(ActionRaise):
            return ActionCall() if s.cost_to_call else ActionCheck()
        lo, hi = s.raise_bounds
        return ActionRaise(min(hi, max(lo, int(round(a)))))

