r'''
Play Guillotine Hold'em against a bot in your browser, on this PC only.

    play.cmd                      plays the contest bot (bot/pokerbot.py)
    play.cmd path\to\other.py     plays another bot file

You are seat A. The kit's own engine deals and scores; you have no clock.
Finished hands are added to hands.jsonl in this folder.
'''
import argparse
import json
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / 'engine-guillotine'
sys.path[:0] = [str(KIT), str(KIT / 'bots')]

from engine import engine  # noqa: E402
from engine.limits import Limits  # noqa: E402
from pkbot import (ActionCall, ActionCheck, ActionFold, ActionKeep, ActionRaise, ActionSacrifice,  # noqa: E402
                   BaseBot, parse_args, run_bot)
from pkbot.hands import handtype, score  # noqa: E402

LIMITS = Limits(per_action_ms=6 * 3600 * 1000, bank_ms=10 ** 9, startup_ms=20000)
SIMPLE = {'fold': ActionFold, 'check': ActionCheck, 'call': ActionCall, 'keep': ActionKeep}


class Stop(Exception):
    pass


class Table:
    '''What the browser shows, and what the player clicked.'''

    def __init__(self, bot):
        self.bot = Path(bot).resolve()
        self.cv = threading.Condition()
        self.v = 0
        self.match = 0          # goes up with every new match; an older match stops itself
        self.show = {'phase': 'starting'}
        self.reply = None
        self.total = 0
        self.played = 0

    def put(self, match, **show):
        with self.cv:
            if match != self.match:
                return
            self.v += 1
            self.reply = None
            self.show = show
            self.cv.notify_all()

    def wait_reply(self, match):
        with self.cv:
            self.cv.wait_for(lambda: self.reply is not None or match != self.match)
            if match != self.match:
                raise Stop
            r, self.reply = self.reply, None
            return r

    def state(self, seen, timeout=20):
        with self.cv:
            self.cv.wait_for(lambda: self.v != seen, timeout)
            return {'v': self.v, 'total': self.total, 'played': self.played, 'bot': self.bot.stem, **self.show}

    def click(self, v, data):
        with self.cv:
            if v != self.v or self.reply is not None:
                return False
            self.reply = data
            self.cv.notify_all()
            return True

    def new_match(self):
        with self.cv:
            self.match += 1
            self.v += 1
            self.reply, self.total, self.played = None, 0, 0
            self.show = {'phase': 'starting'}
            self.cv.notify_all()
            match = self.match
        threading.Thread(target=self.play, args=(match,), daemon=True).start()

    def play(self, match):
        def on_hand(no, hand, _ms):
            with self.cv:
                if match != self.match:
                    raise Stop
                self.total += hand.net['a']
                self.played = no
            final = finished(hand)
            with open(HERE / 'hands.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'bot': self.bot.stem, 'hand': no, **final}) + '\n')
            self.put(match, phase='over', hand=no, final=final)
            self.wait_reply(match)

        try:
            r = engine.run_match(self.bot, self.bot, seed=secrets.randbits(48), limits=LIMITS,
                                 launcher=Launcher(self, match), on_hand=on_hand)
            self.put(match, phase='done')
            if r.outcome['b'].category != 'ok':
                self.put(match, phase='error', text=f"The bot stopped: {r.outcome['b'].category}")
        except Stop:
            pass
        except Exception as e:
            self.put(match, phase='error', text=f'{type(e).__name__}: {e}')
            raise


def finished(hand):
    '''A finished hand with both players' cards, for the browser and the log.'''
    names = {}
    if hand.showdown:
        names = {s: handtype(score(list(hand.holes[s]) + list(hand.board))) for s in 'ab'}
    return {'net': hand.net['a'], 'showdown': hand.showdown, 'button': hand.button == 'a',
            'you': list(hand.dealt['a']), 'opp': list(hand.dealt['b']), 'board': list(hand.dealt_board),
            'doomed': hand.doomed, 'cut': hand.cut, 'you_gave': hand.sacrificed['a'], 'opp_gave': hand.sacrificed['b'],
            'you_made': names.get('a'), 'opp_made': names.get('b'), 'pot': hand.pot,
            'history': [{'street': e['street'], 'by': 'me' if e['seat'] == 'a' else 'opp', 'action': e['action'],
                         **{k: e[k] for k in ('to', 'card') if k in e}} for e in hand.history]}


class Human(BaseBot):
    def __init__(self, table, match):
        self.table, self.match = table, match

    def on_hand_start(self, info, s):
        self.table.put(self.match, phase='wait', view=s.view)

    def get_move(self, info, s):
        self.table.put(self.match, phase='act', view=s.view)
        try:
            r = self.table.wait_reply(self.match)
        except Stop:
            return ActionFold()
        shown = {**s.view, 'legal_actions': [], 'raise_bounds': None}
        self.table.put(self.match, phase='wait', view=shown)
        if r['kind'] == 'raise':
            return ActionRaise(int(r['to']))
        if r['kind'] == 'sacrifice':
            return ActionSacrifice(r['card'])
        return SIMPLE[r['kind']]()


class Seat:
    '''The player's seat, run in a thread where the engine expects a process.'''
    output = b''

    def __init__(self, table, match, args):
        self.t = threading.Thread(target=run_bot, args=(Human(table, match), parse_args(args)), daemon=True)
        self.t.start()

    def poll(self):
        return None if self.t.is_alive() else 0

    def wait(self, timeout):
        self.t.join(timeout)
        return self.poll()

    def kill(self):
        pass


class Launcher(engine.SubprocessLauncher):
    def __init__(self, table, match):
        super().__init__()
        self.table, self.match = table, match

    def launch(self, seat, bot_path, args, pass_fds, limits):
        if seat == 'a':
            return Seat(self.table, self.match, args)
        return super().launch(seat, bot_path, args, pass_fds, limits)


def valid(show, d):
    '''Only moves the engine will accept: a slip of the mouse never costs a hand.'''
    if show['phase'] == 'over':
        return d.get('kind') == 'next'
    if show['phase'] != 'act' or d.get('kind') not in show['view']['legal_actions']:
        return False
    if d['kind'] == 'raise':
        b = show['view']['raise_bounds']
        return type(d.get('to')) is int and b['min'] <= d['to'] <= b['max']
    return d['kind'] != 'sacrifice' or d.get('card') in show['view']['my_cards']


def handler(table, port):
    here = f'127.0.0.1:{port}'

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def out(self, code, body, kind='application/json'):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get('Host') != here:
                return self.out(403, {})
            path, _, q = self.path.partition('?')
            if path == '/':
                return self.out(200, (HERE / 'table.html').read_bytes(), 'text/html; charset=utf-8')
            if path == '/state':
                return self.out(200, table.state(int(q) if q.lstrip('-').isdigit() else -1))
            self.out(404, {})

        def do_POST(self):
            if self.headers.get('Host') != here or self.headers.get('Origin', f'http://{here}') != f'http://{here}':
                return self.out(403, {})
            try:
                d = json.loads(self.rfile.read(min(4096, int(self.headers.get('Content-Length', 0)))) or b'{}')
            except ValueError:
                return self.out(400, {})
            if self.path == '/new':
                table.new_match()
                return self.out(200, {'ok': True})
            if self.path == '/act':
                return self.out(200, {'ok': valid(table.show, d) and table.click(d.get('v'), d)})
            self.out(404, {})

    return H


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('bot', nargs='?', default=str(HERE.parent / 'bot' / 'pokerbot.py'))
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--no-open', action='store_true')
    a = p.parse_args()
    if not Path(a.bot).is_file():
        sys.exit(f'no such bot: {a.bot}')
    table = Table(a.bot)
    server = ThreadingHTTPServer(('127.0.0.1', a.port), handler(table, a.port))
    server.daemon_threads = True
    table.new_match()
    url = f'http://127.0.0.1:{a.port}/'
    print(f'Playing against {table.bot.name} at {url}  (close this window to stop)', flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
