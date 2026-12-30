# Mock Pokerbot

A bot for **Guillotine Hold'em**, a heads-up no-limit Hold'em variant from the ISTC Pokerbots Mock.

The bot plays a strategy trained offline with Monte Carlo counterfactual regret minimisation (MCCFR), and adjusts it during a match with a small neural network that reads the opponent's habits. Everything ships in one Python file.

## The game

- 1,000 hands a match, 5,000-chip stacks reset every hand, blinds 10/20.
- Pre-flop, flop and turn are normal Hold'em. There is no bet between the river card and the guillotine.
- **Guillotine:** the highest board card is "doomed". Both players choose at the same time to **keep** their cards or **sacrifice** one hole card.
  - Both keep, or both sacrifice: the doomed card is cut and both players hold two cards.
  - Exactly one sacrifices: the doomed card stays, and that player goes on with one hole card.
- One last betting round, then showdown.

Limits for a bot: one `.py` file of at most 2 MB, 30 seconds of thinking a match, 2 seconds an action, 1 GB of memory, one CPU core.

## How it works

```
real matches ──> opponent model ──┐
                                  v
              trainer (MCCFR) ──> strategy ──> packed into one .py file ──> bot
                                  │                                          ^
                                  └──> adapting network ─────────────────────┘
```

1. **Smaller game.** Hands are grouped by equity against a random hand (simulated with the guillotine rule) and by the chance of making trips or better: 169 groups pre-flop, 180 on the flop and turn, 36 on the river. Keep/sacrifice has its own 480 groups per seat. The betting tree uses a few bet sizes per spot plus all-in, and has about 149,000 nodes.
2. **Training.** `training/trainer.c` runs MCCFR on many threads. Part of the practice is self-play, and part is against neural models of real opponents. The share of each is a setting.
3. **Opponent model.** `opponent_model/` learns from finished matches how each player folds, calls, bets and sacrifices, given their real cards, with a short learned profile per player.
4. **Adapting.** The bot counts how often its opponent folds, bets and raises compared with normal. A network with two hidden layers (96 and 48 units) turns those habits into small shifts of the strategy. It shifts less when little has been seen, or when the opponent looks balanced.
5. **Packing.** Probabilities are stored in 4 bits each, compressed with LZMA and base85-encoded, so the strategy, the tree and the network fit in about 1.5 MB.
6. **Playing.** The bot follows the hand down the tree and maps unusual bet sizes to the nearest ones it knows. It checks large bets again with pot odds, and falls back to equity rules if it leaves the tree.

### Live river solver (experimental)

`river_solver/` solves the actual river spot during play instead of using the table. It estimates both players' possible hands from the betting so far, then runs CFR+ in numpy, in about 0.2 seconds a spot. It is **not part of `bot/pokerbot.py`**. Its weak point is the estimate of the opponent's hands, which assumes they play like the bot itself.

## Layout

| Folder | What is in it |
|---|---|
| `bot/` | `pokerbot.py`, the finished bot. `template.py`, `build.py` and `pack.py` build it from a trained strategy |
| `training/` | `trainer.c` (MCCFR), `adapt_data.c` and `adapt_net.py` (the adapting network), `deep3.h` (runs the opponent model in C) |
| `opponent_model/` | feature extraction and the opponent network |
| `river_solver/` | the live river solver, a demo, and a script that adds it to a built bot |
| `tools/` | plays matches between bots and scores them |
| `play/` | play against the bot in your browser |

## Setup

Needs Python 3.12. The training programs also need Windows and `gcc`.

```
git clone https://github.com/ISTC27/engine-guillotine.git
cd engine-guillotine
python engine/cli.py setup
```

Clone the kit inside this folder, or set `POKERBOTS_KIT` to where it is. Then run everything below with the kit's Python (`engine-guillotine/.venv`).

## Use

**Play against it** (Windows): run `play/play.cmd`. A page opens in your browser.

**Run matches between bots:**

```
python tools/play_matches.py bot/pokerbot.py 12 result.json path/to/other_bot.py
python tools/score.py result.json
```

**Try the river solver:**

```
python river_solver/demo.py
python river_solver/add_solver.py bot/pokerbot.py bot_with_solver.py
```

## Train your own

Match data, opponent models and trained strategies are not in the repo.

```
gcc -O3 -march=native -ffast-math -o trainer.exe training/trainer.c -lm
gcc -O3 -march=native -ffast-math -o adapt_data.exe training/adapt_data.c -lm

# 1. features from finished matches, then the opponent model: one part per street, one for the guillotine, then join
python opponent_model/feat.py matches.json
python opponent_model/feat3.py matches.json
python opponent_model/feat5.py matches.json
python opponent_model/gput.py matches.json
python opponent_model/deep.py matches.json opponents.bin 0      # and 1, 2, 3, g
python opponent_model/deep.py matches.json opponents.bin join

# 2. strategy: 5M deals, 18 minutes, 12 threads, 80% of practice against the models
set RICH=opponents.bin
trainer.exe 5000000 1080 12 strategy.bin 0.8

# 3. adapting network. HANDS is the first number on the last line adapt_data prints
adapt_data.exe 100 8 strategy.bin adapt.bin 0
set HANDS=...
python training/adapt_net.py adapt.bin 12 net.bin

# 4. one file
python bot/build.py strategy.bin adapt.bin.nodes net.bin my_bot.py
```

The options of each C program are listed at the top of its source file.
