---
license: cc-by-4.0
library_name: chessds-dsc
tags: [chess, move-prediction, human-behavior, safetensors]
---

# DSC-315M-FEN

DSC-315M-FEN is a neural model that predicts human chess moves, with a focus on master and grandmaster play. It independently reimplements and extends Chessformer, the architecture introduced by the Maia-3 team of Monroe, Eilender, Chalmers, Tang and Anderson ([paper](https://arxiv.org/abs/2605.19091), [code](https://github.com/CSSLab/maia3)), with additional inputs for game context. Trained on high-rated games and fine-tuned on classical over-the-board play, it assigns a probability to every legal move from the position, ratings and game context. It is the most accurate DSC FEN model.

This FEN model is trained for single-position input and never uses previous positions. The main model `dsc-315m` accepts up to 7 previous positions. DSC-315M-FEN also returns auxiliary win / draw / loss probabilities for the side to move.

| Identity | Value |
|---|---|
| Model | `dsc-315m-fen`; artifact `dsc-315m-fen-v1`; [ChessDS/DSC-315M-FEN](https://huggingface.co/ChessDS/DSC-315M-FEN), tag `v1` |
| Weights | `dsc-315m-fen-v1.safetensors`, 1,258,550,352 bytes, fp32; sha256 `dc547f7df04aec2ce4754ba04ed7f960feba87a21ebf79cc153c9c1c3ff81d63` |
| Config | `dsc-315m-fen-v1.json`; sha256 `5d7a40f98e81340b932a8952059fa7624356188fd466a817c68596669fa7288e` |
| Architecture | 22 layers, width 1280, 40 attention heads, query and key normalisation in every layer; 314,624,966 parameters |

FEN models are trained to predict from a single board position. Their name comes from FEN (Forsyth–Edwards Notation), the format used to describe that position. They use the position, side to move, castling rights, en passant square and halfmove clock, plus the players' ratings and game context you supply and, optionally, whether the position has occurred before, which a FEN does not record. They never use previous positions. Omitted ratings default to 2578 for each player, the average rating in the GM-level classical fine-tuning set. Omitted game context defaults to classical and FIDE.

All variants share these defaults. Repetition flags come from a complete move stack or explicit `repetition=(seen_once_before, seen_twice_before)`. Without either, repetition is treated as absent. Ratings, time control and rating system can be supplied independently; venue is derived from the rating system.

## Training and evaluation

Pretraining: 1,799,995,392 sampled positions (1,326,209,024 distinct) from Lichess games (June 2020–December 2025; both players 2200+ in rapid and classical, 2500+ in blitz; no bullet; CC0) and The Week in Chess over-the-board games (issues 1–1642, to April 2026). A Lichess move made with under 30 seconds remaining, and every later move of that game, was not used as a target. Fine-tuning: 71,491,584 positions, two passes through 437,051 classical over-the-board games with both players 2400+. Evaluation games were excluded from all training by game fingerprint.

Every move is scored. Held-out set: 81,939 classical 2400+ games, 6,698,641 moves; two of 81,941 games omitted (one cannot be replayed, one starts from a set-up position). “Real” means each player's recorded rating. No evaluation on games played after training exists yet for this model.

Game list: `heldout_games.csv` in this repository lists the 81,939 games, one row per game with its fingerprint, date and both recorded ratings. The fingerprint is the SHA-256 of the start position's FEN, `|standard|` and the moves in UCI separated by spaces; two games with the same moves share one (357 games repeat another game's moves). With python-chess:

```python
import hashlib
def fingerprint(game):  # a chess.pgn.Game
    moves = " ".join(move.uci() for move in game.mainline_moves())
    return hashlib.sha256(f"{game.board().fen()}|standard|{moves}".encode()).hexdigest()
```

| Set / ratings, history | Model | top-1 | top-3 | log loss |
|---|---|---:|---:|---:|
| Held-out / real, no history | DSC-315M-FEN | 62.94% | 89.85% | 1.0300 |
| Held-out / real, no history | DSC-150M-FEN | 61.84% | 89.19% | 1.0633 |
| Held-out / real, no history | Maia-3 79M | 55.73% | 84.95% | 1.2798 |
| Held-out / real, no history | Maia-3 23M | 54.11% | 83.78% | 1.3319 |
| Held-out / real, history | DSC-315M (main model, for reference) | 64.03% | 90.39% | 0.9988 |

Maia-3 used the same positions and ratings, without history; it has no time-control or rating-system input. FIDE ratings were passed without conversion. DSC was fine-tuned on classical over-the-board games; Maia-3 was trained on Lichess.

The held-out scores of DSC-315M-FEN were computed in fp32 with TF32 off on NVIDIA H100 GPUs; the DSC-150M-FEN and Maia-3 references, also in fp32 with TF32 off, on NVIDIA RTX PRO 4500 GPUs.

## Usage

Ready-to-run UCI downloads for Windows x64, Linux x64, Apple silicon Mac and Intel Mac are in this repository at tag `v1` (`dsc-315m-fen-1-<platform>.zip`; `.tar.gz` for Linux): extract the whole folder and select `dsc-315m-fen` in your chess GUI; no Python installation is needed. The Apple silicon downloads need macOS 26 or later; the Intel Mac downloads need macOS 10.13.6 or later. On a Mac, first run the one Terminal line on the [first-run page](https://github.com/ChessDS/chessds-dsc/blob/main/standalone/MACOS_FIRST_RUN.md).

Install: `pip install "git+https://github.com/ChessDS/chessds-dsc.git@v1"`. Model downloads are cached and sha256-verified.

```python
import chess
from chessds_dsc import DSC
model = DSC.load("dsc-315m-fen")
board = chess.Board(); board.push_san("e4")
pred = model.predict(board, white_elo=2700, black_elo=2650)
```

UCI: `dsc-uci --model dsc-315m-fen`, or `dsc-315m-fen` to play the most probable move. The selected model determines whether previous positions can be used. Main-model presets enable `--use-uci-history`, which feeds preceding positions from `position ... moves ...` to main-model weights. Without it, the same main weights receive no previous positions; they do not become the separately trained FEN model. FEN weights always ignore previous positions. A complete move list supplies repetition even without that flag.

`OutputMode=likelihood-wdl` (default) uses the same `score cp` / `wdl` line format as the Maia-3 engine, from this model's own WDL head after each candidate move, viewed from the mover's side, plus move probabilities. These are not engine evaluations. `likelihood` sends probabilities as `info string ... (P: ...)` lines; opt-in `probability-as-score` displays move probabilities in score fields. `MultiPV` truncates without rescaling; `Temperature` and `TopP` affect the move played, not the reported probabilities.

Speed and memory, CPU only, no GPU needed: on an Apple M1 Max, one position takes about 90 ms in `likelihood` mode and 300 ms in the default `likelihood-wdl` mode with five candidate moves; the engine process uses about 2.5 GB of memory. On a 4-vCPU Intel Xeon cloud machine (AWS c7i.xlarge, PyTorch with 2 threads), one forward pass over two positions takes about 0.41 s.

- Evaluated on classical games with both players 2400+; performance below that level and on rapid, blitz or bullet is unmeasured.
- The raw WDL head is an auxiliary training output. Do not rely on it as a standalone game-result forecast; in our 23M tests it was less accurate than dedicated result models.
- No search: depth 1; clock and movetime settings do not change the prediction.

ChessDS's full move and result models combine neural outputs, including this model's, with Stockfish evaluations and other features, and are more accurate than any network alone. They are released at the same time, separately from this package, as ChessDS CHOMP (Chess Human Outcome and Move Prediction), a UCI engine under GPL-3.0-or-later: https://huggingface.co/ChessDS/chessds-chomp.

Weights: the model files (`dsc-315m-fen-v1.safetensors` and `dsc-315m-fen-v1.json`) are copyright 2026 Albert W. Hamood (ChessDS, https://chessds.com) and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribution: "Albert W. Hamood / ChessDS", with a link to https://chessds.com/. [Inference code](https://github.com/ChessDS/chessds-dsc): GPL-3.0-or-later, including its python-chess dependency.

No Maia-3 code, weights or outputs were used in developing or training this model. The released Maia-3 weights ([UofTCSSLab/Maia3-79M](https://huggingface.co/UofTCSSLab/Maia3-79M), [Maia3-23M](https://huggingface.co/UofTCSSLab/Maia3-23M)) were run only for the comparison rows; the Maia-3 code (AGPL-3.0) is neither included in nor required by the inference package.

## Thanks

ChessDS builds on the work of others: the Maia team, the Leela Chess Zero project, the Stockfish developers, Lichess and its players, Mark Crowther's The Week in Chess, and the open-source projects these models run on, among them LightGBM, PyTorch and python-chess. Thank you. None of them made, reviewed or endorsed this release.

## Citation

DSC builds on the Chessformer architecture introduced by Maia-3 ([paper](https://arxiv.org/abs/2605.19091), [code](https://github.com/CSSLab/maia3), [models](https://huggingface.co/collections/MaiaChess/maia3), [maiachess.com](https://maiachess.com)). If you use this model, please cite the Chessformer paper, as its authors ask, and DSC:

```bibtex
@inproceedings{monroe2026chessformer,
title={Chessformer: A Unified Architecture for Chess Modeling},
author={Daniel Monroe and George Eilender and Philip Chalmers and Zhenwei Tang and Ashton Anderson},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=2ltBRzEHyd}
}
```

```bibtex
@misc{hamood2026dsc,
title={DSC: Human Chess Move Prediction Models},
author={Albert W. Hamood},
year={2026},
publisher={ChessDS},
howpublished={\url{https://chessds.com/}},
note={Weights: \url{https://huggingface.co/ChessDS}; code: \url{https://github.com/ChessDS/chessds-dsc}}
}
```
