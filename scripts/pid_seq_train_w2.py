#!/usr/bin/env python
"""A sequence identity network trained for players it has NOT seen (METHOD_NOTES 2.39). Architecture, data and episode
objective are the rank session's M90 (AI_CUP_2026-1 scripts/m_series/m88_seqid.py --full; that module is imported read-only for
the model and the part readers). M90's accuracy on unseen players plateaus at 10-30k steps and falls afterwards while the
training players keep being learnt; the official players are all unseen. Changes offered here:
  --steps / --horizon   steps trained / the step where the cosine reaches zero (M90: 60,000; a 20k snapshot = --steps 20000
                        --horizon 60000)
  --drop                dropout (M90 0.1)
  --mask                ply masking in training: per game a share drawn from U(0, mask) of its plies has the trunk vector
                        replaced by the mean vector (zero after the model's standardisation)
  --ema                 decay of an exponential moving average of the weights, saved next to the raw state
Folds: net v trains on the players of folds 1-4 other than v; net -1 on folds 1-4. Fold 0 is not read into training or
evaluation (this repository never uses it); players without a fold train in every net, as in M90. The rank competition's
test games are not read.
  --fork <spec file>         several networks of one job on one shared copy of the games (see main_fork)
  --bank / --margin          cross-batch memory negatives, cosine margin (METHOD_NOTES 2.64)
  --cls-loss cosface         classification over all training players with a cosine margin (METHOD_NOTES 2.56)
  --rank-ep / --rank-ep-share   episodes of players of one rank class or band: hard negatives (METHOD_NOTES 2.55)
  --snap                     further checkpoints at given steps of one long run (METHOD_NOTES 2.51)
  --ext-ply / --ext-select   external players (METHOD_NOTES 2.46): per-ply parts of scripts/pid_ext_ply_extract.py and the
                        select.csv of scripts/ext_fox_select.py (game_key -> account). They train in every net (no fold),
                        are never in the held-out log, and fill --ext-share of every episode's players (default: drawn
                        like any other player).
  --sym-aug             every episode is seen under one random board symmetry (the played points are remapped; the trunk
                        vectors are kept): the network cannot tie a player to absolute corners, only to what is consistent
                        between the games of one episode (METHOD_NOTES 2.48)
  --p-ep                players per episode (M90: 256)
  --ext-share-end       the external share falls linearly from --ext-share to this value over the run (finish on the
                        competition's own players)
  --no-state            no resume file (saves 0.5 GB per network while it trains)
  --all-folds           fold 0 is read and trained on as well: net -1 then sees every training player, as the rank session's
                        net -1 (METHOD_NOTES 2.40). ONLY WITH THE USER'S CONSENT for fold 0; for official files only (no
                        simulation can score such a network). Held-out own games (results/m82/held_keys.json) are never trained on; for net v the ones of fold v
(unseen players) and of the training folds (seen players) are scored every --eval-every steps, as a log only: nothing is
selected on them (fixed step).
Outputs in --out: ckpt_<v>_<tag>.pt (raw state at the last step) and ckpt_<v>_<tag>e.pt (EMA state), both with the state
under "best_state" so that pid_v2_seq_embed.py / pid_v2_seq_finetune.py load them with --ckpt-suffix _<tag> / _<tag>e;
train_<v>_<tag>.json (history); state_<v>_<tag>.pt (resume point, removed at the end).
Run from the AI_CUP_2026-1 checkout: python -I <this> --net 1 --tag r1 ...
"""
import sys  # 匯入路徑、輸出與結束碼
from pathlib import Path  # 以路徑物件處理檔案

sys.path.append(str(Path(__file__).resolve().parent))  # 讓同資料夾的 pid_seq_train_w 可被匯入（放在搜尋路徑最後，不影響其他模組的解析順序）
import pid_seq_train_w as seq_train  # noqa: E402  三支訓練程式共用的本體（train）、棋局載入與 fork 驅動；它會自行匯入棋力 session 的 m88_seqid


def main(argv=None):  # 訓練一個序列網路
    """本檔的進入點：以第 2 級的視窗選項呼叫 pid_seq_train_w.py 的 train（三支訓練程式共用的本體）。"""
    return seq_train.train(argv, 2, __doc__)  # 本體在 pid_seq_train_w.py 的 train


def main_fork(argv):  # 同一份棋局 fork 出多個訓練行程
    """Several networks of one job on ONE copy of the games (METHOD_NOTES 2.57).
        pid_seq_train.py --fork <spec file> [--smoke] [--all-folds] [--ext-ply ...] [--ext-select ...]
    The games are read once into anonymous shared memory, then one trainer is forked per line of the spec file:
        <GPU id> <log file> <arguments of a normal run: --net v --tag t ...>
    A trainer sets its GPU before CUDA starts and writes to its log. Why: on the shared nodes every private copy (95-180 GB)
    is slow to allocate when the page cache is full, and eight copies run into the node's commit limit; /dev/shm is not
    reliable (it was full of another user's files on 25a-hgpn069)."""
    return seq_train.fork_networks(argv, main)  # 本體在 pid_seq_train_w.py 的 fork_networks（重複函式合併後的共用版本）


if __name__ == "__main__":  # 直接執行時
    sys.exit(main_fork(sys.argv[1:]) if "--fork" in sys.argv[1:] else main())  # 有 --fork 時走 fork 模式，否則訓練單一網路
