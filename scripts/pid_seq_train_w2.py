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
import argparse  # 命令列參數
import copy  # 複製網路作為 EMA
import json  # 讀取留出清單、寫出訓練紀錄
import math  # 餘弦學習率排程
import sys  # 匯入路徑、輸出與結束碼
import time  # 計時
from pathlib import Path  # 以路徑物件處理檔案

import numpy as np  # 棋局陣列與抽樣

AICUP1 = Path.cwd()  # 須在 AI_CUP_2026-1 的根目錄執行
sys.path[:0] = [str(AICUP1 / "src"), str(AICUP1 / "scripts/m_series")]  # 借用棋力 session 的模組（唯讀）
import m88_seqid as M  # noqa: E402  M90 的模型、超參數與分段檔讀取函式
sys.path.append(str(Path(__file__).resolve().parent))  # 讓同資料夾的 pid_seq_train_w 可被匯入（放在搜尋路徑最後，不影響其他模組的解析順序）
import pid_seq_train_w as tw  # noqa: E402  共用的棋局載入、fork 驅動與訓練函式內的工具（本檔沿用）

T = M.T_MAX  # 每局最多 256 手
PROTO_GAMES = 16  # 評估用原型：每位玩家最多取這麼多局訓練棋局（固定的選擇）


_rss_gb, load_games = tw._rss_gb, tw.load_games  # 常駐記憶體讀數與棋局載入：與 pid_seq_train_w.py 相同，直接沿用（共享記憶體的旗標與預載資料也放在該模組）
pid_sup = None  # 有監督特徵的工具模組；main 在 --sup-dims 時才匯入並綁到這個名稱


def main(argv=None):  # 訓練一個序列網路
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 說明取模組說明的第一行
    ap.add_argument("--net", type=int, required=True, help="1-4: the fold left out (never sees its players); -1: folds 1-4")  # 網路編號：留出的折，或 -1
    ap.add_argument("--tag", required=True)  # 檢查點檔名中的標記
    ap.add_argument("--out", default="/work/u2507115/pid_v2/seqnet")  # 輸出資料夾（叢集上的絕對路徑）
    ap.add_argument("--steps", type=int, default=25000)  # 訓練步數
    ap.add_argument("--horizon", type=int, default=None, help="cosine horizon (default: --steps)")  # 餘弦排程降到零的步數
    ap.add_argument("--drop", type=float, default=0.1)  # dropout 比例
    ap.add_argument("--mask", type=float, default=0.0)  # 遮手比例的上限
    ap.add_argument("--ema", type=float, default=0.999)  # EMA 的衰減率
    ap.add_argument("--seed", type=int, default=0)  # 隨機種子：抽樣、初始化與 --fix-chan／--ext-bag 的子集
    ap.add_argument("--eval-every", type=int, default=5000)  # 留出評估的間隔步數
    ap.add_argument("--smoke", action="store_true")  # 煙霧測試
    ap.add_argument("--ext-ply", nargs="*", default=None, help="one or more directories of external per-ply parts")  # 外部棋局的逐手分段檔資料夾
    ap.add_argument("--ext-select", nargs="*", default=None, help="the select.csv files that name their accounts")  # 外部帳號的 select.csv
    ap.add_argument("--sup-ply", nargs="*", default=None, help="directories of scripts/pid_sup_ply_extract.py parts (supervised per-ply features; METHOD_NOTES 2.88)")  # 有監督逐手特徵的資料夾
    ap.add_argument("--sup-stats", default=None, help="the stats file of the supervised stores (pid_sup.write_stats): one scale for all of them")  # 有監督特徵的共同尺度
    ap.add_argument("--sup-dims", type=int, nargs=2, default=None, metavar=("FROM", "TO"), help="put the supervised features into these input dimensions (0 64: in place of the pooled half, 64 128: of the played-point half)")  # 有監督特徵放入的輸入維度
    ap.add_argument("--sup-only", action="store_true", help="with --sup-dims: every other input dimension is set to its mean")  # 其他輸入維度設為平均
    ap.add_argument("--sup-require", action="store_true", help="train only on games that have supervised features (the same games for every arm of the probe)")  # 只用有監督特徵的棋局
    ap.add_argument("--sup-name", default=None, help="name of the supervised feature set, recorded in the checkpoint so that the pool fine-tune reads the matching pool features (None: the first set, METHOD_NOTES 2.88; js: the joint projection with the policy-expected vector + 4 scalars, 2.110)")  # 有監督特徵組的名稱（寫入檢查點）
    ap.add_argument("--ext-second", nargs="*", default=None, help="second.csv files of experiments/ext_fox_census.py: external games are also read from the other player's side")  # 外部棋局也從另一方讀取
    ap.add_argument("--no-second", action="store_true", help="leave the second-side rows out (a control arm inside a job that loaded them)")  # 對照臂：排除第二方的列
    ap.add_argument("--ext-deep", nargs="*", default=None, help="select.csv files (also given in --ext-select) of DEEPER selections: more games of accounts selected before (METHOD_NOTES 2.126)")  # 較深的選取
    ap.add_argument("--no-deep", action="store_true", help="leave the games of the deeper selections out (a control arm inside a job that loaded them)")  # 對照臂：排除較深選取的棋局
    ap.add_argument("--ext-share", type=float, default=None, help="share of an episode's players that are external (default: no quota)")  # 每個情節中外部玩家的佔比
    ap.add_argument("--shape-win", type=int, default=0, help="METHOD_NOTES 2.170 (probe W): the stones in an N x N window around every ply's point as one more input, read by a small convolutional encoder trained with the network (scripts/pid_win.py); stored in the checkpoint under win, the loaders rebuild it")  # 棋形視窗的邊長（0＝不用）
    ap.add_argument("--shape-age", type=int, default=0, help="METHOD_NOTES 2.192 (pid_win2.py): 1 = every stone of the window also carries how long ago it was played (eight buckets)")  # 視窗中的棋子帶年齡
    ap.add_argument("--shape-prev", type=int, default=0, help="METHOD_NOTES 2.192 (pid_win2.py): 1 = a second window around the previous ply's point, read by its own encoder")  # 第二個視窗（上一手周圍）
    ap.add_argument("--arch", default=None, help="D,LAYERS,HEADS,FFN of the transformer (M90: 384,8,8,1536); stored in the checkpoint, the loaders rebuild the same network")  # Transformer 的寬度、層數、注意力頭數與 FFN
    ap.add_argument("--sym-aug", action="store_true")  # 棋盤對稱擴增
    ap.add_argument("--drop-open", type=float, default=0.0, help="share of the games of a batch whose opening is hidden (board vectors and played points of the first K plies, "  # 隱藏開局的棋局比例
                                                                 "K drawn in 20 .. --drop-open-max): the network must also tell players apart from the middle game (METHOD_NOTES 2.60)")  # K 取 20 到 --drop-open-max：網路也得從中盤分辨玩家
    ap.add_argument("--drop-open-max", type=int, default=100)  # 隱藏開局手數的上限
    ap.add_argument("--sym-game", action="store_true", help="with --sym-aug: every GAME gets its own random board symmetry (orientation carries no identity then) instead of one per episode")  # 每局各自的對稱
    ap.add_argument("--p-ep", type=int, default=None)  # 每個情節的玩家數
    ap.add_argument("--ext-share-end", type=float, default=None)  # 外部佔比在訓練結束時的值
    ap.add_argument("--no-state", action="store_true")  # 不寫續跑檔
    ap.add_argument("--bank", action="store_true", help="cross-batch memory (METHOD_NOTES 2.64): every training player's prototype from its last visit is a negative "  # 跨批次記憶庫
                                                        "for the games of later episodes, so the most similar players are present at every step, not only the 255 of the episode")  # 讓最相似的玩家每一步都在負例中，不只情節內的 255 位
    ap.add_argument("--bank-start", type=int, default=1000, help="first step that uses the memory")  # 開始使用記憶庫的步數
    ap.add_argument("--bank-ema", action="store_true", help="the memory holds prototypes computed by the EMA network (slowly moving, as a momentum encoder) instead of the online one")  # 記憶庫改存 EMA 網路的原型
    ap.add_argument("--bank-age", type=int, default=0, help="only memory entries written in the last this many steps count (0: all)")  # 記憶庫項目的有效步數
    ap.add_argument("--bank-ramp", type=int, default=0, help="steps over which the memory's share of the loss rises from 0 to 1 after --bank-start")  # 記憶庫損失比重的爬升步數
    ap.add_argument("--win", type=float, default=0.0, help="share of the games of a batch shown only through a random window of plies (true ply positions kept; the rest hidden); "  # 只顯示隨機手數視窗的棋局比例
                                                           "evaluation always reads whole games (METHOD_NOTES 2.66; the rank session's idea)")  # 評估時一律讀整局（棋力 session 的想法）
    ap.add_argument("--win-len", type=int, nargs="+", default=[64, 128])  # 隨機視窗的長度選項
    ap.add_argument("--bank-topk", type=int, default=0, help="only the k highest memory negatives of each game (0: all)")  # 每局只用分數最高的 k 個記憶庫負例
    ap.add_argument("--margin", type=float, default=0.0, help="cosine margin taken off a game's score against its own player")  # 餘弦間隔
    ap.add_argument("--cls-loss", choices=("none", "cosface"), default="none",  # 對全部訓練玩家的分類損失
                    help="classification over ALL training players with an additive cosine margin (face / speaker recognition; METHOD_NOTES 2.56): "  # 加性餘弦間隔的分類（人臉／語者辨識的做法）
                         "every step each game is told apart from every player's centre, not only from the 255 others of its episode")  # 每一步每局都要與所有玩家的中心區分，不只情節內的另外 255 位
    ap.add_argument("--cls-margin", type=float, default=0.2)  # 分類的餘弦間隔
    ap.add_argument("--cls-scale", type=float, default=30.0)  # 分類的尺度
    ap.add_argument("--cls-weight", type=float, default=1.0)  # 分類損失的比重
    ap.add_argument("--no-episode-loss", action="store_true", help="train with the classification loss alone")  # 只用分類損失
    ap.add_argument("--share-dir", default=None, help="a directory in shared memory (/dev/shm/...): the game arrays are built there once and mapped by every network of the job")  # 共用記憶體資料夾
    ap.add_argument("--prepare-only", action="store_true", help="build the shared arrays and stop")  # 只建立共用陣列
    ap.add_argument("--rank-ep", choices=("class", "band"), default=None,  # 依棋力等級組成情節（困難負例）
                    help="hard negatives (METHOD_NOTES 2.55): an episode's competition players come from ONE rank class (class) or from a class and its two neighbours (band), "  # 競賽玩家取自同一等級（class），或該等級加上相鄰兩級（band）
                         "its external accounts from one rank folder; classes and folders drawn in proportion to their players")  # 外部帳號取自同一個等級資料夾；等級與資料夾依玩家數比例抽
    ap.add_argument("--rank-ep-share", type=float, default=1.0, help="share of the steps drawn that way; the others are drawn as before")  # 依等級組情節的步數比例
    ap.add_argument("--fix-chan", type=float, default=0.0, help="this network never sees a fixed random share of the 128 input dimensions (its own subset, from --seed): their scale is set so large that they standardise to zero, in training and wherever the checkpoint is used (METHOD_NOTES 2.97)")  # 固定不看的輸入維度比例
    ap.add_argument("--ext-bag", type=float, default=0.0, help="this network trains on a random share of the external accounts (its own subset, from --seed)")  # 每個網路只用部分外部帳號
    ap.add_argument("--ema-only", action="store_true", help="write only the EMA checkpoints (official networks: the raw ones are never used)")  # 只寫 EMA 檢查點
    ap.add_argument("--snap", nargs="*", type=int, default=[], help="also write the checkpoints at these steps, as ckpt_<net>_<tag>k<step/1000>[e].pt (snapshots of one long run)")  # 另存快照的步數
    ap.add_argument("--m-ep", type=int, default=None, help="games per player in an episode (default 8; METHOD_NOTES 2.69)")  # 情節中每位玩家的局數
    ap.add_argument("--min-games", type=int, default=None, help="an EXTERNAL account trains with at least this many usable games (default 8); competition players always need 8")  # 外部帳號參與訓練的最少局數
    ap.add_argument("--mask-pos", type=float, default=0.0, help="per game a random share up to this of the plies have their played POINT hidden (the board vectors stay): the complement of --mask (METHOD_NOTES 2.80)")  # 只隱藏落點的比例上限
    ap.add_argument("--mask-both", action="store_true", help="--mask hides the played point of the masked plies as well (whole plies dropped at random)")  # 遮手時連落點一起隱藏
    ap.add_argument("--chan-drop", type=float, default=0.0, help="per game every one of the 128 input dimensions is replaced by its mean with this probability")  # 每一維換成平均的機率
    ap.add_argument("--drop-tail", type=float, default=0.0, help="share of the games of a batch whose plies from a random ply K on are hidden (K uniform in --drop-tail-min .. 220)")  # 隱藏後段的棋局比例
    ap.add_argument("--drop-tail-min", type=int, default=100)  # 後段起點 K 的下限
    ap.add_argument("--jitter", type=float, default=0.0, help="Gaussian noise on the per-ply trunk vectors in training, in units of each dimension's standard deviation (METHOD_NOTES 2.72)")  # 主幹向量的高斯雜訊
    ap.add_argument("--smooth", type=float, default=0.0, help="label smoothing of the episode loss")  # 標籤平滑
    ap.add_argument("--ext-max-plies", type=int, default=0, help="external games are shown only up to this ply (0: all; as if they had been stored that short; METHOD_NOTES 2.70)")  # 外部棋局的手數上限
    ap.add_argument("--ext-cap", type=int, default=0, help="use only the first this many games of every external account (0: all)")  # 每個外部帳號的局數上限
    ap.add_argument("--ext-accounts", type=int, default=0, help="use only this many external accounts: the first N of one fixed random order of the accounts with 8 or more usable games, "  # 外部帳號數的上限
                                                               "so the subsets of different N are nested (0: all)")  # 不同 N 的子集層層包含（0＝全部）
    ap.add_argument("--own-by-games", choices=("linear", "sqrt"), default=None,  # 競賽玩家依局數抽樣
                    help="with --ext-share: the competition players of an episode are drawn with probability proportional to their number of usable games (linear) or to its "  # 競賽玩家依可用局數（linear）或其平方根（sqrt）的比例抽
                         "square root, instead of uniformly; the external accounts stay uniform (METHOD_NOTES 2.124; the rank session's M161)")  # 而非均勻；外部帳號仍均勻抽（棋力 session 的 M161）
    ap.add_argument("--ext-by-games", choices=("linear", "sqrt"), default=None,  # 外部帳號依局數抽樣
                    help="with --ext-share: the external accounts of an episode are drawn by their number of usable games as well (METHOD_NOTES 2.126; "  # 外部帳號也依可用局數抽
                         "their depths differ once --ext-second or deeper selections are loaded)")  # 載入第二方或較深的選取後，各帳號的局數才有差異
    ap.add_argument("--nn-ep", type=float, default=0.0, help="share of the steps whose competition players are LOOK-ALIKE clusters (METHOD_NOTES 2.140): seeds drawn as usual, "  # 以長得像的玩家群組成情節的步數比例
                                                             "each joined by its nearest competition players by the prototypes of their last visit; the external accounts stay random")  # 每個種子配上原型最接近的競賽玩家；外部帳號仍隨機抽
    ap.add_argument("--nn-k", type=int, default=8, help="--nn-ep: players per cluster (the seed and its k - 1 nearest)")  # 每群的玩家數
    ap.add_argument("--nn-start", type=int, default=4000, help="--nn-ep: first step that may draw clusters (the prototypes are collected from step 0)")  # 開始抽群的步數
    ap.add_argument("--drop-fold", type=int, nargs="*", default=[], help="competition folds left out of the training in addition to the held-out one "  # 額外不參與訓練的競賽折
                                                                         "(a measurement of what one more fold of competition players is worth; METHOD_NOTES 2.131)")  # 用來量測多一折競賽玩家的價值
    ap.add_argument("--all-folds", action="store_true", help="read and train on fold 0 as well (needs the user's consent; METHOD_NOTES 2.40)")  # 第 0 折也參與訓練（須經使用者同意）
    a = ap.parse_args(argv)  # 解析參數
    import torch  # 解析參數後才載入 torch
    import torch.nn.functional as F  # 損失函式與正規化
    t0 = time.time()  # 計時起點
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  印出訊息與經過的秒數
    v, steps = a.net, (300 if a.smoke else a.steps)  # 網路編號與步數（煙霧測試 300 步）
    horizon = a.horizon or steps  # 餘弦排程的終點
    eval_every = 100 if a.smoke else a.eval_every  # 評估間隔
    out = Path(a.out)  # 輸出資料夾
    out.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    name = f"{v}_{a.tag}{'_smoke' if a.smoke else ''}"  # 這個網路的名稱
    dev = "cuda"  # 在 GPU 上訓練
    log(f"net {name}: steps {steps} (cosine horizon {horizon}), dropout {a.drop}, ply mask up to {a.mask}, EMA {a.ema}, seed {a.seed}; GPU {torch.cuda.get_device_name(0)}")  # 回報主要設定
    G = tw.PRELOADED if tw.PRELOADED is not None else load_games(a.smoke, log, a.all_folds, a.ext_ply, a.ext_select, a.share_dir, a.ext_second, a.sup_ply, a.sup_stats, a.ext_deep)  # fork 模式用父行程讀好的棋局，否則自己讀
    if tw.PRELOADED is not None:  # 共用父行程的棋局時
        log(f"games shared by the job: {len(G['key'])} ({G['GL'].nbytes / 1e9:.1f} GB, read once; this process holds {_rss_gb():.1f} GB)")  # 回報共用的資料量與本行程的記憶體
    if a.prepare_only:  # 只建立共用陣列
        return 0  # 結束
    held = set(json.load(open(M.M82 / "held_keys.json")))  # 留出的自有棋局（從不用於訓練）
    players, owner = np.unique(G["pid"], return_inverse=True)  # 玩家清單與每局的玩家索引
    C, fold = len(players), G["fold"]  # 玩家數與每局的折
    is_held = np.array([k in held for k in G["key"]])  # 每局是否為留出棋局
    allowed = np.ones(len(fold), bool) if a.all_folds else fold != 0  # 第 0 折只有 --all-folds 時可用
    is_ext = np.char.startswith(players.astype(str), "x:")  # 每位玩家是否為外部帳號
    use = ~is_held & allowed & (fold != v)  # 可訓練的棋局：非留出、允許的折、不是網路 v 留出的折
    if a.drop_fold:  # 額外排除的折
        use &= ~np.isin(fold, a.drop_fold)  # 從訓練中拿掉
    sec_row = G.get("second", np.zeros(len(fold), bool))  # 第二方副本的列
    if a.no_second:  # 對照臂
        use &= ~sec_row  # 排除第二方副本
    if a.no_deep:  # 對照臂
        use &= ~G.get("deep", np.zeros(len(fold), bool))  # 排除較深選取的棋局
    sup_idx = G.get("sup_idx")  # 有監督特徵的列索引
    if a.sup_dims:  # 要把有監督特徵放進輸入時
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # 讓同目錄的 pid_sup 可以匯入
        global pid_sup  # 讓內部函式 sup_in 也用得到
        import pid_sup  # 有監督特徵的放置函式
    if a.sup_require:  # 只用有監督特徵的棋局
        use &= sup_idx >= 0  # 排除沒有特徵的棋局
    if a.sup_dims or a.sup_require:  # 這兩個選項都需要已載入的特徵
        assert sup_idx is not None and G.get("SUP") is not None, "--sup-dims / --sup-require need --sup-ply"  # 沒有 --sup-ply 就中止
    if a.m_ep:  # 指定每位玩家的局數
        M.M_EP = a.m_ep  # 改寫 M90 的設定
    if a.ext_cap or a.ext_accounts:  # 較少的外部帳號，及／或每個帳號較少的棋局（METHOD_NOTES 2.69）
        e_idx = np.flatnonzero(use & is_ext[owner])  # 可用的外部棋局
        eo = owner[e_idx]  # 其帳號
        od = np.argsort(eo, kind="stable")  # 依帳號排序（保持原順序）
        e_idx, eo = e_idx[od], eo[od]  # 套用排序
        rk = np.arange(len(eo)) - np.searchsorted(eo, eo, side="left")  # 一局在其帳號可用棋局中的位置
        out_ = np.zeros(len(eo), bool)  # 要排除的外部棋局
        if a.ext_accounts:  # 限制帳號數
            n1_ = np.bincount(owner[use & is_ext[owner] & ~sec_row], minlength=C)  # 只算自己（第一方）的棋局：有沒有第二方，子集都相同
            full = np.flatnonzero(n1_ >= M.MIN_GAMES)  # 自己的可用棋局至少 8 局的帳號，依名稱排序
            out_ |= ~np.isin(eo, np.random.default_rng(20261114).permutation(full)[:a.ext_accounts])  # 固定隨機順序的前 N 個帳號以外都排除（較小 N 的子集都包含在較大 N 的子集中）
        if a.ext_cap:  # 限制每個帳號的局數
            out_ |= rk >= a.ext_cap  # 每個帳號只留前 ext_cap 局可用棋局
        use[e_idx[out_]] = False  # 套用排除
    if a.ext_bag:  # 每個網路用外部帳號中不同的隨機一部分：讓成員犯不同的錯
        ext_p = np.flatnonzero(is_ext)  # 全部外部帳號
        out_p = ext_p[np.random.default_rng(777 + a.seed).random(len(ext_p)) >= a.ext_bag]  # 依種子抽出不用的帳號
        use &= ~np.isin(owner, out_p)  # 排除這些帳號的棋局
    cnt = np.bincount(owner[use], minlength=C)  # 每位玩家可訓練的局數
    tp = np.flatnonzero(np.where(is_ext, cnt >= max(a.min_games or M.MIN_GAMES, M.M_EP), cnt >= max(M.MIN_GAMES, M.M_EP)))  # 局數足夠的訓練玩家（外部帳號可用 --min-games 另設門檻）
    W = int(cnt.max())  # 單一玩家的最多局數
    idx = np.flatnonzero(use)  # 可訓練的棋局
    o = owner[idx]  # 其玩家
    order = np.argsort(o, kind="stable")  # 依玩家排序
    idx, o = idx[order], o[order]  # 套用排序
    tab = np.full((C, W), -1, np.int64)  # 玩家 × 第幾局 → 棋局列（-1＝沒有）
    tab[o, np.arange(len(o)) - np.searchsorted(o, o, side="left")] = idx  # 填入每位玩家的棋局
    P = (a.p_ep or M.P_EP) if not a.smoke else min(M.P_EP, len(tp))  # 每個情節的玩家數
    tp_ext, tp_own = tp[is_ext[tp]], tp[~is_ext[tp]]  # 外部帳號與競賽玩家
    n_ext = 0 if a.ext_share is None or not len(tp_ext) else min(int(round(P * a.ext_share)), len(tp_ext))  # 每個情節的外部玩家數
    p_own = None  # 競賽玩家的抽樣機率（None＝均勻）
    if a.own_by_games:  # 依局數抽競賽玩家
        assert a.ext_share is not None and not a.rank_ep, "--own-by-games needs --ext-share and excludes --rank-ep"  # 需要 --ext-share，且不可與 --rank-ep 並用
        w_own = cnt[tp_own].astype(np.float64)  # 每位競賽玩家的局數
        w_own = w_own if a.own_by_games == "linear" else np.sqrt(w_own)  # 線性或平方根
        p_own = w_own / w_own.sum()  # 正規化成機率
        top = np.sort(p_own)[::-1]  # 由大到小，用來回報集中程度
        log(f"competition players drawn by games ({a.own_by_games}): games per player 10/50/90/99% {np.percentile(cnt[tp_own], [10, 50, 90, 99]).round().astype(int).tolist()}; "  # 回報局數的分布
            f"the busiest 10% of the players get {top[:max(len(top) // 10, 1)].sum():.2f} of the draws (uniform: 0.10)")  # 與最活躍 10% 玩家佔的抽樣比例
    p_ext = None  # 外部帳號的抽樣機率（None＝均勻）
    if a.ext_by_games:  # 依局數抽外部帳號
        assert a.ext_share is not None and not a.rank_ep and len(tp_ext), "--ext-by-games needs --ext-share and external accounts, and excludes --rank-ep"  # 需要 --ext-share 與外部帳號，且不可與 --rank-ep 並用
        w_ext = cnt[tp_ext].astype(np.float64)  # 每個外部帳號的局數
        w_ext = w_ext if a.ext_by_games == "linear" else np.sqrt(w_ext)  # 線性或平方根
        p_ext = w_ext / w_ext.sum()  # 正規化成機率
        top = np.sort(p_ext)[::-1]  # 由大到小
        log(f"external accounts drawn by games ({a.ext_by_games}): games per account 10/50/90/99% {np.percentile(cnt[tp_ext], [10, 50, 90, 99]).round().astype(int).tolist()}; "  # 回報局數的分布
            f"the busiest 10% of the accounts get {top[:max(len(top) // 10, 1)].sum():.2f} of the draws (uniform: 0.10)")  # 與最活躍 10% 帳號佔的抽樣比例
    log(f"training on {int(use.sum())} games of {len(tp)} players (folds {sorted(set(fold[use].tolist()))}; external players {len(tp_ext)} with {int((use & is_ext[owner]).sum())} games"  # 回報訓練規模
        f"{'' if a.ext_share is None else f', {n_ext} of every episode'}); episodes of {P} players x {M.M_EP} games")  # 與情節的大小
    strata = None  # 依棋力等級分層（--rank-ep）
    if a.rank_ep:  # 依等級組成情節
        grp = np.array([k.rsplit(":", 1)[0] for k in G["key"]])  # 競賽棋局所在的等級檔（'5D'），外部棋局則是 'x:<folder>'
        names, gi = np.unique(grp, return_inverse=True)  # 群組名稱與每局的群組索引
        tally = np.zeros((C, len(names)), np.int32)  # 玩家 × 群組的局數
        np.add.at(tally, (owner[use], gi[use]), 1)  # 計數可訓練的棋局
        pg = tally.argmax(1)  # 玩家的群組：大部分訓練棋局所在的那一個

        def level(nm):  # 各族群內的強弱順序
            if nm.startswith("x:"):  # 外部帳號的等級資料夾
                return (-1 if nm.endswith("k") else 1) * int(nm[2:-1])  # 級位為負、段位為正
            return ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"].index(nm)  # 競賽等級由弱到強

        strata = {}  # 族群 → (玩家, 等級, 各等級的比例)
        for pop, ids in (("own", tp_own if a.ext_share is not None else tp), ("ext", tp_ext)):  # 競賽玩家與外部帳號兩個族群
            if len(ids):  # 族群非空
                lv = np.array([level(names[g]) for g in pg[ids]])  # 每位玩家的等級
                lv = np.searchsorted(np.unique(lv), lv)  # 0 .. L-1，相鄰的值是實際存在的相鄰等級
                strata[pop] = (ids, lv, np.bincount(lv) / len(lv))  # 依玩家數比例抽等級
                log(f"rank episodes ({a.rank_ep}, share {a.rank_ep_share}): {pop} players by level " + ", ".join(f"{names[g]} {int((pg[ids] == g).sum())}" for g in sorted(set(pg[ids].tolist()), key=lambda g: level(names[g]))))  # 回報各等級的玩家數

    def rank_draw(pop, k):  # 從一個族群的同一等級（或等級帶）抽 k 位玩家，人數不足時放寬
        """k players of one level (or band) of a population; widened to the nearest levels when the level is short."""
        return tw.draw_by_rank(pop, k, a, rng, strata)  # 本體在 pid_seq_train_w.py 的 draw_by_rank（重複函式合併後的共用版本）

    rng = np.random.default_rng(990 + v + 1000 * a.seed)  # 抽樣用的亂數產生器
    torch.manual_seed(990 + v + 1000 * a.seed)  # 網路初始化的種子
    M.DROP = a.drop  # 設定 dropout
    if a.arch:  # 指定網路大小
        M.D, M.LAYERS, M.HEADS, M.FFN = (int(x) for x in a.arch.split(","))  # 改寫 M90 的架構參數
    arch = [int(M.D), int(M.LAYERS), int(M.HEADS), int(M.FFN)]  # 寫入檢查點，讓載入端重建同樣的網路
    net = M.build_model().to(dev)  # 建立序列網路
    win_cfg = None  # 棋形視窗的設定（沒有視窗時為 None）
    if a.shape_win:  # 加入棋形視窗
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # 讓同目錄的 pid_win 可以匯入
        import pid_win  # 棋形視窗編碼器
        win_cfg = {"size": int(a.shape_win), "ch": 64}  # 視窗邊長與通道數
        if a.shape_age or a.shape_prev:  # METHOD_NOTES 2.192：pid_win2.py 的視窗變體
            win_cfg.update(age=int(a.shape_age), prev=int(a.shape_prev))  # 加上棋子年齡／第二個視窗
        pid_win.wrap(net, win_cfg)  # 把視窗編碼器接到網路上
        log(f"window input: {a.shape_win} x {a.shape_win} cells around every ply's point, {sum(p.numel() for p in net.win.parameters())} parameters (pid_win.py); cfg {win_cfg}")  # 回報視窗設定與參數量
    sample = G["GL"][rng.choice(idx, min(4000, len(idx)), replace=False)].astype(np.float32).reshape(-1, 128)  # 抽 4000 局估計輸入的平均與標準差
    sample = sample[np.abs(sample).sum(1) > 0]  # 去掉全零的補齊位置
    net.mu.copy_(torch.as_tensor(sample.mean(0)))  # 設定輸入標準化的平均
    net.sd.copy_(torch.as_tensor(sample.std(0) + 1e-6))  # 與標準差
    del sample  # 釋放樣本
    if a.fix_chan:  # 固定遮掉部分輸入維度
        hidden_dims = np.sort(np.random.default_rng(4242 + a.seed).choice(128, int(round(128 * a.fix_chan)), replace=False))  # 依種子選出這個網路看不到的維度
        net.sd[torch.as_tensor(hidden_dims, device=net.sd.device)] = 1e6  # 尺度設得極大，標準化後恆為零（訓練與使用時皆同）
        log(f"input dimensions never seen by this network: {len(hidden_dims)} of 128 ({hidden_dims[:8].tolist()} ...)")  # 回報這個網路看不到的輸入維度
    ema = copy.deepcopy(net).eval()  # 權重指數移動平均的副本
    for p_ in ema.parameters():  # EMA 不參與梯度
        p_.requires_grad_(False)  # 關閉梯度
    bank = bank_ok = bcol = None  # 跨批次記憶庫（未使用時為 None）
    if a.bank:  # 沒有參數：原型直接複製自網路自己的輸出
        bank = torch.zeros(len(tp), M.D_OUT, device=dev)  # 每位訓練玩家一個原型
        bank_ok = torch.zeros(len(tp), dtype=torch.bool, device=dev)  # 是否已有可用的項目
        bank_step = torch.full((len(tp),), -10 ** 9, dtype=torch.long, device=dev)  # 項目寫入時的步數
        bcol = torch.full((C,), -1, dtype=torch.long, device=dev)  # 玩家 → 記憶庫欄位
        bcol[torch.as_tensor(tp, device=dev)] = torch.arange(len(tp), device=dev)  # 訓練玩家依序對應欄位
        log(f"cross-batch memory: {len(tp)} slots, used from step {a.bank_start}{f', top {a.bank_topk} per game' if a.bank_topk else ''}"  # 回報記憶庫的設定
            f"{', entries from the EMA network' if a.bank_ema else ''}{f', entries up to {a.bank_age} steps old' if a.bank_age else ''}{f', ramp over {a.bank_ramp} steps' if a.bank_ramp else ''}; margin {a.margin}")  # 與餘弦間隔
    nn_proto = nn_ok = None  # 找長得像的玩家所用的原型（未使用時為 None）
    if a.nn_ep > 0:  # 每位競賽玩家最後一次的原型，用來找誰像誰
        assert a.ext_share is not None and not a.rank_ep, "--nn-ep needs --ext-share and excludes --rank-ep"  # 需要 --ext-share，且不可與 --rank-ep 並用
        nn_proto = torch.zeros(C, M.D_OUT, device=dev)  # 每位玩家的原型
        nn_ok = np.zeros(C, bool)  # 是否已有原型
        log(f"look-alike episodes: {a.nn_ep:g} of the steps from step {a.nn_start}, clusters of {a.nn_k} among {len(tp_own)} competition players")  # 回報設定
    nn_steps = 0  # 以長得像的群組組成情節的步數
    centres = col = None  # 分類損失的中心（未使用時為 None）
    if a.cls_loss != "none":  # 每位訓練玩家一個中心；中心不屬於保存的網路
        centres = torch.nn.Parameter(torch.randn(len(tp), M.D_OUT, device=dev) * 0.01)  # 隨機初始化的中心
        col = torch.full((C,), -1, dtype=torch.long, device=dev)  # 玩家 → 中心索引
        col[torch.as_tensor(tp, device=dev)] = torch.arange(len(tp), device=dev)  # 訓練玩家依序對應中心
        log(f"classification loss {a.cls_loss}: {len(tp)} centres, margin {a.cls_margin}, scale {a.cls_scale}, weight {a.cls_weight}{', episode loss off' if a.no_episode_loss else ''}")  # 回報分類損失的設定
    opt = torch.optim.AdamW([{"params": net.parameters(), "weight_decay": M.WD}] + ([{"params": [centres], "weight_decay": 0.0}] if centres is not None else []), lr=M.LR)  # AdamW；中心不做權重衰減
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / M.WARM) * 0.5 * (1 + math.cos(math.pi * min(s, horizon) / horizon)))  # 暖身後以餘弦遞減到 horizon
    state_file, start, hist = out / f"state_{name}.pt", 0, []  # 續跑檔、起始步數與評估歷程
    if state_file.exists():  # 有續跑檔時
        st = torch.load(state_file, map_location=dev, weights_only=False)  # 讀取續跑狀態
        net.load_state_dict(st["net"])  # 還原網路的權重
        ema.load_state_dict(st["ema"])  # 還原 EMA 副本的權重
        opt.load_state_dict(st["opt"])  # 還原最佳化器的狀態
        sched.load_state_dict(st["sched"])  # 還原學習率排程的狀態
        start, hist = st["step"], st["hist"]  # 還原步數與歷程
        rng = np.random.default_rng(990 + v + 1000 * a.seed + 7 * start)  # 續跑時換一個依步數而定的亂數種子
        log(f"resumed at step {start}")  # 回報續跑
    tb = lambda x: torch.as_tensor(x, device=dev)  # noqa: E731  陣列轉成 GPU 上的張量

    def sup_in(rows_, gl_):  # 批次輸入加上有監督特徵
        """The batch's input with the supervised features in their dimensions (--sup-dims); unchanged without the option."""
        return tw.sup_input(rows_, gl_, G, a, dev, net, sup_idx, tb, pid_sup)  # 本體在 pid_seq_train_w.py 的 sup_input（重複函式合併後的共用版本）

    def embed(model, rows):  # 算出一批棋局的身分向量
        return tw.embed_rows(model, rows, G, sup_in, tb)  # 本體在 pid_seq_train_w.py 的 embed_rows（重複函式合併後的共用版本）

    # 評估集：第 v 折（沒看過）與訓練折（看過）的留出自有棋局；原型取自非留出的棋局，折 != 0（程式用 allowed：--all-folds 時也含第 0 折）
    ev_ok = ~is_held & allowed & ~is_ext[owner]  # 留出紀錄以競賽玩家作為比對庫
    e_idx = np.flatnonzero(ev_ok)  # 可作原型的棋局
    e_o = owner[e_idx]  # 其玩家
    e_order = np.argsort(e_o, kind="stable")  # 依玩家排序
    e_idx, e_o = e_idx[e_order], e_o[e_order]  # 套用排序
    proto_rows = e_idx[(np.arange(len(e_o)) - np.searchsorted(e_o, e_o, side="left")) < PROTO_GAMES]  # 每位玩家前 PROTO_GAMES 局作為原型
    hk = np.flatnonzero(is_held & allowed & (np.bincount(owner[ev_ok], minlength=C)[owner] > 0))  # 有原型的玩家之留出棋局
    unseen = fold[hk] == v  # 屬於網路 v 沒看過的折

    def evaluate(model, step, label):  # 留出棋局的辨識準確率（只作紀錄）
        return tw.evaluate_unseen(model, step, label, C, embed, hk, log, owner, proto_rows, unseen)  # 本體在 pid_seq_train_w.py 的 evaluate_unseen（重複函式合併後的共用版本）

    sym_tab = None  # 棋盤對稱的落點對照表
    if a.sym_aug:  # [8, 363]：每個點在各棋盤對稱下的去處（361＝虛手與 362＝補齊維持不變）
        yy, xx = np.divmod(np.arange(361), 19)  # 每個點的列與行
        maps = [(xx, yy), (18 - xx, yy), (xx, 18 - yy), (18 - xx, 18 - yy), (yy, xx), (18 - yy, xx), (yy, 18 - xx), (18 - yy, 18 - xx)]  # 八種對稱的座標變換
        sym_tab = np.stack([np.concatenate([b_ * 19 + a_, [361, 362]]) for a_, b_ in maps]).astype(np.int64)  # 組成對照表
    cpu = lambda m: {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}  # noqa: E731  權重複製一份到 CPU
    meta = {"step": steps, "horizon": horizon, "drop": a.drop, "mask": a.mask, "ema": a.ema, "seed": a.seed, "net": v, "players_trained": int(len(tp)), "games": int(use.sum()), "all_folds": bool(a.all_folds), "ext_players": int(len(tp_ext)), "ext_share": a.ext_share, "ext_share_end": a.ext_share_end, "sym_aug": bool(a.sym_aug), "sym_game": bool(a.sym_game), "drop_open": a.drop_open, "drop_open_max": a.drop_open_max, "p_ep": int(P), "rank_ep": a.rank_ep, "rank_ep_share": a.rank_ep_share, "bank": bool(a.bank), "bank_start": a.bank_start, "bank_topk": a.bank_topk, "bank_ema": bool(a.bank_ema), "bank_age": a.bank_age, "bank_ramp": a.bank_ramp, "win": a.win, "win_len": list(a.win_len), "margin": a.margin, "cls_loss": a.cls_loss, "cls_margin": a.cls_margin, "cls_scale": a.cls_scale, "cls_weight": a.cls_weight, "episode_loss": not a.no_episode_loss}  # 寫入檢查點與訓練紀錄的設定

    def write_ckpt(tag, at):  # 寫出原始與 EMA 兩種檢查點
        for sfx, model, label in (("", net, "raw"), ("e", ema, "ema")):  # 兩種狀態
            if a.ema_only and sfx == "":  # 只要 EMA 時
                continue  # 不寫原始狀態
            sd_ = cpu(model)  # 一份複本，放在載入端認得的兩個名稱下（兩份獨立複本曾讓每個檔變成兩倍大）
            torch.save({"best_state": sd_, "net": sd_, "best": {**meta, "step": at, "state": label}, "step": at, "arch": arch, "win": win_cfg,  # 權重、設定、架構與視窗設定
                        "sup": ({"dims": list(a.sup_dims), "only": bool(a.sup_only), "name": a.sup_name} if a.sup_dims else None)}, out / f"ckpt_{v}_{tag}{sfx}{'_smoke' if a.smoke else ''}.pt")  # 有監督特徵的設定與檔名

    net.train()  # 訓練模式
    from o26_parallel_forward import make_forward  # 多卡平行的前向傳播
    training_forward = make_forward(net)  # 有多張 GPU 時以 DataParallel 包裝
    log(f"training forward across {torch.cuda.device_count()} GPU(s); full episode loss on GPU 0")  # 回報使用的 GPU 數
    ar, tl, ta, tc, t_last, every = np.arange(P), 0.0, 0.0, 0.0, time.time(), (50 if a.smoke else 500)  # 情節內的玩家索引、損失與準確率累計、回報間隔
    for step in range(start, steps):  # 訓練迴圈
        if a.ext_share is not None and a.ext_share_end is not None:  # 外部佔比隨步數線性變化
            n_ext = min(int(round(P * (a.ext_share + (a.ext_share_end - a.ext_share) * step / max(steps - 1, 1)))), len(tp_ext))  # 這一步的外部玩家數
        if strata is not None and rng.random() < a.rank_ep_share:  # 依等級組成情節
            pl = rank_draw("own", P) if a.ext_share is None or n_ext == 0 else np.concatenate([rank_draw("ext", n_ext), rank_draw("own", P - n_ext)])  # 各族群從同一等級抽玩家
        elif nn_proto is not None and step >= a.nn_start and rng.random() < a.nn_ep and int(nn_ok[tp_own].sum()) >= 4 * (P - n_ext):  # 以長得像的群組組成情節
            n_own = P - n_ext  # 競賽玩家數
            okm = nn_ok[tp_own]  # 已有原型的競賽玩家
            valid = tp_own[okm]  # 可當種子與鄰居的玩家
            seeds = rng.choice(valid, n_own // a.nn_k, replace=False, p=None if p_own is None else p_own[okm] / p_own[okm].sum())  # 抽出各群的種子
            sim = (nn_proto[tb(seeds)] @ nn_proto[tb(valid)].T).cpu().numpy()  # 種子與其他玩家的相似度
            used = np.zeros(C, bool)  # 已被選入的玩家
            used[seeds] = True  # 種子先標記
            chosen = []  # 這個情節的競賽玩家
            for i_, sd_ in enumerate(seeds):  # 種子與尚未被先前群組取走的最近玩家
                near = valid[np.argsort(-sim[i_])[:4 * a.nn_k + len(seeds)]]  # 最相似的候選玩家
                near = near[~used[near]][:a.nn_k - 1]  # 去掉已用的，取 k - 1 位
                used[near] = True  # 標記已用
                chosen += [sd_, *near.tolist()]  # 加入這一群
            if len(chosen) < n_own:  # 人數不足
                free = tp_own[~used[tp_own]]  # 尚未選入的玩家
                chosen += rng.choice(free, n_own - len(chosen), replace=False).tolist()  # 隨機補足
            pl = np.concatenate([rng.choice(tp_ext, n_ext, replace=False, p=p_ext), np.array(chosen, dtype=tp_own.dtype)])  # 外部帳號仍隨機抽
            nn_steps += 1  # 累計相似群組情節的步數
        else:  # 一般情節
            pl = rng.choice(tp, P, replace=False) if a.ext_share is None else np.concatenate([rng.choice(tp_ext, n_ext, replace=False, p=p_ext), rng.choice(tp_own, P - n_ext, replace=False, p=p_own)])  # 隨機抽玩家（有外部佔比時兩群分開抽）
        u = rng.random((P, W))  # 每位玩家每一局的隨機鍵
        u[np.arange(W)[None] >= cnt[pl][:, None]] = 2.0  # 不存在的局排到最後
        rows = tab[pl[:, None], np.argsort(u, axis=1)[:, :M.M_EP]].reshape(-1)  # 每位玩家隨機抽 M_EP 局
        gl = sup_in(rows, tb(G["GL"][rows]))  # 這批棋局的主幹向量（可放入有監督特徵）
        if a.jitter > 0:  # 同一局永遠不會兩次看起來完全一樣
            gl = gl + (a.jitter * net.sd.to(gl.dtype))[None, None] * torch.randn_like(gl)  # 加上依各維標準差縮放的高斯雜訊
        hide = None  # 要隱藏落點的手
        if a.mask > 0:  # 遮手
            hit = torch.rand(len(rows), T, device=dev) < torch.rand(len(rows), 1, device=dev) * a.mask  # 每局抽一個比例，再逐手決定
            gl = torch.where(hit[..., None], net.mu.to(gl.dtype)[None, None], gl)  # 被遮的手換成平均向量
            if a.mask_both:  # 連落點一起隱藏
                hide = hit  # 記下要隱藏落點的手
        if a.chan_drop > 0:  # 逐維丟棄
            cd = torch.rand(len(rows), 1, gl.shape[-1], device=dev) < a.chan_drop  # 每局抽要丟的維度
            gl = torch.where(cd, net.mu.to(gl.dtype)[None, None], gl)  # 換成平均
        if a.mask_pos > 0:  # 只隱藏落點
            hp = torch.rand(len(rows), T, device=dev) < torch.rand(len(rows), 1, device=dev) * a.mask_pos  # 每局抽一個比例，再逐手決定
            hide = hp if hide is None else (hide | hp)  # 併入要隱藏的手
        if a.drop_tail > 0:  # 隱藏後段
            cut_t = torch.where(torch.rand(len(rows), device=dev) < a.drop_tail, torch.randint(a.drop_tail_min, 221, (len(rows),), device=dev), torch.full((len(rows),), T + 1, dtype=torch.long, device=dev))  # 被選中的局從第 K 手起隱藏，其餘不動
            tail = torch.arange(T, device=dev)[None] >= cut_t[:, None]  # 第 K 手以後的手
            gl = torch.where(tail[..., None], net.mu.to(gl.dtype)[None, None], gl)  # 主幹向量換成平均
            hide = tail if hide is None else (hide | tail)  # 落點也隱藏
        if a.drop_open > 0:  # 隱藏開局
            cut = torch.where(torch.rand(len(rows), device=dev) < a.drop_open, torch.randint(20, a.drop_open_max + 1, (len(rows),), device=dev), torch.zeros(len(rows), dtype=torch.long, device=dev))  # 被選中的局隱藏前 K 手（K 在 20 到 drop_open_max）
            opening = torch.arange(T, device=dev)[None] < cut[:, None]  # 前 K 手
            gl = torch.where(opening[..., None], net.mu.to(gl.dtype)[None, None], gl)  # 主幹向量換成平均
            hide = opening if hide is None else (hide | opening)  # 落點也隱藏
        if a.win > 0:  # 只顯示隨機的手數視窗
            len_w = tb(G["LEN"][rows].astype(np.int64))  # 每局的手數
            w_len = torch.as_tensor(a.win_len, device=dev)[torch.randint(len(a.win_len), (len(rows),), device=dev)]  # 每局的視窗長度
            w_start = (torch.rand(len(rows), device=dev) * (len_w - w_len).clamp(min=0).float()).long()  # 視窗的起點
            t_idx = torch.arange(T, device=dev)[None]  # 手的序號
            outside = ((t_idx < w_start[:, None]) | (t_idx >= (w_start + w_len)[:, None])) & (torch.rand(len(rows), device=dev) < a.win)[:, None]  # 被選中的局在視窗外的手
            gl = torch.where(outside[..., None], net.mu.to(gl.dtype)[None, None], gl)  # 主幹向量換成平均
            hide = outside if hide is None else (hide | outside)  # 落點也隱藏（手的真實序號保留）
        with torch.autocast("cuda", dtype=torch.bfloat16):  # 前向傳播使用 bf16
            pos_np = G["POS"][rows].astype(np.int64)  # 落點
            if sym_tab is not None:  # 棋盤對稱擴增
                pos_np = sym_tab[rng.integers(8, size=len(rows))[:, None], pos_np] if a.sym_game else sym_tab[rng.integers(8)][pos_np]  # 每局各自一個對稱，或整個情節共用一個
            pos_t = tb(pos_np)  # 轉成張量
            if hide is not None:  # 有要隱藏的手
                pos_t = torch.where(hide, torch.full_like(pos_t, 362), pos_t)  # 362＝補齊點：沒有落子、沒有位移
            len_np = G["LEN"][rows].astype(np.int64)  # 每局的手數
            if a.ext_max_plies:  # 外部棋局的手數上限
                len_np = np.where(is_ext[owner[rows]], np.minimum(len_np, a.ext_max_plies), len_np)  # 只截短外部棋局
            mov_t, len_t, subj_t = tb(G["MOV"][rows].astype(np.int64)), tb(len_np), tb(G["SUBJ"][rows].astype(np.int64))  # 執色、手數與主體執色
            z = training_forward(gl, pos_t, mov_t, len_t, subj_t)  # 每局的身分向量
        z = z.float().reshape(P, M.M_EP, M.D_OUT)  # 排成 玩家 × 局 × 維度
        tot, sc = z.sum(1), net.log_scale.exp()  # 每位玩家的向量和與溫度尺度
        logits = sc * z.reshape(-1, M.D_OUT) @ F.normalize(tot, dim=-1).T  # 每局對每位玩家原型的分數
        own_ = sc * (z * F.normalize(tot[:, None] - z, dim=-1)).sum(-1).reshape(-1)  # 一局對自己玩家原型（扣掉自己）的分數
        tgt = tb(np.repeat(ar, M.M_EP))  # 每局的正解玩家
        logits = logits.scatter(1, tgt[:, None], (own_ - sc * a.margin)[:, None])  # 正解欄換成扣掉自己的分數再減去間隔
        loss = F.cross_entropy(logits, tgt, label_smoothing=a.smooth)  # 情節損失
        if bank is not None and step >= a.bank_start:  # 加入記憶庫的負例
            bslots = bcol[tb(pl)]  # 本情節玩家的記憶庫欄位
            off = ~bank_ok if not a.bank_age else ~(bank_ok & (step - bank_step <= a.bank_age))  # 沒有可用（或已過期）項目的玩家
            off[bslots] = True  # 沒有可用項目的玩家，以及本情節自己的玩家（他們新的原型已經在 `logits` 中）
            if not bool(off.all()):  # 至少有一個可用項目
                lb = (sc * (z.reshape(-1, M.D_OUT) @ bank.T)).masked_fill(off[None], -1e4)  # 對記憶庫原型的分數
                if a.bank_topk:  # 只用最高的 k 個
                    lb = lb.topk(min(a.bank_topk, lb.shape[1]), dim=1).values  # 取前 k 個
                lam = min(1.0, (step - a.bank_start + 1) / a.bank_ramp) if a.bank_ramp else 1.0  # 記憶庫損失的比重
                loss = (1 - lam) * loss + lam * F.cross_entropy(torch.cat([logits, lb], 1), tgt)  # 混合兩種損失
        if centres is not None:  # 分類損失
            ct = col[tb(np.repeat(pl, M.M_EP))]  # 每局玩家的中心索引
            cos = z.reshape(-1, M.D_OUT) @ F.normalize(centres, dim=-1).T  # 對全部中心的餘弦
            l_cls = F.cross_entropy(a.cls_scale * (cos - a.cls_margin * F.one_hot(ct, len(tp)).to(cos.dtype)), ct)  # CosFace：正解減去間隔後乘上尺度
            loss = a.cls_weight * l_cls if a.no_episode_loss else loss + a.cls_weight * l_cls  # 只用分類損失，或加到情節損失上
            tc += float((cos.argmax(1) == ct).float().mean())  # 累計對全部玩家的 top-1
        opt.zero_grad(set_to_none=True)  # 清除梯度
        loss.backward()  # 反向傳播
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 梯度裁剪
        opt.step()  # 更新權重
        sched.step()  # 更新學習率
        with torch.no_grad():  # 以下不算梯度
            d = min(a.ema, (1 + step) / (10 + step))  # EMA 衰減率（初期較小）
            for pe, pn in zip(ema.parameters(), net.parameters()):  # 逐一更新 EMA 權重
                pe.lerp_(pn, 1 - d)  # 往目前的權重靠近
            if bank is not None:  # 更新記憶庫
                bslots = bcol[tb(pl)]  # 本情節玩家的欄位
                if a.bank_ema:  # 記憶庫存 EMA 網路的原型
                    with torch.autocast("cuda", dtype=torch.bfloat16):  # 使用 bf16
                        zb = ema(gl, pos_t, mov_t, len_t, subj_t)  # EMA 網路的向量
                    zb = zb.float().reshape(P, M.M_EP, M.D_OUT)  # 排成 玩家 × 局 × 維度
                else:  # 存線上網路的原型
                    zb = z.detach()  # 直接用這一步的向量
                bank[bslots] = F.normalize(zb.sum(1), dim=-1)  # 寫入新的原型
                bank_ok[bslots] = True  # 標記為可用
                bank_step[bslots] = step  # 記錄寫入的步數
            if nn_proto is not None:  # 更新找鄰居用的原型
                own_m = ~is_ext[pl]  # 本情節中的競賽玩家
                nn_proto[tb(pl[own_m])] = F.normalize(z.detach().sum(1)[tb(np.flatnonzero(own_m))], dim=-1)  # 寫入其最新的原型
                nn_ok[pl[own_m]] = True  # 標記已有原型
        tl += float(loss.detach())  # 累計損失
        ta += float((logits.argmax(1) == tgt).float().mean())  # 累計情節內的 top-1
        if (step + 1) % every == 0:  # 定期回報
            log(f"  step {step + 1}/{steps}: loss {tl / every:.4f}, episode top-1 {ta / every:.3f} of {P}, scale {float(sc.detach()):.1f}, {(time.time() - t_last) / every:.2f} s/step" + (f", all-player top-1 {tc / every:.3f}" if centres is not None else ""))  # 損失、準確率、尺度與速度
            tl, ta, tc, t_last = 0.0, 0.0, 0.0, time.time()  # 重設累計
        if step + 1 in a.snap and step + 1 < steps:  # 到了快照步數
            write_ckpt(f"{a.tag}k{(step + 1) // 1000}", step + 1)  # 另存快照檢查點
            log(f"  snapshot at step {step + 1}: ckpt_{v}_{a.tag}k{(step + 1) // 1000}[e].pt")  # 回報
        if (step + 1) % eval_every == 0 or step + 1 == steps:  # 定期與最後一步評估
            hist += [evaluate(net, step + 1, "raw"), evaluate(ema, step + 1, "ema")]  # 原始與 EMA 網路各評估一次
            net.train()  # 評估後回到訓練模式
            if not a.no_state:  # 要寫續跑檔時
                torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1, "hist": hist}, state_file)  # 保存續跑點
            t_last = time.time()  # 重設計時（評估時間不算進速度）
    write_ckpt(a.tag, steps)  # 寫出最終檢查點
    (out / f"train_{name}.json").write_text(json.dumps({**meta, "history": hist}, indent=1) + "\n")  # 寫出訓練紀錄
    state_file.unlink(missing_ok=True)  # 刪除續跑檔
    log(f"net {name}: wrote ckpt_{v}_{a.tag}.pt and ckpt_{v}_{a.tag}e.pt in {out}")  # 回報完成
    return 0  # 正常結束


def main_fork(argv):  # 同一份棋局 fork 出多個訓練行程
    """Several networks of one job on ONE copy of the games (METHOD_NOTES 2.57).
        pid_seq_train.py --fork <spec file> [--smoke] [--all-folds] [--ext-ply ...] [--ext-select ...]
    The games are read once into anonymous shared memory, then one trainer is forked per line of the spec file:
        <GPU id> <log file> <arguments of a normal run: --net v --tag t ...>
    A trainer sets its GPU before CUDA starts and writes to its log. Why: on the shared nodes every private copy (95-180 GB)
    is slow to allocate when the page cache is full, and eight copies run into the node's commit limit; /dev/shm is not
    reliable (it was full of another user's files on 25a-hgpn069)."""
    return tw.fork_networks(argv, main)  # 本體在 pid_seq_train_w.py 的 fork_networks（重複函式合併後的共用版本）


if __name__ == "__main__":  # 直接執行時
    sys.exit(main_fork(sys.argv[1:]) if "--fork" in sys.argv[1:] else main())  # 有 --fork 時走 fork 模式，否則訓練單一網路
