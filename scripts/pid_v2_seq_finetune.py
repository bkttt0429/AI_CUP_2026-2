#!/usr/bin/env python
"""Pool adaptation of the sequence identity model (METHOD_NOTES 2.31): a short fine-tune of the rank session's network
(AI_CUP_2026-1 scripts/m_series/m88_seqid.py) on ONE pool's own candidates (600 players x 10 games, ids given by the organisers), with
the model's own objective: every game is a query against the prototypes of the players in the episode, its own game left out.
No question game enters the fine-tune; a pool is adapted on its own candidates only (Public and Private never mixed).
Why: the network identifies players it was trained on far better than unseen ones (held-out games: 0.21-0.23 against 0.15-0.17
top-1 in the rank session's evaluation); official players are unseen.
  --mode sim --fold v --seed s        the simulated pool of pid_v2_sim2.py (fold v, net v) -> <out>/sim_f<v>_s<s>_t<step>.npz
  --mode official --pool pub2|priv2 --net v   an added official pool under net v -> <out>/official_<pool>_net<v>_t<step>.npz
  --mode official ... --holdout h [--holdout-seed s]   the labelled pseudo-pool of METHOD_NOTES 2.41: h games of every candidate
                                      (aicup_pid.v2.candidate_holdout) are kept out of the fine-tune, like question games
                                      -> <out>/offsim_<pool>_h<h>s<s>_net<v>_t<step>.npz
Each output holds the vectors of every game of the pool (candidates and questions) after <step> fine-tune steps (0 = as is).
Run from the AI_CUP_2026-1 checkout."""
import argparse  # 解析命令列參數
import os  # os.replace 原子換檔
import glob  # 列出逐手特徵的分段檔
import math  # 餘弦排程
import multiprocessing as mp  # 平行讀取訓練棋局的分段檔
import sys  # 設定 sys.path 與結束碼
import time  # 計時
from pathlib import Path  # 處理路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取官方候選檔與分折表
import torch  # 微調網路

AICUP1 = Path.cwd()  # 須從 AI_CUP_2026-1 的根目錄執行
REPO_ROOT = Path(__file__).resolve().parents[1]  # 本儲存庫（AI_CUP_2026-2）的根目錄
sys.path[:0] = [str(AICUP1 / "src"), str(AICUP1 / "scripts/m_series"),  # 兩個儲存庫的套件與腳本放到搜尋路徑最前面
    str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]  # 本儲存庫的 src 與 scripts
import m88_seqid as m88  # noqa: E402  序列網路的定義（棋力 session 的 M88）

WORK_ROOT = Path(os.environ.get("AICUP_WORK", "/work/u2507115"))  # 叢集上不放進儲存庫的大型檔案根目錄；可用環境變數 AICUP_WORK 覆寫


def _exact(net, arrays):  # 精確視窗網路需要的顏色打包
    """arrays for a network with the exact window (pid_winx.py, METHOD_NOTES 2.180): its colours carry the removal plies
    (computed once per set of arrays). Any other network: arrays as it is."""
    if arrays is None or not getattr(net, "win_exact", False):  # 沒有資料，或不是精確視窗網路
        return arrays  # 原樣回傳
    if "MOVX" not in arrays:  # 這組陣列還沒打包過
        import pid_winx  # 精確視窗的模組（已封存於 experiments/，要用精確視窗時兩個儲存庫都切到 tag pre-restructure-20261127）
        arrays["MOVX"] = pid_winx.pack_mov(arrays["POS"], arrays["MOV"], arrays["LEN"])  # 把每手那顆子被提走的手數一併編進顏色值
    return dict(arrays, MOV=arrays["MOVX"])  # 以打包後的顏色取代 MOV


USE_DATA_PARALLEL = False  # --dp：微調的訓練前向傳遞分散到所有可見的 GPU（損失仍在 GPU 0）


def _training_forward(net):  # 訓練時用的前向傳遞物件
    """The network itself, or with --dp and two or more visible GPUs a DataParallel copy of it for the training forward
    (the same construction as the trainer's parallel helper: autocast is set again inside every replica thread). For the
    512x10 networks with the second window, whose 2,048-game episode does not fit one 140 GB card (METHOD_NOTES 2.204)."""
    if not USE_DATA_PARALLEL or torch.cuda.device_count() < 2:  # 沒開 --dp 或只有一張卡
        return net  # 直接用網路本身

    class BF16Replica(torch.nn.Module):  # 包一層，讓每個副本都在 bf16 autocast 下執行
        def __init__(self, base):  # 建構子
            super().__init__()  # 初始化 nn.Module
            self.base = base  # 被包的原網路

        def forward(self, *args, **kwargs):  # 前向傳遞
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.is_autocast_enabled("cuda")):  # 在副本執行緒內重設 bf16 autocast，啟用與否沿用目前狀態
                return self.base(*args, **kwargs)  # 呼叫原網路

    return torch.nn.DataParallel(BF16Replica(net), device_ids=list(range(torch.cuda.device_count())))  # 分散到所有可見的 GPU


def embed(net, arrays, idx, batch=1024):  # 算出一組棋局的向量
    arrays = _exact(net, arrays)  # 精確視窗網路先打包顏色
    net.eval()  # 推論模式（關閉 dropout）
    out = np.zeros((len(idx), m88.D_OUT), np.float32)  # 每局一個 128 維向量
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 不算梯度、用 bf16
        for i in range(0, len(idx), batch):  # 分批計算
            r = idx[i:i + batch]  # 這一批的棋局索引
            out[i:i + batch] = net(torch.as_tensor(arrays["GL"][r]).cuda(),  # 逐手向量、落點與顏色
                torch.as_tensor(arrays["POS"][r].astype(np.int64)).cuda(),  # 落點轉 int64 搬到 GPU
                torch.as_tensor(arrays["MOV"][r].astype(np.int64)).cuda(),  # 執色轉 int64 搬到 GPU
                                   torch.as_tensor(arrays["LEN"][r].astype(np.int64)).cuda(),  # 長度與主體方顏色；結果取回 CPU
                                   torch.as_tensor(arrays["SUBJ"][r].astype(np.int64)).cuda()).float().cpu().numpy()  # 主體方顏色；輸出轉 float 取回 CPU
    net.train()  # 回到訓練模式
    return out  # 每局的向量


def sym_table():  # 棋盤 8 種對稱的落點對照表
    """[8, 363]: where a point goes under each board symmetry (361 = pass and 362 = padding stay); as experiments/pid_seq_train.py --sym-aug."""
    yy, xx = np.divmod(np.arange(361), 19)  # 每個點的列與行
    maps = [(xx, yy), (18 - xx, yy), (xx, 18 - yy), (18 - xx, 18 - yy),  # 8 種對稱後的 (x, y)
        (yy, xx), (18 - yy, xx), (yy, 18 - xx), (18 - yy, 18 - xx)]  # 後四種：先交換 x、y 再做鏡射
    return np.stack([np.concatenate([b_ * 19 + a_, [361, 362]]) for a_, b_ in maps]).astype(np.int16)  # 換回點編號，pass 與補齊保持原值


def finetune(net, pool_arrays, owner, steps_out, save, learning_rate, p_ep, m_ep,  # 題池微調的主迴圈
        seed, log, horizon=None, mix=None, warm=50, views=1, sym_aug=False):  # 種子、紀錄函式，以及排程、混入、暖身、視角與對稱選項
    """pool_arrays: arrays of every pool game; owner [n] candidate index or -1 (question game). Calls save(step, vectors) at steps_out."""
    pool_arrays, mix = _exact(net, pool_arrays), _exact(net, mix)  # 精確視窗網路先打包顏色
    rng = np.random.default_rng(seed)  # 抽情節用的亂數
    torch.manual_seed(seed)  # 固定網路端的亂數
    cand = np.flatnonzero(owner >= 0)  # 候選棋局的索引
    n_candidates = int(owner.max()) + 1  # 候選人數
    games_by_cand = [cand[owner[cand] == c] for c in range(n_candidates)]  # 每位候選人的棋局索引
    m_ep = min(m_ep, min(len(b) for b in games_by_cand))  # 每人取的局數不超過局數最少的候選人
    p_ep = min(p_ep, n_candidates)  # 每個情節的人數不超過候選人數
    everything = np.arange(len(owner))  # 題池全部棋局（輸出向量用）
    save0 = save  # 保留原本的存檔函式
    SYM = sym_table() if views > 1 or sym_aug else None  # 需要對稱時才建表
    rng_sym = np.random.default_rng(seed + 7919)  # 對稱用獨立的亂數流：有無增強抽到的情節都相同

    def save(step, vec):  # 有 --views k 時，另存題池在棋盤對稱 1 .. k-1 下的向量（後綴 v<i>）
        save0(step, vec, "")  # 原方向的向量
        for i in range(1, views):  # 其他對稱視角
            B = dict(pool_arrays)  # 淺複製，只換 POS
            B["POS"] = SYM[i][pool_arrays["POS"].astype(np.int64)]  # 套用第 i 種對稱
            save0(step, embed(net, B, everything), f"v{i}")  # 存這個視角的向量
    mix_by = None  # 預設不混入其他玩家
    if mix is not None:  # 每個情節混入另一批玩家（佔一半；--mix-fold 為訓練玩家，--mix-original 為同一邊原題池的候選人）：學題池的同時保住一般的辨識力
        m_own = mix["owner"]  # 混入棋局的玩家索引
        ids = [c for c in np.unique(m_own) if (m_own == c).sum() >= m_ep]  # 局數足夠的玩家
        mix_by = [np.flatnonzero(m_own == c) for c in ids]  # 每位混入玩家的棋局索引
        log(f"  mixing in {len(mix_by)} training players ({len(m_own)} games)")  # 回報混入的規模
    if 0 in steps_out:  # 要存未微調的向量
        save(0, embed(net, pool_arrays, everything))  # 第 0 步 = 原網路
    last = max(steps_out)  # 微調的總步數
    if last == 0:  # 只要第 0 步
        return  # 不必訓練
    opt = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=0.05)  # 微調網路的全部參數（AdamW，權重衰減 0.05）
    hz = horizon or last  # 餘弦排程跑 `horizon` 步，即使微調較早停止（11-12：第一次的 t = 100 來自 1,000 步的排程）
    sched = torch.optim.lr_scheduler.LambdaLR(opt,  # 線性暖身乘上餘弦衰減
        lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, hz) / hz)))  # 學習率倍率：暖身比例乘上餘弦項
    net.train()  # 訓練模式
    fwd = _training_forward(net)  # 訓練用的前向傳遞（可能是 DataParallel）
    if fwd is not net:  # 用了多張 GPU
        log(f"  training forward across {torch.cuda.device_count()} GPUs (--dp)")  # 回報
    episode_players, loss_sum, acc_sum, start_time = np.arange(p_ep), 0.0, 0.0, time.time()  # 情節內的玩家編號；損失與正確率的累計；計時
    for step in range(last):  # 每一步一個情節
        n_pool = p_ep if mix_by is None else p_ep // 2  # 情節中題池候選人的人數
        pl = rng.choice(n_candidates, n_pool, replace=False)  # 抽候選人
        rows = np.concatenate([rng.choice(games_by_cand[c], m_ep, replace=False) for c in pl])  # 每人抽 m_ep 局
        batch = {k: pool_arrays[k][rows] for k in ("GL", "POS", "MOV", "LEN", "SUBJ")}  # 組成這個情節的輸入
        if mix_by is not None:  # 混入另一半的玩家
            mrows = np.concatenate([rng.choice(mix_by[c], m_ep, replace=False)  # 抽混入玩家與其棋局
                    for c in rng.choice(len(mix_by), p_ep - n_pool, replace=False)])  # 不重複抽出補足情節人數的混入玩家
            batch = {k: np.concatenate([batch[k], mix[k][mrows]]) for k in batch}  # 接在題池候選人之後
        if sym_aug:  # 每步一種隨機棋盤對稱，套在落點上（同 experiments/pid_seq_train.py --sym-aug）
            batch["POS"] = SYM[rng_sym.integers(8)][batch["POS"].astype(np.int64)]  # 套用對稱
        with torch.autocast("cuda", dtype=torch.bfloat16):  # bf16 前向傳遞
            z = fwd(torch.as_tensor(batch["GL"]).cuda(), torch.as_tensor(batch["POS"].astype(np.int64)).cuda(),  # 逐手向量、落點與顏色
                torch.as_tensor(batch["MOV"].astype(np.int64)).cuda(),  # 執色轉 int64 搬到 GPU
                    torch.as_tensor(batch["LEN"].astype(np.int64)).cuda(),  # 長度與主體方顏色
                    torch.as_tensor(batch["SUBJ"].astype(np.int64)).cuda())  # 主體方顏色轉 int64 搬到 GPU
        z = z.float().reshape(p_ep, m_ep, m88.D_OUT)  # [玩家, 局, 128]
        tot = z.sum(1)  # 每人各局向量的和（原型）
        sc = net.log_scale.exp()  # 網路學到的 logit 縮放倍數（相當於溫度的倒數）
        logits = sc * z.reshape(-1, m88.D_OUT) @ torch.nn.functional.normalize(tot, dim=-1).T  # 每局對每位玩家原型的相似度
        own = sc * (z * torch.nn.functional.normalize(tot[:, None] - z, dim=-1)).sum(-1).reshape(-1)  # 自己那一局不算進自己玩家的原型
        tgt = torch.as_tensor(np.repeat(episode_players, m_ep)).cuda()  # 每局的正解玩家
        logits = logits.scatter(1, tgt[:, None], own[:, None])  # 正解那一欄換成排除自己後的相似度
        loss = torch.nn.functional.cross_entropy(logits, tgt)  # 情節內的交叉熵
        opt.zero_grad(set_to_none=True)  # 清掉上一步的梯度
        loss.backward()  # 反向傳播
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 梯度裁剪
        opt.step()  # 更新權重
        sched.step()  # 更新學習率
        loss_sum += float(loss.detach())  # 累計這一步的損失
        acc_sum += float((logits.argmax(1) == tgt).float().mean())  # 累計情節內的 top-1 命中率
        if (step + 1) % 50 == 0:  # 每 50 步回報一次
            log(f"  step {step + 1}/{last}: loss {loss_sum / 50:.4f}, episode top-1 {acc_sum / 50:.3f} of {p_ep}, "  # 印出平均損失、正確率與速度
                f"{(time.time() - start_time) / (step + 1):.2f} s/step")  # 訊息後半：每步平均秒數
            loss_sum = acc_sum = 0.0  # 累計歸零
        if step + 1 in steps_out:  # 到了要存的步數
            save(step + 1, embed(net, pool_arrays, everything))  # 存題池全部棋局的向量


ARCH0 = (m88.D, m88.LAYERS, m88.HEADS, m88.FFN)  # m88 預設的網路大小，載入其他大小後要還原
# 依檢查點記錄的名稱（pid_seq_train.py --sup-name）選有監督的特徵集：官方題池的分段檔、競賽
# 訓練棋局的分段檔（sim 模式）、該特徵集的統計檔
SUP_SETS = {None: ([str(WORK_ROOT / "pid_v2/sup_pools/ply")],  # 檢查點沒記錄名稱時用的特徵集（sup_pools／probeb／probec）
        [str(WORK_ROOT / "pid_v2/probeb/ply"), str(WORK_ROOT / "pid_v2/probec/ply")],  # 訓練棋局的特徵：probeb 與 probec 的逐手資料夾
        str(WORK_ROOT / "pid_v2/probeb/stats.npz")),  # 共用的尺度檔 probeb/stats.npz
            "js": ([str(WORK_ROOT / "pid_v2/supj/pools")],  # 檢查點記錄名稱為 js 時用的特徵集（supj／probep）
                [str(WORK_ROOT / "pid_v2/probep/ply_js"), str(WORK_ROOT / "pid_v2/supj/comp")],  # 訓練棋局的特徵：probep/ply_js 與 supj/comp
                str(WORK_ROOT / "pid_v2/probep/stats_js.npz"))}  # 尺度檔 probep/stats_js.npz，結束字典


def load_net(ckpt, state="best"):  # 載入一個基礎檢查點
    st = torch.load(ckpt, map_location="cpu", weights_only=False)  # 讀檢查點（含設定）
    m88.D, m88.LAYERS, m88.HEADS, m88.FFN = st.get("arch", ARCH0)  # 以 pid_seq_train.py --arch 訓練的網路依其自己的大小重建
    net = m88.build_model()  # 依目前的大小建網路
    m88.D, m88.LAYERS, m88.HEADS, m88.FFN = ARCH0  # 還原預設大小
    if st.get("win"):  # 帶視窗輸入的網路（pid_seq_train_w.py --shape-win，METHOD_NOTES 2.170）
        import pid_win  # 視窗編碼器與分派
        pid_win.wrap(net, st["win"])  # 依存下的設定加上視窗編碼器
    net.load_state_dict(st["best_state" if state == "best" else "net"])  # 載入最佳或最後的權重
    net.sup_cfg = st.get("sup")  # pid_seq_train.py --sup-dims：帶有監督特徵的輸入維度（METHOD_NOTES 2.98）
    return net.cuda()  # 搬到 GPU


def add_finetune_arguments(parser):  # 加入題池微調的命令列選項
    """main 的第一段：加入題池微調的命令列選項（題池模式、網路與檢查點、步數與學習率、混入與留出、對稱視角等）；沒有回傳值。"""
    parser.add_argument("--mode", required=True, choices=("sim", "official", "oldsim", "orig"))  # 四種題池
    parser.add_argument("--side", choices=("pub", "priv"), default="pub", help="oldsim: which ORIGINAL pool")  # 原題池的哪一邊（oldsim／orig）
    parser.add_argument("--ply-original", default=str(WORK_ROOT / "pid_v2/ply_original"))  # 原題池候選人的逐手特徵
    parser.add_argument("--ply-origq", default=str(WORK_ROOT / "pid_v2/ply_origq"), help="orig mode: per-ply parts of "  # 原題池題目棋局的逐手特徵
        "the ORIGINAL pools' question games (pid_v2_ply_extract.py --original-questions)")  # 說明後半：--original-questions 抽出的題目棋局
    parser.add_argument("--fold", type=int, default=1)  # sim 模式的折
    parser.add_argument("--seed", type=int, default=0)  # sim 模式的題池種子，也決定微調的亂數
    parser.add_argument("--pool", choices=("pub2", "priv2"), default="pub2")  # official 模式的新增池
    parser.add_argument("--net", type=int, default=-1)  # 網路編號 v（讀 ckpt_<v><後綴>.pt）：1–4 為訓練時留出該折的網路，-1 為沒有留出任何一折的網路
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 100, 300, 600, 1000])  # 要輸出向量的步數
    parser.add_argument("--lr", type=float, default=1e-4)  # 學習率
    parser.add_argument("--horizon", type=int, default=None,  # 餘弦排程的長度
        help="length of the cosine schedule (default: the last step asked for)")  # 說明：預設為要求的最後一步
    parser.add_argument("--tag", default="", help="suffix of the output names (a recipe label)")  # 輸出檔名的後綴
    parser.add_argument("--mix-fold", type=int, default=0, help="mix training players of this fold into every episode "  # 混入某一折的訓練玩家
        "(0 = none; the network must not be scored on that fold)")  # 說明後半：0 = 不混入，網路不可在該折評分
    parser.add_argument("--p-ep", type=int, default=256)  # 每個情節的玩家數
    parser.add_argument("--m-ep", type=int, default=8)  # 每位玩家的局數
    parser.add_argument("--ckpt-dir", default=str(AICUP1 / "results/m88"))  # 基礎檢查點的資料夾
    parser.add_argument("--ckpt-suffix", default="", help="checkpoint file ckpt_<v><suffix>.pt")  # 檢查點檔名的後綴
    parser.add_argument("--ply-dir", default=str(WORK_ROOT / "pid_v2/ply_official"))  # 新增池的逐手特徵
    parser.add_argument("--tests-dir", default=str(REPO_ROOT / "data" / "tests_1111"))  # 官方 v2 檔所在資料夾
    parser.add_argument("--out", default=str(WORK_ROOT / "pid_v2/seq_ft"))  # 向量的輸出資料夾
    parser.add_argument("--state", choices=("best", "last"), default="best",  # 用檢查點的哪一份權重
        help="the checkpoint's state with the best held-out top-1 on seen players, or the one after its final step")  # 說明：best 為留出 top-1 最佳的狀態，last 為最後一步
    parser.add_argument("--holdout", type=int, default=0,  # 擬題池：每人留出的局數
        help="official mode: games per candidate kept out of the fine-tune (pseudo-pool; 0 = the real pool)")  # 說明：官方模式用，0 = 真正的題池
    parser.add_argument("--holdout-seed", type=int, default=0)  # 留局的抽樣種子（oldsim 模式也用它切模擬題池）
    parser.add_argument("--views", type=int, default=1, help="1-8: also write the vectors of the whole pool under that "  # 另存幾種對稱視角的向量
        "many board symmetries (test-time views of a network "  # 說明中段：整個題池在多種盤面對稱下的向量
                                                         "trained with --sym-aug; the same symmetry for every game of the pool; METHOD_NOTES 2.59)")  # 說明文字的後半
    parser.add_argument("--sym-aug", action="store_true",  # 微調時加對稱增強
        help="one random board symmetry per fine-tune step (for networks trained with --sym-aug; METHOD_NOTES 2.69)")  # 說明：每步隨機一種對稱，給 --sym-aug 訓練的網路
    parser.add_argument("--dp", action="store_true", help="split the fine-tune's training forward over the visible "  # 訓練前向傳遞分散到多張 GPU
        "GPUs (two or more); for networks whose episode does not fit one card")  # 說明後半：給單張卡放不下一個情節的網路
    parser.add_argument("--warm", type=int, default=50, help="steps of the linear learning-rate warm-up (50: a 50-step "  # 學習率線性暖身的步數
        "fine-tune never leaves the warm-up; METHOD_NOTES 2.55)")  # 說明後半：50 步的微調始終在暖身期內
    parser.add_argument("--mix-original", default=None, help="official mode: directory of "  # 混入同一邊原題池的候選人
        "scripts/pid_v2_ply_extract.py --original; the candidates of the ORIGINAL pool of the same side "  # 說明中段：--original 的輸出資料夾與同邊原題池的候選人
                                                           "(pub for pub2, priv for priv2; never the other side) fill half of every episode (METHOD_NOTES 2.54)")  # 說明文字的後半


def collect_sim_fold_parts(files, need, parts):  # 平行讀取模擬題池用到的棋局
    """main 在 sim 模式的一段：平行讀取該折的逐手特徵分段檔，只把模擬題池用到的棋局各欄收進 parts；沒有回傳值。"""
    with mp.get_context("fork").Pool(12) as pool:  # 平行讀取分段檔
        for batch_start in range(0, len(files), 48):  # 每次 48 個檔
            for key, _pid, GL, POS, MOV, LEN, SUBJ in pool.map(m88.read_part,  # 讀成補齊後的陣列
                    files[batch_start:batch_start + 48], chunksize=2):  # 每批 48 個分段檔，兩個一組派工
                keep_mask = np.array([k in need for k in key])  # 只留題池用到的局
                if keep_mask.any():  # 這個分段檔有需要的局
                    for name, arr in (("key", key), ("GL", GL), ("POS", POS),  # 各欄
                            ("MOV", MOV), ("LEN", LEN), ("SUBJ", SUBJ)):  # 執色、手數與主體顏色
                        parts[name].append(arr[keep_mask])  # 收集


def collect_original_side_parts(args, parts):  # 收集原題池某一邊的候選棋局
    """main 在 oldsim 模式的一段：走過原題池候選人的逐手分段檔，把 --side 這一邊的候選棋局各欄收進 parts；沒有回傳值。"""
    for part_path in sorted(glob.glob(f"{args.ply_original}/ply_*.npz")):  # 原題池候選人的逐手分段檔
        if part_path.endswith(".tmp.npz"):  # 寫到一半的暫存檔
            continue  # 略過
        npz_data = np.load(part_path)  # 讀一個分段檔
        key = npz_data["key"].astype(str)  # 棋局鍵
        keep_mask = np.array([k.split(":")[2].startswith(args.side + "_g_") for k in key])  # 只留這一邊的候選棋局
        if keep_mask.any():  # 有這一邊的局
            for name in parts:  # 各欄
                parts[name].append(key[keep_mask] if name == "key" else npz_data[name][keep_mask])  # 收集


def collect_orig_mode_parts(args, own_all, parts):  # 收集原題池的候選與題目棋局
    """main 在 orig 模式的一段：走過原題池候選人與題目棋局的逐手分段檔，把這一邊的候選棋局與題目棋局各欄收進 parts；沒有回傳值。"""
    for part_path in (sorted(glob.glob(f"{args.ply_original}/ply_*.npz"))  # 候選人與題目棋局的分段檔
            + sorted(glob.glob(f"{args.ply_origq}/ply_*.npz"))):  # 再接上題目棋局的分段檔
        if part_path.endswith(".tmp.npz"):  # 寫到一半的暫存檔
            continue  # 略過
        npz_data = np.load(part_path)  # 讀一個分段檔
        key = npz_data["key"].astype(str)  # 棋局鍵
        keep_mask = np.array([(k in own_all and k.split(":")[2].startswith(args.side + "_g_"))  # 這一邊的候選棋局與題目棋局
                or k.startswith(f"q:{args.side}_q_") for k in key])  # 或是這一邊的題目棋局
        if keep_mask.any():  # 有需要的局
            for name in parts:  # 各欄
                parts[name].append(key[keep_mask] if name == "key" else npz_data[name][keep_mask])  # 收集


def collect_added_pool_parts(args, own, parts):  # 收集新增池的候選與題目棋局
    """main 在 official 模式的一段：走過新增池的逐手分段檔，把這個題池的候選棋局與題目棋局各欄收進 parts；沒有回傳值。"""
    for part_path in sorted(glob.glob(f"{args.ply_dir}/ply_*.npz")):  # 新增池的逐手分段檔
        if part_path.endswith(".tmp.npz"):  # 寫到一半的暫存檔
            continue  # 略過
        npz_data = np.load(part_path)  # 讀一個分段檔
        key = npz_data["key"].astype(str)  # 棋局鍵
        keep_mask = np.array([(k in own) or k.startswith(f"q:{args.pool}_") for k in key])  # 這個題池的候選棋局與題目棋局
        if keep_mask.any():  # 有需要的局
            for name in parts:  # 各欄
                parts[name].append(key[keep_mask] if name == "key" else npz_data[name][keep_mask])  # 收集


def finetune_and_save_vectors(own, pool_arrays, log, players, tag, ckpt, args, out):  # 載入網路並執行題池微調
    """main 的最後一段：算出每局的擁有者、載入基礎網路、需要時放入有監督特徵並準備混入的棋局，然後執行題池微調並在指定步數寫出向量；沒有回傳值。"""
    owner = np.array([own.get(k, -1) for k in pool_arrays["key"]])  # 每局的擁有者索引；題目棋局與留出的局為 -1，不進微調
    log(f"{tag}: {len(owner)} games ({int((owner >= 0).sum())} candidate games of {len(players)} players, "  # 回報題池規模與檢查點
        f"{int((owner < 0).sum())} question games); network {ckpt.name}")  # 訊息後半：題目局數與檢查點檔名
    net = load_net(ckpt, args.state)  # 載入基礎檢查點
    if net.sup_cfg:  # 題池棋局要有與網路訓練時相同的有監督特徵
        assert not args.mix_fold and not args.mix_original, "the mixing options have no supervised features"  # 混入選項沒有有監督特徵
        sys.path.insert(0, str(REPO_ROOT / "scripts"))  # 確保找得到 pid_sup
        import pid_sup  # 有監督逐手特徵的工具
        pools_, train_, stats_ = SUP_SETS[net.sup_cfg.get("name")]  # 依檢查點記錄的名稱選特徵集
        stores = train_ if args.mode == "sim" else pools_  # sim 用訓練棋局的特徵，其餘用官方題池的特徵
        idx_s, D_s = pid_sup.dense(pid_sup.load_sup(stores, stats_),  # 對齊題池棋局順序的特徵
            pool_arrays["key"].tolist(), pool_arrays["GL"].shape[1])  # 題池的棋局鍵與補齊後的長度
        if (idx_s < 0).any():  # 有局沒有有監督特徵
            raise KeyError(f"{int((idx_s < 0).sum())} pool games without supervised per-ply features, e.g. "  # 停下
                f"{pool_arrays['key'][idx_s < 0][:3].tolist()}")  # 訊息後半：最多列出三個缺特徵的棋局鍵
        z_s = D_s[idx_s].astype(np.float32)  # 依題池順序取出
        pool_arrays["GL"] = pid_sup.put(pool_arrays["GL"].astype(np.float32), z_s, net.mu.float().cpu().numpy(),  # 寫進網路指定的輸入維度
            net.sd.float().cpu().numpy(), tuple(net.sup_cfg["dims"]), bool(net.sup_cfg["only"]))  # 網路的標準差、目標維度與是否只用這些特徵
        log(f"supervised features in input dimensions {net.sup_cfg['dims']}{' (alone)' if net.sup_cfg['only'] else ''} "  # 回報
            f"for all {len(idx_s)} games")  # 訊息後半：涵蓋的局數

    def save(step, vec, view=""):  # 寫出某一步的題池向量
        dest = out / f"{tag}{view}_t{step}.npz"  # 檔案只會完整出現或不存在：其他工作會列出這個資料夾（平行的工作鏈）
        tmp = dest.with_name(dest.name + ".tmp.npz")  # 先寫暫存檔
        np.savez(tmp, key=pool_arrays["key"], emb=vec.astype(np.float16), step=np.array(step))  # 鍵、fp16 向量與步數
        os.replace(tmp, dest)  # 原子換名
        log(f"  vectors after {step} steps written{' (symmetry view ' + view[1:] + ')' if view else ''}")  # 回報

    mix = None  # 預設不混入
    if args.mix_fold:  # 混入某一折的訓練玩家
        files = [f for d in m88.DIRS for f in sorted((d / f"fold{args.mix_fold}").glob("games_s*_p*.csv"))]  # 該折的逐手特徵分段檔
        parts = {x: [] for x in ("pid", "GL", "POS", "MOV", "LEN", "SUBJ")}  # 收集各欄
        with mp.get_context("fork").Pool(12) as pool:  # 平行讀取
            for batch_start in range(0, len(files), 48):  # 每次 48 個檔
                for _key, pid, GL, POS, MOV, LEN, SUBJ in pool.map(m88.read_part,  # 讀成補齊後的陣列
                        files[batch_start:batch_start + 48], chunksize=2):  # 每批 48 個分段檔，兩個一組派工
                    for name, arr in (("pid", pid), ("GL", GL), ("POS", POS),  # 各欄
                            ("MOV", MOV), ("LEN", LEN), ("SUBJ", SUBJ)):  # 執色、手數與主體顏色
                        parts[name].append(arr)  # 收集
        mix = {k: np.concatenate(x) for k, x in parts.items()}  # 串接
        mix["owner"] = np.unique(mix.pop("pid"), return_inverse=True)[1]  # 玩家編號換成索引
    if args.mix_original:  # 混入同一邊原題池的候選人
        assert args.mode == "official" and mix is None  # 只用於新增池，且不與 --mix-fold 併用
        side = args.pool[:-1]  # 題池名稱去掉結尾的 2：pub2 -> pub、priv2 -> priv
        c0 = pd.read_csv(Path(args.tests_dir)  # 原題池候選檔（只讀兩欄）
            / f"player_identification_candidates_{'public' if side == 'pub' else 'private'}.csv",  # 依 side 選公開或私有的候選檔
            dtype=str, usecols=["game_id", "player_id"])  # 當字串讀，只取棋局與玩家兩欄
        own0 = {f"c:{i}:{g}": p for i, (g, p) in enumerate(zip(c0.game_id, c0.player_id))}  # 鍵 → 候選人編號
        parts = {x: [] for x in ("pid", "GL", "POS", "MOV", "LEN", "SUBJ")}  # 收集各欄
        for part_path in sorted(glob.glob(f"{args.mix_original}/ply_*.npz")):  # 原題池候選人的逐手分段檔
            if part_path.endswith(".tmp.npz"):  # 寫到一半的暫存檔
                continue  # 略過
            npz_data = np.load(part_path)  # 讀一個分段檔
            key = npz_data["key"].astype(str)  # 棋局鍵
            keep_mask = np.array([k.split(":")[2].startswith(side + "_g_") for k in key])  # 只留同一邊（Public／Private 不混）
            if keep_mask.any():  # 有需要的局
                parts["pid"].append(np.array([own0[k] for k in key[keep_mask]]))  # 擁有者
                for name in ("GL", "POS", "MOV", "LEN", "SUBJ"):  # 各欄
                    parts[name].append(npz_data[name][keep_mask])  # 收集
        mix = {k: np.concatenate(x) for k, x in parts.items()}  # 串接
        assert all(p.startswith(side + "_p_") for p in np.unique(mix["pid"]))  # 確認沒有混到另一邊
        mix["owner"] = np.unique(mix.pop("pid"), return_inverse=True)[1]  # 玩家編號換成索引
        log(f"original pool '{side}': {len(mix['owner'])} candidate games of {int(mix['owner'].max()) + 1} candidates "  # 回報
            f"in every episode's second half")  # 訊息後半：放在每個情節的後半
    finetune(net, pool_arrays, owner, sorted(set(args.steps)), save, args.lr, args.p_ep,  # 執行微調並存向量
        args.m_ep, 1000 + args.seed, log, args.horizon, mix, args.warm, args.views, args.sym_aug)  # 每人局數、種子（加 1000）、紀錄函式與其餘微調選項


def main(argv=None):  # 命令列進入點
    global USE_DATA_PARALLEL  # --dp 要改全域旗標
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 以模組說明第一行當描述
    add_finetune_arguments(parser)  # 定義這支微調程式的全部選項
    args = parser.parse_args(argv)  # 解析參數
    USE_DATA_PARALLEL = args.dp  # 設定全域旗標
    t0 = time.time()  # 計時起點
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    out = Path(args.out)  # 輸出資料夾
    out.mkdir(parents=True, exist_ok=True)  # 不存在就建立
    if args.mode == "sim":  # 訓練玩家的模擬題池
        import aicup_pid  # 訓練資料的位置
        from aicup_pid import v2  # 每局列與訓練棋局清單
        from aicup_pid.paths import FOLDS_CSV  # 玩家分折表
        from pid_v2_sim2 import build  # 與 pid_v2_sim2.py 相同的題池建法（該檔已封存於 experiments/，--mode sim 要兩個儲存庫都切到 tag pre-restructure-20261127）
        games = v2.training_games(aicup_pid.TRAIN_DIR).merge(  # 訓練棋局標上所屬的折
            pd.read_csv(FOLDS_CSV, dtype={"player_id": str})[["player_id", "fold"]], on="player_id")  # 以 player_id 併入玩家的折別表
        rows = v2.load_side_rows(AICUP1)  # 每局列（決定哪些局可用）
        npz_data = np.load(REPO_ROOT / "data" / "seq" / f"fold{args.fold}.npz")  # 該折已有序列向量的棋局
        g = games[(games.fold == args.fold) & games.game_key.isin(rows.keys())  # 該折可用的棋局
            & games.game_key.isin(set(npz_data["key"].astype(str)))]  # 且棋局鍵出現在 npz_data 的鍵中
        cands, questions, _owner, _block, _sgfs, _info = build(g, args.seed)  # 建模擬題池
        players = sorted(cands)  # 候選人排序
        own = {k: i for i, p in enumerate(players) for k, _ in cands[p]}  # 候選棋局 → 候選人索引
        need = set(own) | {k for q in questions for k, _ in q}  # 題池需要的全部棋局
        files = [f for d in m88.DIRS for f in sorted((d / f"fold{args.fold}").glob("games_s*_p*.csv"))]  # 該折的逐手特徵分段檔
        parts = {x: [] for x in ("key", "GL", "POS", "MOV", "LEN", "SUBJ")}  # 收集各欄
        collect_sim_fold_parts(files, need, parts)  # 從該折分段檔收集題池的棋局
        pool_arrays = {k: np.concatenate(x) for k, x in parts.items()}  # 串接成題池的陣列
        if set(pool_arrays["key"].tolist()) != need:  # 有局沒有逐手向量
            raise ValueError(f"{len(need) - len(set(pool_arrays['key'].tolist()))} pool games without per-ply vectors")  # 停下
        tag, ckpt = (f"sim_f{args.fold}_s{args.seed}{args.tag}",  # 輸出名稱；用沒看過該折玩家的網路
            Path(args.ckpt_dir) / f"ckpt_{args.fold}{args.ckpt_suffix}.pt")  # 檢查點：留出該折的網路
    elif args.mode == "oldsim":  # aicup_pid.v2.original_sim 的模擬題池：只在其 10 局候選集上微調 -> oldsim_<side>_s<seed>_net<v><tag>_t<step>.npz
        from aicup_pid import v2  # 只在原題池模擬時匯入 v2 模組（original_sim）
        parts = {x: [] for x in ("key", "GL", "POS", "MOV", "LEN", "SUBJ")}  # 收集各欄
        collect_original_side_parts(args, parts)  # 讀原題池分段檔中這一邊的棋局
        pool_arrays = {k: np.concatenate(x) for k, x in parts.items()}  # 串接
        cands, _questions, _t, _s = v2.original_sim(Path(args.tests_dir)  # 切出模擬題池
            / f"player_identification_candidates_{'public' if args.side == 'pub' else 'private'}.csv",  # 依 --side 選公開或私有的候選檔
            set(pool_arrays["key"].tolist()), args.holdout_seed)  # 可用的棋局鍵與留出用的種子
        players = sorted(cands)  # 候選人排序
        own = {k: i for i, p in enumerate(players) for k, _ in cands[p]}  # 只有 10 局候選集算候選棋局
        tag, ckpt = (f"oldsim_{args.side}_s{args.holdout_seed}_net{args.net}{args.tag}",  # 輸出名稱與檢查點
            Path(args.ckpt_dir) / f"ckpt_{args.net}{args.ckpt_suffix}.pt")  # 檢查點：--net 指定的網路
    elif args.mode == "orig":  # METHOD_NOTES 2.240：某一邊「真正的」原題池：在其候選人已存的棋局（ply_original）上微調，輸出這些棋局與該題池題目棋局的向量 -> orig_<side>_net<v><tag>_t<step>.npz
        tagname = "public" if args.side == "pub" else "private"  # 檔名用的邊
        cand_table = pd.read_csv(Path(args.tests_dir) / f"player_identification_candidates_{tagname}.csv",  # 原題池候選檔
            dtype=str, keep_default_na=False)  # 全部當字串讀，空字串不轉成缺值
        players = sorted(cand_table.player_id.unique())  # 候選人排序
        pidx = {p: i for i, p in enumerate(players)}  # 候選人 → 索引
        own_all = {f"c:{i}:{r.game_id}": pidx[r.player_id] for i, r in enumerate(cand_table.itertuples())}  # 每局候選棋局的擁有者
        parts = {x: [] for x in ("key", "GL", "POS", "MOV", "LEN", "SUBJ")}  # 收集各欄
        collect_orig_mode_parts(args, own_all, parts)  # 讀這一邊的候選與題目棋局分段檔
        pool_arrays = {k: np.concatenate(x) for k, x in parts.items()}  # 串接
        own = {k: own_all[k] for k in pool_arrays["key"].tolist() if k in own_all}  # 有逐手特徵的候選棋局
        assert len(set(own.values())) == len(players), "a candidate of the original pool has no stored game"  # 每位候選人至少要有一局
        assert (int(sum(k.startswith("q:") for k in pool_arrays["key"].tolist()))  # 必須有題目棋局
            > 0), "no question game of the original pool: run pid_v2_ply_extract.py --original-questions"  # 數量須大於 0，訊息附上補救指令
        tag, ckpt = (f"orig_{args.side}_net{args.net}{args.tag}",  # 輸出名稱與檢查點
            Path(args.ckpt_dir) / f"ckpt_{args.net}{args.ckpt_suffix}.pt")  # 檢查點：--net 指定的網路
    else:  # official：官方新增池
        tagname = "public" if args.pool == "pub2" else "private"  # 檔名用的邊
        cand_table = pd.read_csv(Path(args.tests_dir) / f"player_identification_candidates2_{tagname}.csv",  # 新增池候選檔
            dtype=str, keep_default_na=False)  # 全部當字串讀，空字串不轉成缺值
        players = sorted(cand_table.player_id.unique())  # 候選人排序
        pidx = {p: i for i, p in enumerate(players)}  # 候選人 → 索引
        own = {f"c:{i}:{r.game_id}": pidx[r.player_id] for i, r in enumerate(cand_table.itertuples())}  # 候選棋局 → 擁有者
        parts = {x: [] for x in ("key", "GL", "POS", "MOV", "LEN", "SUBJ")}  # 收集各欄
        collect_added_pool_parts(args, own, parts)  # 讀新增池分段檔中這個題池的棋局
        pool_arrays = {k: np.concatenate(x) for k, x in parts.items()}  # 串接
        tag, ckpt = (f"official_{args.pool}_net{args.net}{args.tag}",  # 輸出名稱與檢查點
            Path(args.ckpt_dir) / f"ckpt_{args.net}{args.ckpt_suffix}.pt")  # 檢查點：--net 指定的網路
        if args.holdout:  # 擬題池模式
            from aicup_pid import v2  # candidate_holdout 與 official_pool
            cands, _questions, _ids, _sgfs = v2.official_pool(Path(args.tests_dir)  # 與擬題池評估相同的候選清單
                / f"player_identification_candidates2_{tagname}.csv",  # 新增池的候選檔
                Path(args.tests_dir) / f"player_identification_test2_{tagname}.csv")  # 新增池的題目檔
            assert {k for g in cands.values() for k, _  # 兩邊的候選鍵必須一致
                in g} == set(own), "candidate keys differ from aicup_pid.v2.official_pool"  # 與 own 的鍵集合比對，附上錯誤訊息
            held = {k for g in v2.candidate_holdout(cands, args.holdout, args.holdout_seed).values() for k, _ in g}  # 留出的棋局（與擬題池評估相同的抽法）
            own = {k: i for k, i in own.items() if k not in held}  # 留出的局不進微調，當成題目
            tag = f"offsim_{args.pool}_h{args.holdout}s{args.holdout_seed}_net{args.net}{args.tag}"  # 擬題池的輸出名稱
    finetune_and_save_vectors(own, pool_arrays, log, players, tag, ckpt, args, out)  # 載入網路、微調並寫出各步向量
    return 0  # 成功


if __name__ == "__main__":  # 直接執行時
    sys.exit(main())  # 以 main 的回傳值為結束碼
