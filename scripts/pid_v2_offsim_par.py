#!/usr/bin/env python
"""The whole added-pool pipeline scored on OFFICIAL players: labelled pseudo-pools cut from each official pool's own candidates
(METHOD_NOTES 2.41). The organisers give the owner of every candidate game (600 players x 10 games; candidate games may be
used for calibration, Q&A Q10). Per pool and split seed, aicup_pid.v2.candidate_holdout takes h = 3 games of every candidate
out: the other 7 are the candidate's reference games, the 3 make its questions
  n = 1: each held-out game (1,800 questions)   n = 2: the first two (600)   n = 3: all three (600)
The sequence networks are fine-tuned on the reference games only (scripts/pid_v2_seq_finetune.py --holdout 3), so question
games are as unseen as official question games. Everything else is the official prediction path (predict_pid_v2.predict_pool:
the fusion document's components, embedding model and weights). Pools are never mixed: weights are fitted and scored inside
one pool. Differences from the real pools: 7 reference games instead of 10, no 5-game questions.

This file is experiments/pid_v2_offsim.py with the splits (pool x seed) as separate processes (METHOD_NOTES 2.190): the original
computes its eight splits one after the other in one process (about 75 minutes for four seeds), which is too slow for the
evening's verdict.  --only POOL:SEED --dump DIR  computes one split and writes it to DIR (no statistics);
--from-dumps --dump DIR  reads the splits of --seeds from DIR and prints / writes exactly what the original does (the random
stream of the statistics is the same: one permutation per pool, then the bootstraps).

Reported per pool and for both: the score by question size and their mean ("mix") for the fine-tune steps asked for, with
the document's weights; paired differences between steps (bootstrap over candidates); and the value of calibrating the
fusion weights on the pool's own candidates: weights fitted on the questions of one half of the candidates, scored on the
other half, both ways (fit set: one 1-game question per candidate plus its 2- and 3-game questions).
"""
import argparse  # 解析命令列參數
import json  # 讀融合文件
import pickle  # 切分結果的存檔格式
import re  # 從向量檔名取出網路編號
import sys  # 設定 sys.path 與結束
import time  # 計時
from pathlib import Path  # 處理路徑

import numpy as np  # 陣列運算

ROOT = Path(__file__).resolve().parents[1]  # 本儲存庫根目錄
for d in (ROOT / "src", ROOT / "scripts"):  # 本儲存庫的套件與腳本
    if str(d) not in sys.path:  # 尚未加入時
        sys.path.insert(0, str(d))  # 加到搜尋路徑最前面
import aicup_pid  # noqa: E402,F401  匯入時設定 AI_CUP_2026-1 的路徑
from aicup.ladder import to_json  # noqa: E402  輸出 JSON 的格式化工具
from aicup.submission import check_game  # noqa: E402  判斷棋局能否使用（19 路、能合法重播、該方至少一手）
from aicup_pid import v2  # noqa: E402  新增池的成分與留局切分
from aicup_pid.components import parse_all  # noqa: E402  平行解析棋譜
from aicup_pid.embed import PlayerEmbedding  # noqa: E402  每局嵌入成分的模型
from aicup_pid.fusion import Fusion, standardise  # noqa: E402  融合權重與逐列標準化
from aicup_pid.trunkstyle import load_store  # noqa: E402  讀每局主幹列
import os  # 讀取環境變數（叢集路徑的覆寫）

WORK_ROOT = Path(os.environ.get("AICUP_WORK", "/work/u2507115"))  # 叢集上不放進儲存庫的大型檔案根目錄；可用環境變數 AICUP_WORK 覆寫

SIZES = (1, 2, 3)  # 擬題池的題目局數（沒有 5 局題）


def per_question(scores, truth):  # 每題的官方分數
    rank = (scores > scores[np.arange(len(truth)), truth][:, None]).sum(1)  # 分數高於正解的候選人數（0 起算的名次）
    return np.where(rank < 5, np.exp(-rank.astype(float)), 0.0)  # 前五名得 e^-名次，否則 0 分


def mix(question_scores, question_sizes, sel=None):  # 各局數分數的平均（「mix」）
    sel = np.ones(len(question_sizes), bool) if sel is None else sel  # 預設全部題目
    return float(np.mean([question_scores[sel & (question_sizes == m)].mean() for m in SIZES]))  # 每種局數等權平均


def boot_mix(score_diff, question_sizes, cluster, n_boot, rng):  # 成對差的 bootstrap 區間
    """Bootstrap over clusters of the size-balanced mean of score_diff."""
    ids, inv = np.unique(cluster, return_inverse=True)  # 群集編號與每題所屬的群集
    num = np.stack([np.bincount(inv, weights=score_diff * (question_sizes == m), minlength=len(ids)) for m in SIZES])  # [3, K] 各群集各局數的差之和
    den = np.stack([np.bincount(inv, weights=(question_sizes == m).astype(float), minlength=len(ids)) for m in SIZES])  # 各群集各局數的題數
    pick = rng.integers(0, len(ids), (n_boot, len(ids)))  # n_boot 次有放回地抽群集
    bs = (num[:, pick].sum(2) / den[:, pick].sum(2)).mean(0)  # 每次抽樣的局數平衡平均
    return {"diff": float((num.sum(1) / den.sum(1)).mean()),  # 點估計與 95% 區間
        "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}  # 重抽樣結果的 2.5 與 97.5 百分位


def add_offsim_arguments(parser):  # 加入離線模擬評估的命令列選項
    """main 的第一段：加入擬題池離線評估的命令列選項（融合文件、切分種子、微調步數、第二份文件、bootstrap 與平行切分檔等）；沒有回傳值。"""
    parser.add_argument("--tests-dir", default=str(ROOT / "data" / "tests_1111"))  # 官方 v2 檔所在資料夾
    parser.add_argument("--fusion", default=str(ROOT / "results" / "pid_fusion_v2ge.json"))  # 要評估的融合文件
    parser.add_argument("--ft-dir", default=str(WORK_ROOT / "pid_v2/seq_ft_offsim"))  # 擬題池微調向量的資料夾
    parser.add_argument("--holdout", type=int, default=3)  # 每位候選人留出幾局當題目
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])  # 切分種子
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 50, 100])  # 要比較的微調步數
    parser.add_argument("--alt", default=None, help="a second fusion document (another network composition): scored at "  # 第二份融合文件（另一種網路組成）
        "--alt-step next to the first, paired difference")  # 說明後半：在 --alt-step 評分，與第一份成對比較
    parser.add_argument("--alt-step", type=int, default=50)  # 第二份文件使用的微調步數
    parser.add_argument("--mix", nargs="*", type=int, default=[],  # 多個步數的向量一起平均的額外一臂
        help="an extra arm 'mix': every network's vectors after each of these step counts, all averaged (e.g. 50 100)")  # 說明：各網路在這些步數的向量全部平均
    parser.add_argument("--boot", type=int, default=2000)  # bootstrap 次數
    parser.add_argument("--workers", type=int, default=12)  # 解析棋譜的行程數
    parser.add_argument("--out", required=True)  # 結果 JSON
    parser.add_argument("--only", default=None,  # 只算一個切分（平行版）
        help="POOL:SEED - compute this one split and write it to --dump; no statistics, --out is not written")  # 說明：POOL:SEED，寫到 --dump，不做統計
    parser.add_argument("--dump", default=None, help="the directory of the split files")  # 切分檔的資料夾
    parser.add_argument("--from-dumps", action="store_true",  # 讀回已算好的切分再做統計
        help="read the splits of --seeds from --dump instead of computing them")  # 說明：改從 --dump 讀 --seeds 的切分


def score_and_calibrate_splits(comps, doc, args, runs, alt, rng, half):  # 統計各臂分數、校正權重並寫檔
    """main 的後半段：以融合文件的權重計算各切分各臂的逐題分數，分組比較不同微調步數的成對差，再用各題池一半候選人校正權重並與文件權重比較，最後寫出結果 JSON；沒有回傳值。"""
    mats = lambda r, t: [r["Z"][("seq", t)] if c == "seq" else r["Z"][c] for c in comps]  # noqa: E731  依成分順序取出某切分在某一臂的矩陣
    fus = Fusion()  # 使用文件權重的融合
    fus.w = np.asarray(doc["weights"], dtype=float)  # 直接套用文件的權重
    out = {"document": Path(args.fusion).name, "holdout": args.holdout, "seeds": args.seeds,  # 結果 JSON 的骨架
        "steps": args.steps, "scores": {}, "steps_diff": {}, "calibration": {}}  # 步數與三個待填的結果區塊
    cat = lambda rs, f: np.concatenate([f(r) for r in rs])  # noqa: E731  把各切分的同一項串接
    groups = {"pub2": [r for r in runs if r["pool"] == "pub2"],  # 依題池分組，另加兩池合計
        "priv2": [r for r in runs if r["pool"] == "priv2"], "both": runs}  # priv2 的切分，以及兩池全部的切分
    arms = [*args.steps, *(["mix"] if args.mix else []), *(["alt"] if alt is not None else [])]  # 所有要比較的臂
    fus_alt = Fusion()  # 第二份文件的融合
    fus_alt.w = np.asarray((alt or doc)["weights"], dtype=float)  # 沒有第二份文件時沿用主文件的權重
    question_scores = {(id(r), t): per_question((fus_alt if t == "alt" else fus).scores(mats(r, t)), r["truth"])  # 每個切分、每一臂的逐題分數
        for r in runs for t in arms}  # 涵蓋所有切分與所有臂
    for g, group_runs in groups.items():  # 每個分組
        question_sizes = cat(group_runs, lambda r: r["n"])  # 各題的局數
        cluster = cat(group_runs, lambda r: np.char.add(r["pool"] + "|", r["truth"].astype(str)))  # 群集 = 題池＋候選人
        out["scores"][g] = {}  # 這一組的分數
        for arm in arms:  # 每一臂
            x = cat(group_runs, lambda r: question_scores[(id(r), arm)])  # 串接各切分的逐題分數
            out["scores"][g][str(arm)] = {"mix": mix(x, question_sizes),  # mix 與各局數的分數
                **{str(m): float(x[question_sizes == m].mean()) for m in SIZES}}  # 各題目局數的平均分數
        print(f"{g}: document weights, by fine-tune steps: "  # 印出這一組的分數
            + "  ".join(f"t{t} mix {v_['mix']:.4f} (n=1 {v_['1']:.4f}, n=2 {v_['2']:.4f}, n=3 {v_['3']:.4f})"  # 各步數的 mix 與 1／2／3 局題分數
                for t, v_ in out["scores"][g].items()), flush=True)  # 逐臂列出，立即輸出
        for x_, y_ in ((50, 0), (100, 0), (100, 50), *[(t, 50) for t in args.steps if t not in (0, 50, 100)],  # 要比較的成對臂
                *[("mix", t) for t in args.mix], ("alt", args.alt_step),  # mix 對各個 --mix 步數，alt 對 --alt-step
                *([("alt", 50)] if args.alt_step != 50 else [])):  # --alt-step 不是 50 時再比 alt 對 50
            if x_ in arms and y_ in arms:  # 兩臂都有算才比較
                score_diff = cat(group_runs, lambda r: question_scores[(id(r), x_)] - question_scores[(id(r), y_)])  # 逐題的成對差
                boot_result = boot_mix(score_diff, question_sizes, cluster, args.boot, rng)  # 對候選人做 bootstrap
                boot_result["by_n"] = {str(m): float(score_diff[question_sizes == m].mean()) for m in SIZES}  # 各局數的平均差
                out["steps_diff"][f"{g}: t{x_} vs t{y_}"] = boot_result  # 存進結果
                print(f"   t{x_} vs t{y_}: {boot_result['diff']:+.4f} [{boot_result['ci95'][0]:+.4f}, "  # 印出差與區間
                    f"{boot_result['ci95'][1]:+.4f}]  by n {({k: round(v_, 4) for k, v_ in boot_result['by_n'].items()})}",  # 訊息後半：區間上限與依題目局數的差
                    flush=True)  # 立即輸出，結束呼叫
    # 用題池自己的候選人校正權重：在一半候選人上擬合，在另一半計分
    for arm in [x for x in args.steps if x > 0]:  # 每個有微調的步數
        cal = {}  # 各題池的校正結果
        for pool in ("pub2", "priv2"):  # 兩池各自校正，不混用
            group_runs, H = groups[pool], half[pool]  # 這個題池的切分與候選人分半
            d_all, n_all, cl_all, w_fit = [], [], [], []  # 收集差、局數、群集與擬合出的權重
            for side in (0, 1):  # 雙向：用一半擬合、另一半計分
                fit_rows = [np.flatnonzero((H[r["truth"]] == side) & r["primary"]) for r in group_runs]  # 擬合用：這一半候選人的擬合集題目
                f2 = Fusion().fit([np.vstack(col)  # 在擬合集上擬合融合權重
                        for col in zip(*[[M[i] for M in mats(r, arm)] for r, i in zip(group_runs, fit_rows)])],  # 各切分取擬合列，逐成分疊起
                    np.concatenate([r["truth"][i] for r, i in zip(group_runs, fit_rows)]))  # 擬合列的正解串接
                w_fit.append(f2.w)  # 記下這一半擬合出的權重
                for split_run in group_runs:  # 每個切分
                    te = np.flatnonzero(H[split_run["truth"]] != side)  # 計分用：另一半候選人的全部題目
                    d_all.append(per_question(f2.scores([M[te] for M in mats(split_run, arm)]), split_run["truth"][te])  # 校正權重減文件權重的逐題差
                        - question_scores[(id(split_run), arm)][te])  # 減去文件權重在測試列的分數
                    n_all.append(split_run["n"][te])  # 收集計分題目的局數
                    cl_all.append(split_run["truth"][te])  # 收集計分題目的正解候選人，當作群集
            score_diff, question_sizes, cl = np.concatenate(d_all), np.concatenate(n_all), np.concatenate(cl_all)  # 合併兩個方向
            boot_result = boot_mix(score_diff, question_sizes, cl, args.boot, rng)  # 對候選人做 bootstrap
            boot_result["by_n"] = {str(m): float(score_diff[question_sizes == m].mean()) for m in SIZES}  # 各局數的平均差
            rows_all = [np.flatnonzero(r["primary"]) for r in group_runs]  # 全部候選人的擬合集題目
            f_all = Fusion().fit([np.vstack(col)  # 用全部候選人擬合權重；定案的 w11c＝兩池在 50 步的這組擬合值取平均（METHOD_NOTES 2.233）
                    for col in zip(*[[M[i] for M in mats(r, arm)] for r, i in zip(group_runs, rows_all)])],  # 各切分取全部擬合集題目，逐成分疊起
                np.concatenate([r["truth"][i] for r, i in zip(group_runs, rows_all)]))  # 這些題目的正解串接
            boot_result["weights_half"] = [dict(zip(comps, w.tolist())) for w in w_fit]  # 兩半各自擬合的權重
            boot_result["weights_all"] = dict(zip(comps, f_all.w.tolist()))  # 用全部候選人擬合的權重
            cal[pool] = boot_result  # 存這個題池的結果
            print(f"calibrated vs document weights, t{arm}, {pool}: {boot_result['diff']:+.4f} "  # 校正權重對文件權重的差與區間
                f"[{boot_result['ci95'][0]:+.4f}, {boot_result['ci95'][1]:+.4f}]  by n {({k: round(v_, 4) for k, v_ in boot_result['by_n'].items()})}; "  # 訊息中段：區間與依題目局數的差
                  f"weights fitted on all its candidates {({c: round(w, 2) for c, w in boot_result['weights_all'].items()})}",  # 以及用全部候選人擬合的權重
                  flush=True)  # 立即輸出，結束呼叫
        out["calibration"][str(arm)] = cal  # 依步數存校正結果
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    Path(args.out).write_text(to_json(out, indent=1) + "\n")  # 寫結果 JSON


def main(argv=None):  # 命令列進入點
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 以模組說明第一行當描述
    add_offsim_arguments(parser)  # 定義這支評估程式的全部選項
    args = parser.parse_args(argv)  # 解析參數
    start_time = time.time()  # 計時起點
    import torch  # 只為載入嵌入模型，延後匯入
    tests_path, rng = Path(args.tests_dir), np.random.default_rng(0)  # 官方檔資料夾；統計用的固定亂數流
    doc = json.loads(Path(args.fusion).read_text())  # 讀融合文件
    comps = list(doc["components"])  # 成分清單
    assert comps[-1] == "seq" and isinstance(doc["emb_model"], str)  # 逐手成分必須在最後，且要有嵌入模型
    only = (args.only.split(":")[0], int(args.only.split(":")[1])) if args.only else None  # 解析 POOL:SEED
    assert not (only and args.from_dumps) and (args.dump or not (only or args.from_dumps))  # 兩種平行模式互斥，且都需要 --dump
    if not args.from_dumps:  # 要自己算切分時才載入模型與列
        emb = PlayerEmbedding.from_state(torch.load(str(ROOT / doc["emb_model"]),  # 文件指定的每局嵌入模型
                map_location="cpu", weights_only=False))  # 載到 CPU，並允許讀取完整的物件
        store = load_store(str(ROOT / doc["trunk_store"]))  # 新增池的每局主幹列
    nets_of = lambda d_: [re.fullmatch(r"official_pub2_net(-?\d+)(.*)_t\d+\.npz", Path(x[0]).name).groups()  # noqa: E731  文件中每個網路的 (net, tag)
        for x in d_["seq_official"]]  # 逐一處理文件列出的逐手向量檔
    nets = nets_of(doc)  # 主文件的網路清單
    alt = json.loads(Path(args.alt).read_text()) if args.alt else None  # 第二份文件（可以沒有）
    assert alt is None or list(alt["components"]) == comps  # 兩份文件的成分必須相同
    print(f"document {Path(args.fusion).name}: {len(nets)} sequence networks, weights "  # 回報文件內容
        f"{dict(zip(comps, np.round(doc['weights'], 3).tolist()))}", flush=True)  # 訊息後半：各成分的權重，立即輸出
    load = lambda f: (lambda z: dict(zip(z["key"].astype(str), z["emb"].astype(np.float32))))(np.load(f))  # noqa: E731  讀一個向量檔成 {鍵: 向量}
    runs, half = [], {}  # 各切分的結果；各題池候選人的兩半分組
    for tag, pool in (("public", "pub2"), ("private", "priv2")):  # 兩個新增池依序處理（pub2 先）
        if args.from_dumps:  # 讀回模式
            for split_seed in args.seeds:  # 每個種子的切分
                with open(Path(args.dump) / f"split_{pool}_{split_seed}.pkl", "rb") as dump_file:  # 開啟切分檔
                    split_run = pickle.load(dump_file)  # 讀回切分結果
                if pool not in half:  # 這個題池第一次出現
                    half[pool] = rng.permutation(split_run["players"]) % 2  # 與原版 pid_v2_offsim.py 相同的抽法：每個題池一次，pub2 先
                runs.append(split_run)  # 收進結果
                print(split_run["line"], flush=True)  # 印出計算該切分時存下的摘要行
            continue  # 這個題池不必再算
        if only and only[0] != pool:  # 只算一個切分時跳過其他題池
            continue  # 換下一個題池
        cands, _q, _ids, sgfs = v2.official_pool(tests_path / f"player_identification_candidates2_{tag}.csv",  # 讀新增池的候選人與棋譜
            tests_path / f"player_identification_test2_{tag}.csv")  # 同一題池的題目檔
        players = sorted(cands)  # 候選人依編號排序
        half[pool] = rng.permutation(len(players)) % 2  # 權重校正用的候選人兩半
        ckeys = {k: c for g in cands.values() for k, c in g}  # 候選棋局的鍵 → 顏色
        bad = {k for k, c in ckeys.items() if not check_game(sgfs[k], c)[0] or k not in store}  # 不可用（check_game 不通過）或沒有主幹列的局，之後一律排除
        moves = parse_all({k: sgfs[k] for k in ckeys if k not in bad}, args.workers)  # 平行解析可用的候選棋局
        for split_seed in args.seeds:  # 每個切分種子
            if only and only[1] != split_seed:  # 只算指定的種子
                continue  # 跳過
            hold = v2.candidate_holdout(cands, args.holdout, split_seed)  # 每位候選人留出 h 局（與微調時相同的抽法）
            held = {k for g in hold.values() for k, _ in g}  # 留出棋局的鍵
            ref = {p: [(k, c) for k, c in cands[p] if k not in held and k not in bad] for p in players}  # 其餘的局當參考棋局
            questions, truth, primary = [], [], []  # 題目、正解、是否屬於擬合集
            for i, p in enumerate(players):  # 逐位候選人出題
                h = [(k, c) for k, c in hold[p] if k not in bad]  # 可用的留出棋局
                for j, g in enumerate(h):  # 每局各出一題 1 局題
                    questions.append([g])  # 這一局單獨成一題 1 局題
                    truth.append(i)  # 正解是第 i 位候選人
                    primary.append(j == 0)  # 每位候選人只有第一題 1 局題進擬合集
                for m in (2, 3):  # 2 局題與 3 局題
                    if len(h) >= m:  # 留出棋局夠多時
                        questions.append(h[:m])  # 取前 m 局成一題
                        truth.append(i)  # 正解是第 i 位候選人
                        primary.append(True)  # 2 局題與 3 局題都進擬合集
            truth, primary, question_sizes = np.array(truth), np.array(primary), np.array([len(q) for q in questions])  # 轉成陣列；question_sizes 是題目局數
            S = v2.components(ref, questions, moves, sgfs, doc["cfg"],  # 逐手以外的各成分
                store, emb, which=[c for c in comps if c != "seq"])  # 主幹列、嵌入模型，只算 seq 以外的成分
            std_scores = {c: standardise(S[c]) for c in S}  # 逐列標準化
            by_t = {}  # 各步數的向量
            for arm in args.steps:  # 每個微調步數
                by_t[arm] = [load(Path(args.ft_dir)  # 讀各網路在這個切分的向量
                        / f"offsim_{pool}_h{args.holdout}s{split_seed}_net{v}{tg}_t{arm}.npz") for v, tg in nets]  # 檔名含題池、留出局數、切分種子、網路與步數
                std_scores[("seq", arm)] = standardise(  # 該步數的逐手成分
                    v2.components(ref, questions, moves, sgfs, doc["cfg"], which=("seq",), seq=by_t[arm])["seq"])  # 只算 seq 成分，用該步數的向量
            if alt is not None:  # 有第二份文件時
                seqs = [  # 讀第二份文件各網路的向量
                    load(Path(args.ft_dir)  # 從微調輸出的資料夾讀檔
                        / f"offsim_{pool}_h{args.holdout}s{split_seed}_net{v}{tg}_t{args.alt_step}.npz")  # 檔名用 --alt-step 的步數
                    for v, tg in nets_of(alt)]  # 逐一處理第二份文件的網路，結束清單
                cfg_alt = {**doc["cfg"], **({"seq_near": alt["cfg"]["seq_near"]}  # 第二份文件自己的最近局設定（METHOD_NOTES 2.141）
                        if "seq_near" in alt.get("cfg", {}) else {})}  # 第二份文件沒有 seq_near 時不覆寫
                std_scores[("seq", "alt")] = standardise(  # 第二份文件的逐手成分
                    v2.components(ref, questions, moves, sgfs, cfg_alt, which=("seq",), seq=seqs)["seq"])  # 用 cfg_alt 與第二份文件的向量只算 seq
            if args.mix:  # 多步數混合的一臂
                std_scores[("seq", "mix")] = standardise(  # 各步數的向量一起平均
                    v2.components(ref, questions, moves, sgfs, doc["cfg"], which=("seq",),  # 用文件的設定只算 seq 成分
                        seq=[x for t in args.mix for x in by_t[t]])["seq"])  # 把 --mix 各步數的向量合在一起
            runs.append({"pool": pool, "seed": split_seed, "Z": std_scores,  # 存這個切分
                    "truth": truth, "n": question_sizes, "primary": primary})  # 正解、題目局數與是否屬於擬合集
            alone = {t: mix(per_question(std_scores[("seq", t)], truth), question_sizes) for t in args.steps}  # 逐手成分單獨的分數
            line = (f"{pool} split {split_seed}: {len(questions)} questions of {len(players)} candidates ({len(bad)} "  # 摘要的前半
                f"games left out); sequence component alone (mix) "  # 訊息中段：排除的局數與 seq 單獨成績的標題
                    + "  ".join(f"t{t} {x:.4f}" for t, x in alone.items()) + f" ({time.time() - start_time:.0f} s)")  # 各步數的分數與耗時
            print(line, flush=True)  # 印出摘要
            if only:  # 平行版：存檔後結束
                Path(args.dump).mkdir(parents=True, exist_ok=True)  # 建立切分資料夾
                tmp = Path(args.dump) / f"split_{pool}_{split_seed}.pkl.tmp"  # 先寫暫存檔
                with open(tmp, "wb") as dump_file:  # 開啟暫存檔
                    pickle.dump({**runs[-1], "players": len(players), "line": line}, dump_file, protocol=4)  # 另存候選人數與摘要行
                tmp.rename(Path(args.dump) / f"split_{pool}_{split_seed}.pkl")  # 寫完才換名，讀取端不會看到半個檔
                print(f"wrote {args.dump}/split_{pool}_{split_seed}.pkl ({time.time() - start_time:.0f} s)", flush=True)  # 回報
                return 0  # 這個行程只負責一個切分
    if only:  # 指定的切分沒有算到
        sys.exit(f"split {args.only} was not computed (is the seed in --seeds?)")  # 以錯誤訊息結束
    score_and_calibrate_splits(comps, doc, args, runs, alt, rng, half)  # 計分、比較步數與校正後寫出結果
    print(f"wrote {args.out} ({time.time() - start_time:.0f} s)")  # 回報


if __name__ == "__main__":  # 直接執行時
    sys.exit(main())  # 以 main 的回傳值為結束碼
