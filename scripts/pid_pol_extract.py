#!/usr/bin/env python
"""Probe P (METHOD_NOTES 2.102): features of a move RELATIVE TO WHAT THE NETWORK EXPECTED at that position.

Every feature so far describes the position (board-pooled trunk vector) and the point that was played (trunk vector at that
point). Most of the variation of the played-point vector comes from the position, not from the player: in a fight everybody
plays contact moves. The same forward pass also gives the network's policy, so the played-point vector that an average player
would produce there is known: e = sum over points of policy(point) x trunk(point). The difference x - e is the player's choice
with the position's contribution removed (a background model, as in authorship attribution).

One pass over the games (scripts/pid_trunk_extract.py policy_vectors; the subject's plies only) writes
  <out>/rows/pol_s<shard>_p<k>.npz   per game: keys, n_target, full [4C] (mean / std of pooled and played-point vectors, as
                                     pid_trunk_extract.py --full), pole [2C] (mean / std of e over the non-pass plies),
                                     pold [C] (std of x - e), pols [36] (surprisal / rank / entropy statistics, whole game
                                     and three phases)
  <out>/ply_r/sup_s<shard>_p<k>.npz  per ply, the layout of scripts/pid_sup_ply_extract.py (keys, n, t, z float16):
                                     z = the EXISTING supervised projection (--proj: mu, sd, W over [pooled, played]) applied
                                     to [pooled, played - expected], 64 dims
  <out>/ply_fc/...                   z = [the existing supervised features (64), the expected vector through the played-point
                                     half of the same projection (64)]: a network can form the difference itself
  <out>/ply_s/...                    z = [surprisal, log(1 + rank), entropy, distance to the policy's top point]
Resumable per part (a part counts as done when its rows file exists; the per-ply files are written first).
  bash scripts/nano4/shards.sh 8 python -I <this> --keys keys.txt --proj proj.npz --out DIR --workers 10
"""
import argparse  # 命令列參數
import multiprocessing as mp  # 平行重播棋譜
import os  # 寫完後原子性換名
import sys  # 匯入路徑與結束碼
import time  # 計時
from pathlib import Path  # 以路徑物件處理檔案

import numpy as np  # 陣列運算與寫檔
import torch  # 在 GPU 上跑網路

ROOT = Path(__file__).resolve().parents[1]  # 本儲存庫根目錄（本檔位於 scripts/）
for d in (ROOT / "src", ROOT / "scripts"):  # 套件與同目錄的腳本
    if str(d) not in sys.path:  # 尚未在匯入路徑上
        sys.path.insert(0, str(d))  # 加到最前面
import aicup_pid  # noqa: E402  匯入前須先設定 sys.path
import pid_trunk_extract as pid_trunk  # noqa: E402  只重播主體的手、策略向量與每局彙總
from aicup.humansl import load_humansl  # noqa: E402  載入人類棋力網路（Human SL）
from aicup.l1b import neutral_rows  # noqa: E402  中性的中繼資料列
from aicup.scoring import load_games  # noqa: E402  依棋局鍵讀取棋譜

te = pid_trunk.te  # 棋力 session 的 trunk_extract 模組
PHASES = 4  # 全局加上三個階段
N_STAT = 9  # 每個階段的統計量個數


def game_rows(played_vecs, expected_vecs, policy_stats, pos, ply_numbers, lens):  # 由逐手的量算出每局的統計
    """pole [G, 2C], pold [G, C], pols [G, PHASES x N_STAT] (see the module docstring)."""
    channels = played_vecs.shape[1]  # 主幹的通道數
    pole, pold, pols = np.zeros((len(lens), 2 * channels), np.float32), np.zeros((len(lens), channels),  # 每局的三組輸出
        np.float32), np.zeros((len(lens), PHASES * N_STAT), np.float32)  # pold 的型別，以及各階段統計量的 pols
    start = 0  # 目前這局在逐手陣列中的起點
    for game_index, (ply_count, t) in enumerate(zip(lens, ply_numbers)):  # 逐局處理
        if ply_count:  # 這局有主體的手
            sl = slice(start, start + ply_count)  # 這局的手
            on = pos[sl] < te.PASS_POS  # 落在盤上（非虛手）的手
            if on.any():  # 至少一手落在盤上
                e = expected_vecs[sl][on]  # 網路預期的落點向量
                d = played_vecs[sl][on] - e  # 實際落點向量減去預期
                pole[game_index, :channels], pole[game_index,  # 預期向量的平均與標準差、差值的標準差
                    channels:], pold[game_index] = e.mean(axis=0), e.std(axis=0), d.std(axis=0)  # pole 後半放標準差，pold 放差值的標準差
            sc = policy_stats[sl]  # 這局每手的策略統計
            for j, pm in enumerate((np.ones(ply_count, bool), t < 60, (t >= 60) & (t < 150), t >= 150)):  # 全局與三個階段（依手的序號）
                if pm.any():  # 該階段有手
                    q = sc[pm]  # 該階段的手
                    r = q[:, 1]  # 實際落點在策略中的名次
                    pols[game_index, N_STAT * j:N_STAT * (j + 1)] = [q[:, 0].mean(), q[:, 0].std(),  # 意外度的平均與標準差、名次在前 1／3／10 的比例、log(1 + 名次) 的平均
                        (r == 0).mean(), (r < 3).mean(), (r < 10).mean(), np.log1p(r).mean(),  # 名次在前 1／3／10 的比例與 log(1 + 名次) 的平均
                                                            q[:, 2].mean(), q[:, 3].mean(), q[:, 4].mean()]  # 熵、最高機率與到最高點距離的平均
        start += ply_count  # 移到下一局
    return pole, pold, pols  # 回傳三組每局統計


def main(argv=None):  # 命令列進入點
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 說明取模組說明的第一行
    parser.add_argument("--keys", required=True, help="training game keys (text file)")  # 要處理的訓練棋局鍵
    parser.add_argument("--proj", default=None,  # 既有的有監督投影
        help="the existing supervised projection (scripts/pid_sup_fit.py); not needed with --rows-only")  # 說明：pid_sup_fit.py 的投影，--rows-only 時不需要
    parser.add_argument("--ckpt", default=None, help="another KataGo checkpoint than humanv0 (probe K, METHOD_NOTES "  # 換用其他 KataGo 檢查點（探針 K）
        "2.119: a strong network as the feature extractor)")  # 說明後半：以強網路當特徵抽取器
    parser.add_argument("--rows-only", action="store_true",  # 只寫每局列
        help="write only the per-game rows (for fitting a projection), no per-ply stores")  # 說明：只寫供擬合投影用的每局列，不寫逐手檔
    parser.add_argument("--out", required=True)  # 輸出資料夾
    parser.add_argument("--workers", type=int, default=10)  # 重播的平行行程數
    parser.add_argument("--shard", type=int, default=0)  # 這個行程的分片編號
    parser.add_argument("--nshards", type=int, default=1)  # 分片總數
    parser.add_argument("--part-size", type=int, default=200)  # 每個分段的局數
    parser.add_argument("--batch", type=int, default=512)  # 網路的批次大小
    parser.add_argument("--max-parts", type=int, default=0)  # 這次執行最多處理的分段數（0＝不限）
    args = parser.parse_args(argv)  # 解析參數
    start_time = time.time()  # 計時起點
    if not args.rows_only:  # 要寫逐手特徵時才需要投影
        P = np.load(args.proj)  # 讀取有監督投影
        feat_mean, feat_std, proj_matrix = (P["mu"].astype(np.float32),  # 標準化參數與投影矩陣
            P["sd"].astype(np.float32), P["W"].astype(np.float32))  # 標準差與投影矩陣，同樣轉成 float32
        channels = len(feat_mean) // 2  # 每一半（池化、落點）的維數
    ckpt = args.ckpt or te.CKPT  # 預設用 humanv0
    out = Path(args.out)  # 輸出資料夾
    for d in (("rows",) if args.rows_only else ("rows", "ply_r", "ply_fc", "ply_s")):  # 需要的子資料夾
        (out / d).mkdir(parents=True, exist_ok=True)  # 建立子資料夾
    keys = sorted(set(pid_trunk.read_keys(args.keys)))  # 去重並排序的棋局鍵
    mine = keys[args.shard::args.nshards]  # 本分片負責的棋局
    parts = [mine[i:i + args.part_size] for i in range(0, len(mine), args.part_size)]  # 切成分段
    todo = [(k, p) for k, p in enumerate(parts) if not (out / "rows" / f"pol_s{args.shard:03d}_p{k:04d}.npz").exists()]  # rows 檔還不存在的分段
    print(f"shard {args.shard}/{args.nshards}: {len(mine)} of {len(keys)} games, {len(parts)} parts, {len(todo)} to do",  # 回報工作量
        flush=True)  # 立即輸出，結束呼叫
    if not todo:  # 全部做完了
        return 0  # 直接結束
    config = torch.load(str(ckpt), map_location="cpu", weights_only=args.ckpt is None)["config"]  # 外來的檢查點不只含張量（同棋力 session 的 experiments/ai_state_extract.py 的載入方式）
    pool = mp.get_context("fork").Pool(args.workers, initializer=te.init_worker, initargs=(config,))  # 重播用的工作行程池

    def save(path, **arrays):  # 以暫存檔加換名的方式寫 .npz
        tmp = path.with_name(path.name + ".tmp.npz")  # 暫存檔名
        np.savez(tmp, **arrays)  # 先寫暫存檔
        os.replace(tmp, path)  # 寫完才換成正式檔名

    try:  # 結束時一定關閉行程池
        model, _ = load_humansl(str(ckpt), "cuda")  # 載入網路到 GPU
        model.eval()  # 推論模式
        rows = neutral_rows()  # 中性的中繼資料列
        done_games = bad_all = 0  # 已完成局數與不合法落點的計數
        for part_index, part in todo:  # 逐分段處理
            sgf = load_games(part, aicup_pid.TRAIN_DIR)  # 讀取這一段的棋譜
            done = list(pool.imap(pid_trunk.replay_target, [(q, *sgf[q]) for q in part], chunksize=1))  # 重播棋局，只取主體那一方各手的輸入
            some = [d for d in done if len(d[3])]  # 主體至少下過一手的棋局（其他局沒有輸入特徵）
            bins, globs = np.concatenate([d[1] for d in some]), np.concatenate([d[2] for d in some])  # 所有手的盤面與全域輸入特徵
            pos, mover = np.concatenate([d[3] for d in done]), np.concatenate([d[4] for d in done])  # 所有手的落點與執色
            lens, ply_numbers = [len(d[3]) for d in done], [d[5] for d in done]  # 每局的手數與各手的序號
            G, X, E, policy_stats, bad = pid_trunk.policy_vectors(model, bins, globs, pos, mover, rows, args.batch)  # 池化、落點、預期向量與策略統計
            bad_all += bad  # 累計被判為不合法的實際落點
            if not args.rows_only:  # 要寫逐手特徵時
                z_old = ((np.hstack([G, X]) - feat_mean) / feat_std) @ proj_matrix  # 既有的有監督特徵
                expected_proj = (E / feat_std[channels:]) @ proj_matrix[channels:]  # 預期向量只經過投影中落點的那一半（不減平均：z_old - expected_proj 就是 [pooled, played - expected] 的投影）
            for arr in ((policy_stats,) if args.rows_only else (z_old, expected_proj, policy_stats)):  # 檢查要寫出的特徵
                if not np.isfinite(arr).all():  # 有非有限值
                    raise ValueError(f"part {part_index}: non-finite features")  # 中止，避免寫出壞資料
            full = pid_trunk.aggregate_full(G, X, pos, lens)  # 每局 [4C] 的平均與標準差
            pole, pold, pols = game_rows(X, E, policy_stats, pos, ply_numbers, lens)  # 每局相對於預期的統計
            head = dict(keys=np.array([d[0] for d in done]), n=np.array(lens, np.int32),  # 逐手檔共用的欄位
                t=np.concatenate(ply_numbers).astype(np.int16))  # 各手的手數編號，串接後轉 int16
            name = f"sup_s{args.shard:03d}_p{part_index:04d}.npz"  # 逐手檔名（同 pid_sup_ply_extract.py）
            if not args.rows_only:  # 先寫逐手檔
                save(out / "ply_r" / name, z=(z_old - expected_proj).astype(np.float16), **head)  # 扣掉預期後的有監督特徵
                save(out / "ply_fc" / name, z=np.hstack([z_old, expected_proj]).astype(np.float16), **head)  # 既有特徵與預期向量並列
                save(out / "ply_s" / name, z=np.stack(  # 四個策略純量：意外度、log(1 + 名次)、熵、到最高點的距離
                        [policy_stats[:, 0], np.log1p(policy_stats[:, 1]), policy_stats[:, 2], policy_stats[:, 4]],  # 取統計的第 0、1、2、4 欄，名次取 log1p
                        axis=1).astype(np.float16), **head)  # 疊成四欄、轉 float16，並附上共用欄位
            save(out / "rows" / f"pol_s{args.shard:03d}_p{part_index:04d}.npz", keys=head["keys"],  # 最後寫每局列：它存在就代表這一段完成
                n_target=np.array(lens, np.int16), full=full.astype(np.float16),  # 每局主體手數與 [4C] 的平均／標準差列 full
                 pole=pole.astype(np.float16), pold=pold.astype(np.float16), pols=pols)  # 相對於預期的每局統計
            done_games += len(part)  # 累計局數
            if (part_index % 10) == 0:  # 每 10 個分段回報一次
                print(f"part {part_index + 1}/{len(parts)}: {done_games} games, "  # 進度、速度與不合法落點數
                    f"{done_games / (time.time() - start_time):.1f} games/s, played moves outside my legality mask {bad_all}",  # 訊息後半：每秒局數與合法遮罩外的落點數
                    flush=True)  # 立即輸出，結束呼叫
            if args.max_parts and done_games >= args.max_parts * args.part_size:  # 達到 --max-parts 的分段上限
                break  # 提前結束
    finally:  # 不論成功或失敗
        pool.close()  # 關閉行程池
        pool.join()  # 等待工作行程結束
    print(f"shard {args.shard} done in {(time.time() - start_time) / 60:.1f} min; played moves outside my legality "  # 總結耗時與不合法落點數
        f"mask {bad_all}", flush=True)  # 訊息後半：遮罩外的落點數，立即輸出
    return 0  # 正常結束


if __name__ == "__main__":  # 直接執行時
    sys.exit(main())  # 以 main 的回傳值作為結束碼
