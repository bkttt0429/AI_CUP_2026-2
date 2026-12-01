#!/usr/bin/env python
"""What a hit of the overlap gate is (METHOD_NOTES 2.50): for every competition training game (fold 0 excluded, test sets
never read) whose first --prefix moves equal an external game's up to a board symmetry, describe the pair WITHOUT any account:
which rank file and which external folder, both lengths, how many moves agree from the start (under the symmetry that aligns
the prefix) and whether the whole record is the same, the external record's year and the two ranks written in it, and how many
external records share that prefix. Account keys are not read."""
import argparse  # 解析命令列參數
import json  # 寫出配對描述
import sys  # 設定匯入路徑與結束碼
from pathlib import Path  # 路徑處理

import numpy as np  # 讀精簡分段檔
import pandas as pd  # 讀分折檔與競賽訓練 CSV

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 讓同資料夾的 ext_fox_ingest 可以匯入
from ext_fox_ingest import SYMS, moves_of, prefix_hash  # noqa: E402  沿用閘門的對稱、解析與雜湊，結果才一致


def main(argv=None):  # 命令列進入點
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 說明取模組說明的第一行
    ap.add_argument("--parts", nargs="+", required=True, help="name=dir")  # 外部資料夾名稱與它的精簡分段檔位置
    ap.add_argument("--prefix", type=int, default=60)  # 與閘門相同的開局手數
    ap.add_argument("--aicup1", default=str(Path.home() / "BK_AICUP_2026-1"))  # AI_CUP_2026-1 儲存庫（訓練資料與分折檔）
    ap.add_argument("--out", required=True)  # 輸出的 JSON 檔
    args = ap.parse_args(argv)  # 解析參數
    ext = {}  # 開局雜湊 -> 共用這個開局的外部棋局
    for spec in args.parts:  # 逐一處理外部資料夾
        name, d = spec.split("=", 1)  # 拆出名稱與路徑
        for file_path in sorted(Path(d).glob("games_*.npz")):  # 這個資料夾的每個分段檔
            with np.load(file_path) as z:  # 讀分段檔
                moves, off, ln, year, black_rank, white_rank, handicap = (z["moves"],  # 只取落子與描述用的欄位，不讀帳號鍵
                    z["off"], z["len"], z["year"], z["br"], z["wr"], z["ha"])  # 起點、手數、年份、雙方段位與讓子
            for i, (o, n) in enumerate(zip(off, ln)):  # 逐局
                if n >= args.prefix:  # 夠長才能比對開局
                    opening_hash = prefix_hash([(int(v) // 512, int(v) % 512) for v in moves[o:o + args.prefix]],  # 開局的對稱不變雜湊
                        args.prefix)  # 雜湊所用的開局手數
                    if opening_hash is not None:  # 開局內沒有虛手
                        ext.setdefault(opening_hash,  # 記下整局落子與描述欄位
                            []).append((name, [(int(v) // 512, int(v) % 512) for v in moves[o:o + n]],  # 資料夾名稱與解碼後的整局落子
                                int(year[i]), int(black_rank[i]), int(white_rank[i]), int(handicap[i])))  # 年份、雙方段位與讓子，結束 append
        print(f"{name}: {len(ext)} distinct prefixes so far", flush=True)  # 回報進度
    folds = pd.read_csv(Path(args.aicup1) / "splits/player_folds.csv",  # 競賽玩家所屬的折
        dtype={"player_id": str}).set_index("player_id")["fold"]  # 玩家編號當字串讀，以它為索引取 fold 欄
    out = []  # 收集每一對的描述
    for file_path in sorted((Path(args.aicup1) / "data/training").glob("train_*.csv")):  # 逐一讀各級別的訓練檔
        c = pd.read_csv(file_path, usecols=["player_id", "sgf_content"], dtype=str)  # 只讀玩家編號與棋譜
        c = c[c.player_id.map(folds).fillna(-1) != 0]  # 排除第 0 折的玩家
        for s in c.sgf_content:  # 逐局
            moves = moves_of(s.encode())  # 解析競賽棋局的落子
            opening_hash = prefix_hash(moves, args.prefix)  # 開局雜湊
            if opening_hash is None or opening_hash not in ext:  # 沒有命中
                continue  # 下一局
            for name, em, year, black_rank, white_rank, handicap in ext[opening_hash]:  # 命中的每一局外部棋局
                best = 0  # 從開頭起最多相同的手數
                for sym in SYMS:  # 逐一試八種對稱，找出使兩份棋譜對齊的那一個
                    t = [(c_, 361 if p == 361 else 19 * sym(p // 19, p % 19)[0] + sym(p // 19, p % 19)[1])  # 外部棋局套用這個對稱
                        for c_, p in em]  # 逐手處理外部棋局 em 的顏色與落點
                    k = 0  # 相同手數的計數
                    while k < min(len(t), len(moves)) and t[k] == moves[k]:  # 從頭比到第一個不同的手
                        k += 1  # 多一手相同
                    best = max(best, k)  # 取各對稱中最長者
                out.append({"competition_file": file_path.name, "competition_moves": len(moves),  # 這一對的描述：檔名、雙方手數、相同手數
                        "external_folder": name, "external_moves": len(em), "moves_equal_from_start": best,  # 外部資料夾、外部手數與從頭相同的手數
                            "whole_record_equal": bool(best == len(moves) == len(em)), "external_year": year,  # 是否整局相同與外部棋譜的年份、段位、讓子
                            "external_ranks_black_white": [black_rank, white_rank], "external_handicap": handicap,  # 外部棋譜的雙方段位與讓子
                            "external_records_with_this_prefix": len(ext[opening_hash])})  # 共用這個開局的外部棋譜數
                print(out[-1], flush=True)  # 立即印出這一對
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")  # 寫出 JSON
    print(f"{len(out)} pair(s); wrote {args.out}")  # 總結


if __name__ == "__main__":  # 直接執行時
    sys.exit(main())  # 以 main 的回傳值結束
