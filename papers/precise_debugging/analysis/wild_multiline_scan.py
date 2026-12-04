"""D1 점검: 다중 줄 정답 블록(Wild)에서 공식 코드의 신용이 논문 부록 C 알고리즘 2와 다를 수 있는 문항 수를 센다.
공식 코드는 부분 편집 검사를 크기 1..tolerance(초기값 min(eps*n, 여분 줄))까지만 하고 신용 = 정답 줄 수 + tau*라서, 정답 블록이 2줄 이상이면
필수 편집이 정답 줄 수보다 작아도 신용이 정답 줄 수 아래로 내려가지 않는다. 논문은 min(필수 편집 수, |E|+eps)다.
여기서는 (a) 2단계 성공 블록 중 정답 줄 수 >= 2인 블록, (b) 그 중 예측이 정답보다 긴 블록(여분 줄이 있어 차이가 날 수 있는 경우)의 수를 센다.
실행: python3 -I analysis/wild_multiline_scan.py"""
import json, glob, os, re
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = {}
for f in sorted(glob.glob(os.path.join(ROOT, "data/results/*/eval_results/*pdb_multi*_scores.json"))):
    model = os.path.basename(f).split("_on_")[0]
    bench = f.split(os.sep)[-3]
    d = json.load(open(f))["Symbolic block scores"]
    n_items = n_blocks = n_multi = n_multi_extra = n_gt_multi_em = 0
    for tid, sc in d.items():
        if "matched_blocks" not in sc:
            continue
        n_items += 1
        for bid, m in sc["matched_blocks"].items():
            if "pred_block" in m and m.get("success"):
                n_blocks += 1
                gl = sum(len(g["diff"]) for g in m["gt_blocks"])
                if gl >= 2:
                    n_multi += 1
                    if len(m["pred_block"]["diff"]) > gl:
                        n_multi_extra += 1
    out[f"{model}|{bench}"] = [n_items, n_blocks, n_multi, n_multi_extra]
tot = [sum(v[i] for v in out.values()) for i in range(4)]
print("items, pass2-success blocks, gt>=2 lines, of which pred longer:", tot)
json.dump({"per_file": out, "total": tot}, open(os.path.join(ROOT, "analysis/wild_multiline_results.json"), "w"), indent=1)
