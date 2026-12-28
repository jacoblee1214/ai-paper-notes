"""R7: 공식 학습 스크립트와 논문 표 3·§4 서술의 정적 대조, 평가 반복 수, 작은 모델 설정, Sintel 미세조정 데이터 혼합 비율의 환산. 실행·학습 없음.

읽는 파일(공식 clone `repo/code/`, gitignore): train_standard.sh, train_mixed.sh, train.py(인자 기본값), evaluate.py(기본 반복 수), core/raft.py(작은 모델), core/datasets.py(Sintel 단계 혼합).
논문 값(표 3, 부록 C와 §4 Implementation Details)은 paper.txt에서 옮겨 아래에 적었다: 2080Ti 2장, 단계별 GPU당 배치 6/3/3/3.
혼합 비율 환산에 쓴 데이터셋 크기는 **이 맥에서 데이터를 확인하지 않고** 쌍 계산 규칙(코드의 len(flows) - 1)과 알려진 프레임 수에서 가정한 값이다:
  Sintel 패스당 프레임 1,064(시퀀스 23) -> 쌍 1,041, KITTI-2015 학습 200쌍, HD1K 프레임 1,083(시퀀스 36) -> 쌍 1,047,
  FlyingThings3D TRAIN 시퀀스 2,239개 x 10프레임 -> 방향당 쌍 20,151, into_future와 into_past를 모두 쓰므로 40,302쌍(clean 패스만).
FlyingChairs 학습 쌍은 repo의 chairs_split.txt에서 셌다(22,232).
실행: python r7_train_scripts_static.py -> r7_train_scripts_static_results.json
"""
import ast
import json
import re
import shlex
from pathlib import Path

HERE = Path(__file__).parent
CODE = HERE.parent / "repo" / "code"
OUT = HERE / "r7_train_scripts_static_results.json"

PAPER = {  # 표 3, GPU 2장 가정(§4: two 2080Ti). lr, wdecay, crop은 표 그대로
    "chairs": dict(lr=4e-4, batch_total=12, wdecay=1e-4, crop=(368, 496), steps=100_000, gamma=0.8),
    "things": dict(lr=1.2e-4, batch_total=6, wdecay=1e-4, crop=(400, 720), steps=100_000, gamma=0.8),
    "sintel": dict(lr=1.2e-4, batch_total=6, wdecay=1e-5, crop=(368, 768), steps=100_000, gamma=0.8),
    "kitti": dict(lr=1e-4, batch_total=6, wdecay=1e-5, crop=(288, 960), steps=50_000, gamma=0.8),
}
PAPER_GAMMA_NOTE = "논문은 표 3에 γ를 적지 않고 식 7의 γ = 0.8(§3.4)만 적음"


def parse_script(path):
    out = {}
    for line in path.read_text().splitlines():
        if "train.py" not in line:
            continue
        a = shlex.split(line)
        d = {}
        i = 0
        while i < len(a):
            if a[i].startswith("--"):
                k = a[i][2:]
                if "=" in k:
                    k, v = k.split("=", 1)
                    d[k] = v
                    i += 1
                    continue
                vals = []
                i += 1
                while i < len(a) and not a[i].startswith("--"):
                    vals.append(a[i])
                    i += 1
                d[k] = vals if len(vals) != 1 else vals[0]
                if not vals:
                    d[k] = True
            else:
                i += 1
        out[d["stage"]] = d
    return out


def norm(d, mixed):
    return dict(lr=float(d["lr"]), batch_total=int(d["batch_size"]), wdecay=float(d["wdecay"]), crop=tuple(int(x) for x in d["image_size"]),
                steps=int(d["num_steps"]), gamma=float(d.get("gamma", 0.8)), gpus=len(d["gpus"]) if isinstance(d["gpus"], list) else 1,
                mixed_precision=bool(d.get("mixed_precision", False)))


res = {"paper_gamma_note": PAPER_GAMMA_NOTE, "paper_table3": {k: {**v, "crop": list(v["crop"])} for k, v in PAPER.items()}, "scripts": {}, "diff_vs_paper": {}}
for name in ("train_standard.sh", "train_mixed.sh"):
    s = parse_script(CODE / name)
    res["scripts"][name] = {k: {**norm(v, name == "train_mixed.sh"), "crop": list(norm(v, False)["crop"])} for k, v in s.items()}
    diffs = {}
    for stage, p in PAPER.items():
        n = norm(s[stage], False)
        diffs[stage] = {k: dict(paper=(list(p[k]) if k == "crop" else p[k]), script=(list(n[k]) if k == "crop" else n[k])) for k in p if n[k] != p[k]}
    res["diff_vs_paper"][name] = diffs

# 기본값과 평가 반복 수
tree = ast.parse((CODE / "evaluate.py").read_text())
res["evaluate_default_iters"] = {n.name: next(d.value for a, d in zip(reversed(n.args.args), reversed(n.args.defaults)) if a.arg == "iters")
                                 for n in tree.body if isinstance(n, ast.FunctionDef) and "iters" in [a.arg for a in n.args.args]}
res["train_py_defaults"] = {k: v for k, v in re.findall(r"add_argument\('--(clip|gamma|wdecay|epsilon|iters|lr)', type=\w+, default=([\d.e-]+)", (CODE / "train.py").read_text())}
t = (CODE / "train.py").read_text()
res["train_py_uses"] = {"AdamW": "optim.AdamW(" in t, "OneCycleLR": "OneCycleLR" in t, "clip_grad_norm_ (노름 클리핑, 값 클리핑 아님)": "clip_grad_norm_" in t,
                        "clip_grad_value_": "clip_grad_value_" in t}
r = (CODE / "core" / "raft.py").read_text()
res["small_model"] = dict(zip(("hidden", "context", "levels", "radius"), [int(x) for x in re.search(
    r"if args\.small:\s*self\.hidden_dim = hdim = (\d+)\s*self\.context_dim = cdim = (\d+)\s*args\.corr_levels = (\d+)\s*args\.corr_radius = (\d+)", r).groups()]))
res["large_model_radius"] = int(re.search(r"else:\s*self\.hidden_dim = hdim = 128\s*self\.context_dim = cdim = 128\s*args\.corr_levels = 4\s*args\.corr_radius = (\d+)", r).group(1))

# Sintel 단계 혼합
ds = (CODE / "core" / "datasets.py").read_text()
mix = re.search(r"if TRAIN_DS == 'C\+T\+K\+S\+H':.*?train_dataset = ([^\n]+)", ds, re.S).group(1)
res["sintel_stage_mix_expression"] = mix.strip()
w = {k: int(v) for v, k in re.findall(r"(\d+)\*(\w+)", mix)}
w["things"] = 1
res["sintel_stage_weights"] = w
chairs = sum(1 for l in (CODE / "chairs_split.txt").read_text().split() if l == "1")
res["flyingchairs_train_pairs_from_split_file"] = chairs
sizes = {"sintel_clean": 1041, "sintel_final": 1041, "kitti": 200, "hd1k": 1047, "things": 40302}
cnt = {k: w[k] * sizes[k] for k in sizes}
tot = sum(cnt.values())
res["assumed_dataset_sizes"] = sizes
res["mix_shares_from_code"] = {"S": (cnt["sintel_clean"] + cnt["sintel_final"]) / tot, "T": cnt["things"] / tot, "K": cnt["kitti"] / tot, "H": cnt["hd1k"] / tot}
res["paper_mix_shares"] = {"S": 0.71, "T": 0.135, "K": 0.135, "H": 0.02}
# 논문 비율이 함의하는 데이터셋 크기(S와 K는 알려진 값을 고정하고 T와 H를 풀어 본다)
S_, K_ = cnt["sintel_clean"] + cnt["sintel_final"], cnt["kitti"]
res["implied_by_paper_shares"] = {"total_from_K_share": K_ / 0.135, "T_count_from_T_share": 0.135 * K_ / 0.135, "H_count_pairs_from_H_share": 0.02 * K_ / 0.135 / w["hd1k"],
                                  "S_share_given_K_share": S_ / (K_ / 0.135)}
# 큰 요약: 표 3은 같은 'Sintel 단계'를 S+T+K+H로 적고 코드는 'C+T+K/S' 변형도 갖는다
res["sintel_stage_variants_in_code"] = re.findall(r"if TRAIN_DS == '([^']+)'|elif TRAIN_DS == '([^']+)'", ds)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ("diff_vs_paper", "evaluate_default_iters", "small_model", "large_model_radius", "sintel_stage_weights", "flyingchairs_train_pairs_from_split_file", "mix_shares_from_code", "implied_by_paper_shares", "train_py_uses")}, indent=1, ensure_ascii=False))
