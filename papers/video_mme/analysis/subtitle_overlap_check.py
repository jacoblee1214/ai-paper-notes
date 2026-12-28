"""자막 단어와의 겹침만으로 정답 보기를 고르는 규칙의 정확도(영상·모델 없음).
각 문항에서 보기의 내용어(길이 3 이상, 불용어 제외) 중 자막에 나오는 비율이 가장 큰 보기를 고른다(동점은 1/k).
대조: 같은 구간의 다른 영상 자막(영상 순서를 1칸 밀어 짝지음, 결정적)을 쓴 같은 규칙.
실행: OMP_NUM_THREADS=1 python3 analysis/subtitle_overlap_check.py    입력(gitignore): data/test-00000-of-00001.parquet, data/subtitle.zip
출력: analysis/subtitle_overlap_results.json (집계만, 문항·자막 원문 없음)"""
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data"
df = pd.read_parquet(D / "test-00000-of-00001.parquet")
zf = zipfile.ZipFile(D / "subtitle.zip")
STOP = set("the and for are was were that this with from have has had not but you your they them their there what which when where who whom how why can could would should will shall may might must into onto over under about after before while during than then also its it's his her she him our out all any each both few more most other some such only own same too very just does did doing being been these those here once again further between through above below off".split())


def toks(s):
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) >= 3 and t not in STOP}


SUB = {}
for name in zf.namelist():
    if name.endswith(".srt"):
        body = []
        for line in zf.read(name).decode("utf-8", "ignore").splitlines():
            line = line.strip()
            if line and not line.isdigit() and "-->" not in line:
                body.append(re.sub(r"<[^>]+>", "", line))
        SUB[Path(name).stem] = toks(" ".join(body))


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def pick_credit(opts, ans, subset):
    sc = []
    for o in opts:
        t = toks(re.sub(r"^[A-D]\.\s*", "", o))
        sc.append(len(t & subset) / len(t) if t else 0.0)
    sc = np.array(sc)
    best = sc == sc.max()
    return (1.0 / best.sum()) if best["ABCD".index(ans)] else 0.0, bool(sc.max() == 0)


res = {}
vids = df.drop_duplicates("videoID")[["videoID", "duration"]]
shift = {}
for u in ["short", "medium", "long"]:
    ids = [v for v in vids[vids.duration == u].videoID if v in SUB]
    for i, v in enumerate(ids):
        shift[v] = ids[(i + 1) % len(ids)]
tot = {"real": [0.0, 0], "ctrl": [0.0, 0]}
for u in ["short", "medium", "long"]:
    g = df[(df.duration == u) & df.videoID.isin(SUB)]
    r = c = 0.0
    zero = 0
    for _, row in g.iterrows():
        a, z0 = pick_credit(row.options, row.answer, SUB[row.videoID])
        b, _ = pick_credit(row.options, row.answer, SUB[shift[row.videoID]])
        r += a
        c += b
        zero += z0
    n = len(g)
    res[u] = {"n_questions_with_subtitle_file": n, "overlap_rule_acc": r / n, "wilson95": wilson(round(r), n),
              "control_other_video_subtitle_acc": c / n, "control_wilson95": wilson(round(c), n),
              "share_questions_no_option_word_in_subtitle": zero / n}
    tot["real"][0] += r
    tot["real"][1] += n
    tot["ctrl"][0] += c
    tot["ctrl"][1] += n
res["all_subtitled"] = {"n": tot["real"][1], "overlap_rule_acc": tot["real"][0] / tot["real"][1], "wilson95": wilson(round(tot["real"][0]), tot["real"][1]),
                        "control_acc": tot["ctrl"][0] / tot["ctrl"][1], "control_wilson95": wilson(round(tot["ctrl"][0]), tot["ctrl"][1])}
(HERE / "subtitle_overlap_results.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
