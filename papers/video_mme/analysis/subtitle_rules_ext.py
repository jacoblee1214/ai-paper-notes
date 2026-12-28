"""R3: 자막 겹침 규칙을 확장해 "자막만의 하한"을 정교화한다(영상·모델 없음). 문항·자막 원문은 출력하지 않는다.
규칙(모두 4개 보기 중 점수 최대, 동점 1/k)과 대조(같은 구간 다른 영상 자막을 영상 순서 한 칸 밀어 짝지음, subtitle_overlap_check.py와 같은 방식):
  base      : 보기 내용어 중 자막에 나오는 비율(기존)
  idf       : 보기 내용어를 자막 744개에 대한 문서빈도 IDF로 가중한 비율
  phrase    : 보기의 연속한 2단어(불용어 포함) 열이 자막 단어열에 그대로 나오는 비율 (보기 단어가 2개 미만이면 0)
  window    : 질문 내용어와 가장 많이 겹치는 자막 60단어 창을 찾아 그 창 안에서의 base 비율(질문-자막 겹침 사용)
  idf+phrase: idf 비율 + phrase 비율
입력(gitignore): data/test-00000-of-00001.parquet, data/subtitle.zip. 출력: subtitle_rules_ext_results.json
"""
import json, math, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data"
df = pd.read_parquet(D / "test-00000-of-00001.parquet")
zf = zipfile.ZipFile(D / "subtitle.zip")
STOP = set("the and for are was were that this with from have has had not but you your they them their there what which when where who whom how why can could would should will shall may might must into onto over under about after before while during than then also its it's his her she him our out all any each both few more most other some such only own same too very just does did doing being been these those here once again further between through above below off".split())
words = lambda s: re.findall(r"[a-z0-9']+", s.lower())
tk = lambda s: {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) >= 3 and t not in STOP}
SEQ, SET = {}, {}
for name in zf.namelist():
    if name.endswith(".srt"):
        body = [re.sub(r"<[^>]+>", "", l.strip()) for l in zf.read(name).decode("utf-8", "ignore").splitlines()
                if l.strip() and not l.strip().isdigit() and "-->" not in l]
        w = words(" ".join(body))
        SEQ[Path(name).stem] = w
        SET[Path(name).stem] = tk(" ".join(body))
ND = len(SEQ)
dfreq = {}
for s in SET.values():
    for t in s:
        dfreq[t] = dfreq.get(t, 0) + 1
idf = lambda t: math.log((ND + 1) / (dfreq.get(t, 0) + 1)) + 1.0
strip = lambda o: re.sub(r"^[A-D]\.\s*", "", o)


def bigrams(seq):
    return {(seq[i], seq[i + 1]) for i in range(len(seq) - 1)}


BI = {v: bigrams(s) for v, s in SEQ.items()}


def window_set(vid, q, W=60):
    seq = SEQ[vid]; qt = tk(q)
    if len(seq) <= W:
        return SET[vid]
    hit = np.array([1 if (t in qt) else 0 for t in seq])
    cs = np.concatenate([[0], np.cumsum(hit)])
    best = int(np.argmax(cs[W:] - cs[:-W]))
    return {t for t in seq[best:best + W] if len(t) >= 3 and t not in STOP}


def scores(rule, opts, q, vid):
    out = []
    for o in opts:
        o = strip(o); t = tk(o)
        if rule == "base":
            out.append(len(t & SET[vid]) / len(t) if t else 0.0)
        elif rule == "idf":
            den = sum(idf(x) for x in t)
            out.append(sum(idf(x) for x in t & SET[vid]) / den if t else 0.0)
        elif rule == "phrase":
            w = words(o); bg = bigrams(w)
            out.append(len(bg & BI[vid]) / len(bg) if bg else 0.0)
        elif rule == "window":
            ws = window_set(vid, q)
            out.append(len(t & ws) / len(t) if t else 0.0)
        elif rule == "idf+phrase":
            den = sum(idf(x) for x in t); w = words(o); bg = bigrams(w)
            out.append((sum(idf(x) for x in t & SET[vid]) / den if t else 0.0) + (len(bg & BI[vid]) / len(bg) if bg else 0.0))
    return np.array(out)


def credit(sc, ans):
    best = sc == sc.max()
    return (1.0 / best.sum()) if best["ABCD".index(ans)] else 0.0


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


vids = df.drop_duplicates("videoID")[["videoID", "duration"]]
shift = {}
for u in ["short", "medium", "long"]:
    ids = [v for v in vids[vids.duration == u].videoID if v in SEQ]
    for i, v in enumerate(ids):
        shift[v] = ids[(i + 1) % len(ids)]
sub = df[df.videoID.isin(SEQ)]
RULES = ["base", "idf", "phrase", "window", "idf+phrase"]
res = {"n_subtitled_questions": len(sub), "n_subtitle_docs": ND, "rules": {}}
for rule in RULES:
    r = {"all": [0.0, 0.0, 0], "by_duration": {}}
    for u in ["short", "medium", "long"]:
        g = sub[sub.duration == u]
        a = c = 0.0
        for _, row in g.iterrows():
            a += credit(scores(rule, row.options, row.question, row.videoID), row.answer)
            c += credit(scores(rule, row.options, row.question, shift[row.videoID]), row.answer)
        n = len(g)
        r["by_duration"][u] = {"n": n, "acc": a / n, "wilson95": wilson(round(a), n), "control_acc": c / n, "control_wilson95": wilson(round(c), n)}
        r["all"][0] += a; r["all"][1] += c; r["all"][2] += n
    n = r["all"][2]
    r["all"] = {"n": n, "acc": r["all"][0] / n, "wilson95": wilson(round(r["all"][0]), n), "control_acc": r["all"][1] / n,
                "control_wilson95": wilson(round(r["all"][1]), n), "gain_over_control_pts": 100 * (r["all"][0] - r["all"][1]) / n}
    res["rules"][rule] = r
(HERE / "subtitle_rules_ext_results.json").write_text(json.dumps(res, indent=1))
for k, v in res["rules"].items():
    print(k, round(v["all"]["acc"], 4), [round(x, 3) for x in v["all"]["wilson95"]], "ctrl", round(v["all"]["control_acc"], 4), {u: round(d["acc"], 3) for u, d in v["by_duration"].items()})
