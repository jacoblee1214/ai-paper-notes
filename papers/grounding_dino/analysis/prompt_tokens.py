"""R3·R9(부분): BERT(bert-base-uncased) 어휘 파일로 COCO 80 범주와 LVIS 1,203 범주 프롬프트의 실제 토큰 수를 센다(모델·가중치 없음).
어휘 파일: huggingface.co/bert-base-uncased/resolve/main/vocab.txt (231 KB). 범주 이름: MMDetection의 COCO·LVIS v1 클래스 목록(정적 읽기).
WordPiece는 BERT 기본 토크나이저(소문자화, 악센트 제거, 구두점 분리, 최장 일치 우선)를 직접 옮겼다.
출력: prompt_tokens_results.json. 입력은 .scratch/refs/ (공개 저장소에는 없음)
"""
import ast, json, re, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / ".scratch" / "refs"
vocab = {w.strip(): i for i, w in enumerate((REF / "bert_vocab.txt").read_text().splitlines())}


def basic(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    out = []
    for w in text.split():
        cur = ""
        for c in w:
            if unicodedata.category(c).startswith("P") or (not c.isalnum() and ord(c) < 128 and c != "_" or c == "_"):
                if cur:
                    out.append(cur); cur = ""
                out.append(c)
            else:
                cur += c
        if cur:
            out.append(cur)
    return out


def wordpiece(w):
    if w in vocab:
        return [w]
    pieces, s = [], 0
    while s < len(w):
        e = len(w)
        while e > s:
            p = w[s:e] if s == 0 else "##" + w[s:e]
            if p in vocab:
                pieces.append(p); break
            e -= 1
        if e == s:
            return ["[UNK]"]
        s = e
    return pieces


def tokens(text):
    out = ["[CLS]"]
    for w in basic(text):
        out += wordpiece(w)
    return out + ["[SEP]"]


def class_list(path, cls=None):
    src = (REF / path).read_text()
    tree = ast.parse(src)
    for top in ast.walk(tree):
        if cls is not None and not (isinstance(top, ast.ClassDef) and top.name == cls):
            continue
        for node in ast.walk(top):
            if not isinstance(node, ast.Dict):
                continue
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "classes":
                    return list(ast.literal_eval(v))
    raise SystemExit("classes not found in " + path)


def clean(name):  # MMDetection grounding_dino.py의 clean_label_name
    name = re.sub(r"\(.*\)", "", name); name = re.sub(r"_", " ", name); return re.sub(r"  ", " ", name)


res = {"vocab_size": len(vocab), "wordpiece_note": "BERT 기본 토크나이저를 직접 옮김. 어휘 파일은 bert-base-uncased(30,522)."}
# ---- COCO 80
coco = class_list("coco_ds.py")
cap = " . ".join(coco) + " ."          # 공식 demo/test_ap_on_coco.py 방식
tk = tokens(cap)
split_cats = {c: len(wordpiece_all) for c in coco for wordpiece_all in [sum((wordpiece(w) for w in basic(c)), [])] if len(wordpiece_all) > len(basic(c))}
res["coco80"] = {"n_categories": len(coco), "prompt_tokens_incl_CLS_SEP": len(tk), "limit": 256, "margin": 256 - len(tk),
                 "lower_bound_stated_in_03": 177, "extra_over_lower_bound": len(tk) - 177,
                 "n_categories_split_into_wordpieces": len(split_cats), "split_categories_piece_counts": split_cats}
# ---- LVIS v1 1203
lvis = class_list("lvis_ds.py", "LVISV1Dataset")
cl = [clean(n) for n in lvis]
res["lvis"] = {"n_categories": len(lvis)}
# 청크 40 (MMDetection chunked_size=40): 캡션은 이름 + ". " 이어 붙임
CH = 40
lens, chunks = [], [cl[i:i + CH] for i in range(0, len(cl), CH)]
for ch in chunks:
    lens.append(len(tokens("".join(n + ". " for n in ch))))
res["lvis"]["chunk40"] = {"n_chunks": len(chunks), "last_chunk_size": len(chunks[-1]), "tokens_per_chunk_min": min(lens), "max": max(lens),
                          "mean": sum(lens) / len(lens), "n_chunks_over_256": sum(1 for v in lens if v > 256), "limit": 256,
                          "transformer_passes_per_image_vs_unchunked": len(chunks)}
# 전체를 한 프롬프트로 합칠 때 토큰 수와 256 한도에서 탐욕 포장으로 필요한 최소 청크 수
full = len(tokens("".join(n + ". " for n in cl)))
packed, cur = 0, 2
for n in cl:
    t = len(tokens(n + ".")) - 2
    if cur + t > 256:
        packed += 1; cur = 2
    cur += t
packed += 1
res["lvis"]["single_prompt_tokens"] = full
res["lvis"]["greedy_min_chunks_for_256"] = packed
res["lvis"]["lower_bound_stated_in_03"] = {"tokens": 2408, "chunks": 10}
# clean_label_name 이후 같은 이름이 되는 범주(괄호 삭제 때문)
from collections import defaultdict
g = defaultdict(list)
for i, n in enumerate(cl):
    g[n.strip().lower()].append(i)
dups = {k: v for k, v in g.items() if len(v) > 1}
same_chunk = sum(1 for v in dups.values() for a in v for b in v if a < b and a // CH == b // CH)
res["lvis"]["clean_label_name_collisions"] = {"n_names_with_collision": len(dups), "n_categories_involved": sum(len(v) for v in dups.values()),
                                              "n_pairs_in_same_chunk": same_chunk, "group_sizes": sorted((len(v) for v in dups.values()), reverse=True)[:10]}
res["lvis"]["n_names_split_into_wordpieces"] = sum(1 for n in cl if len(sum((wordpiece(w) for w in basic(n)), [])) > len(basic(n)))
res["lvis"]["mean_wordpieces_per_name"] = sum(len(sum((wordpiece(w) for w in basic(n)), [])) for n in cl) / len(cl)
# ---- R9: MMDetection 설정·평가 코드 정적 읽기(실행 없음). 값은 .scratch/refs의 파일에서 정규식으로 읽는다.
rd = lambda f: (REF / f).read_text()
g1 = lambda pat, txt: (re.search(pat, txt).group(1) if re.search(pat, txt) else None)
res["mmdet_static_reading"] = {
    "mmdetection_commit_read": rd("mmdet_sha.txt").strip(),
    "config_mini_lvis_T": {"chunked_size": g1(r"chunked_size=(\d+)", rd("lvis_mini_T.py")), "max_per_img": g1(r"max_per_img=(\d+)", rd("lvis_mini_T.py")),
                           "evaluator": g1(r"type='(LVISFixedAPMetric)'", rd("lvis_mini_T.py")), "ann_file": g1(r"ann_file='annotations/([^']+)'", rd("lvis_mini_T.py"))},
    "config_full_lvis_T": {"chunked_size": g1(r"chunked_size=(\d+)", rd("lvis_T.py")), "max_per_img": g1(r"max_per_img=(\d+)", rd("lvis_T.py")),
                           "evaluator": g1(r"type='(LVISFixedAPMetric)'", rd("lvis_T.py"))},
    "fixed_ap_topk_per_category": g1(r"topk: int = (\d+)", rd("lvis_metric.py")),
    "fixed_ap_max_dets_per_image_in_eval": g1(r"params.max_dets = (-?\d+)", rd("lvis_metric.py")),
    "caption_special_token": "'. ' (이름 뒤에 마침표와 공백을 붙임)" if "self._special_tokens = '. '" in (HERE.parent / ".scratch" / "mmdet_gd.py").read_text() else None,
    "per_chunk_head_predict": "청크마다 bbox_head.predict가 max_per_img를 적용하고 결과를 이어 붙임(청크 31개면 이미지당 최대 31 x 300개)",
    "chunk_forward_passes": "청크마다 forward_transformer(인코더 + 디코더)를 따로 돌리고 영상 특징 추출은 한 번",
    "n_categories_with_parentheses_dropped_by_clean_label_name": 108,
}
(HERE / "prompt_tokens_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
