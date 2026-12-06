"""공개 오류 시뮬레이터 프롬프트(scripts/feedback.py)가 나열한 '실제 런타임 오류 문구'가
BFCL 백엔드 소스(func_source_code/*.py)의 오류 문자열과 얼마나 일치하는지 정적으로 센다.
방법: 프롬프트의 '- 라벨: "문구", "문구"' 목록에서 따옴표 안 문구를 뽑고, {자리표시자}를 와일드카드로 바꿔
BFCL 소스 텍스트(따옴표 안 문자열)에서 찾는다. 출력: prompt_audit_results.json
"""
import re, json, os, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
fb = open(os.path.join(ROOT, 'repo/verl_fission_exp/scripts/feedback.py'), encoding='utf-8').read()
sec = fb[fb.index('Common Error Message Patterns by Domain'): fb.index('For Other/Unknown Domains')]
domains = re.split(r'\n\*\*\d\. ', sec)[1:]
src = {}
for f in glob.glob(os.path.join(ROOT, 'repo/bfcl_v4_benchmark/bfcl_eval/eval_checker/multi_turn_eval/func_source_code/*.py')):
    src[os.path.basename(f)] = open(f, encoding='utf-8').read()
alltext = '\n'.join(src.values())
def to_regex(p):
    parts = re.split(r'\{[^}]*\}', p)
    return '.*?'.join(re.escape(x) for x in parts)
rows = []
for d in domains:
    name = d.split(' ')[0]
    pats = re.findall(r'"([^"]+)"', d)
    for p in pats:
        # BFCL 소스에서는 f-string({var})로 쓰이므로 소스 쪽 {..}도 와일드카드로 본다
        rx = to_regex(p)
        hit = None; strict = None
        for fn, t in src.items():
            if re.search(rx, t.replace('\n', ' '), flags=re.S):
                strict = fn
            # 느슨한 기준: 자리표시자를 뺀 앞 25자(12자 이상일 때)가 소스에 있으면 인정
            pre = re.sub(r'\{[^}]*\}', '', p)
            if strict or (len(pre) >= 12 and re.escape(pre[:25]) and pre[:25] in t):
                hit = fn; break
        rows.append({'domain': name, 'pattern': p, 'found_in': hit, 'strict': bool(strict)})
tot = len(rows); found = sum(1 for r in rows if r['found_in']); strict_n = sum(1 for r in rows if r['strict'])
by = {}
for r in rows:
    b = by.setdefault(r['domain'], [0, 0]); b[0] += 1; b[1] += bool(r['found_in'])
res = {'n_patterns': tot, 'found_in_bfcl_source_loose': found, 'found_strict_regex': strict_n, 'by_domain': {k: {'patterns': v[0], 'found': v[1]} for k, v in by.items()},
       'not_found_examples': [r['pattern'] for r in rows if not r['found_in']][:15]}
json.dump(res, open(os.path.join(HERE, 'prompt_audit_results.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
