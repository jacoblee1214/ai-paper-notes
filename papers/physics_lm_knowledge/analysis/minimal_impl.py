"""Physics of Language Models 3.1 (arXiv:2309.14316) 최소 구현: 데이터·증강·QA 분할·탐침 위치, 순전파만.

학습은 하지 않는다. 무작위 초기화한 작은 트랜스포머의 순전파 은닉 상태 위에서 P-probing(속성 직전 위치)과
Q-probing(이름만 넣은 입력의 마지막 위치)의 입력 위치와 표적을 정의하고 성질을 확인한다.
논문 규모(100k명, 어휘 약 5만)가 아니라 어휘 풀을 줄인 합성 데이터이며, 템플릿은 속성당 6개(논문 약 50개)다.
실행: python -m pytest analysis/test_minimal_impl.py -q   (CPU, 수 초)
"""
from __future__ import annotations

import itertools
import math
import random
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTRS = ("birth_date", "birth_city", "university", "major", "company", "company_city")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

# 논문 부록 A.1의 풀 크기 (산술 검산용)
PAPER_POOLS = dict(first=400, middle=400, last=1000, years=200, months=12, days=28, cities=200,
                   univ=300, majors=100, companies=263, nyc_companies=36)
# 테스트용 축소 풀 (이름 풀은 n명이 유일한 이름을 가질 만큼만 크게)
SMALL_POOLS = dict(first=20, middle=20, last=40, years=200, months=12, days=28, cities=40,
                   univ=30, majors=20, companies=26, nyc_companies=4)

# 속성별 템플릿 6개. {S}는 주어(이름·대명사), {v}는 값. 동사가 모두 과거형이라 he/she/they 일치 문제가 없다.
TEMPLATES = {
    "birth_date": ["{S} came into this world on {v}.", "{S} celebrated the first birthday on {v}.",
                   "{S} arrived in this world on {v}.", "{S} drew the first breath on {v}.",
                   "{S} entered life on {v}.", "{S} opened the eyes for the first time on {v}."],
    "birth_city": ["{S} spent the early years in {v}.", "{S} grew up in {v}.", "{S} originated from {v}.",
                   "{S} had the childhood home in {v}.", "{S} owed the roots to {v}.",
                   "{S} was raised in {v}."],
    "university": ["{S} studied at {v}.", "{S} received mentorship from the faculty at {v}.",
                   "{S} attended the courses at {v}.", "{S} graduated from {v}.",
                   "{S} pursued advanced coursework at {v}.", "{S} trained at {v}."],
    "major": ["{S} completed the education with a focus on {v}.", "{S} dedicated the studies to {v}.",
              "{S} specialized in {v}.", "{S} explored the theory of {v}.",
              "{S} developed a strong foundation in {v}.", "{S} majored in {v}."],
    "company": ["{S} held a professional role at {v}.", "{S} contributed the expertise to {v}.",
                "{S} developed the career at {v}.", "{S} found a job at {v}.",
                "{S} joined the team at {v}.", "{S} worked for {v}."],
    "company_city": ["{S} was employed in {v}.", "{S} gained work experience in {v}.",
                     "{S} acquired industry knowledge while working in {v}.", "{S} worked in the office in {v}.",
                     "{S} was involved in the industry of {v}.", "{S} commuted every day to {v}."],
}
QUESTIONS = {
    "birth_date": "What is the birth date of {n}?", "birth_city": "What is the birth city of {n}?",
    "university": "Which university did {n} study?", "major": "What major did {n} study?",
    "company": "Which company did {n} work for?", "company_city": "Where did {n} work?",
}
PRONOUN = {"he": "He", "she": "She", "they": "They"}


def tok(s: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", s)


# ---- 사람과 속성 -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Person:
    pid: int
    first: str
    middle: str
    last: str
    pronoun: str
    values: tuple  # ATTRS 순서의 값 문자열

    @property
    def name(self) -> str:
        return f"{self.first} {self.middle} {self.last}"

    def value(self, attr: str) -> str:
        return self.values[ATTRS.index(attr)]


def company_city_of(company_idx: int, pools: dict) -> str:
    """회사 → 본사 도시는 결정적 함수다. 앞쪽 nyc_companies개가 New York, NY, 나머지는 서로 다른 도시."""
    if company_idx < pools["nyc_companies"]:
        return "New York, NY"
    return f"Hq{company_idx} City, S{company_idx % 50}"


def make_people(n: int, seed: int = 0, pools: dict | None = None) -> list[Person]:
    """속성을 독립 균등으로 뽑고 전체 이름이 유일하도록 기각 표집한다(논문 A.1)."""
    p = pools or SMALL_POOLS
    cap = p["first"] * p["middle"] * p["last"]
    if n > cap:
        raise ValueError("이름 조합이 부족하다")
    rng = random.Random(seed)
    seen, people = set(), []
    while len(people) < n:
        f, m, l = rng.randrange(p["first"]), rng.randrange(p["middle"]), rng.randrange(p["last"])
        if (f, m, l) in seen:
            continue
        seen.add((f, m, l))
        date = f"{MONTHS[rng.randrange(p['months'])]} {rng.randrange(1, p['days'] + 1)}, {1900 + rng.randrange(p['years'])}"
        comp = rng.randrange(p["companies"])
        vals = (date, f"City{rng.randrange(p['cities'])}, S{rng.randrange(50)}", f"University{rng.randrange(p['univ'])}",
                f"Major{rng.randrange(p['majors'])}", f"Company{comp}", company_city_of(comp, p))
        people.append(Person(len(people), f"Fn{f}", f"Mn{m}", f"Ln{l}", rng.choice(["he", "she", "they"]), vals))
    return people


# ---- 전기(bio)와 지식 증강 ---------------------------------------------------------------------


@dataclass(frozen=True)
class Bio:
    pid: int
    tokens: tuple          # 단어 단위 토큰
    spans: tuple           # (attr, start, end) 문장 순서대로, end 미포함
    order: tuple           # 문장 순서의 속성 이름


@dataclass(frozen=True)
class AugConfig:
    multiplicity: int = 1  # multiM: 템플릿을 다시 뽑은 전기 M개
    permute: int = 0       # M=1이면 같은 문장을 섞은 전기 P개(permuteP), M>1이면 각 전기를 한 번 섞음(0이면 안 섞음)
    fullname: bool = False  # 대명사를 전체 이름으로


def parse_config(s: str) -> AugConfig:
    """'single', 'multi5+permute+fullname', 'single+permute2' 같은 논문 표 행 이름을 읽는다."""
    parts = [x.strip() for x in s.replace("bioS", "").replace("bioR", "").split("+")]
    m, perm, full = 1, 0, False
    for x in parts:
        if x == "single":
            m = 1
        elif x.startswith("multi"):
            m = int(x[5:])
        elif x.startswith("permute"):
            perm = int(x[7:] or 1)
        elif x == "fullname":
            full = True
        else:
            raise ValueError(x)
    return AugConfig(m, perm, full)


def render(person: Person, template_idx: dict, order: tuple, fullname: bool) -> Bio:
    """문장 순서(order)대로 전기를 만든다. 이름은 첫 문장에만, fullname이면 모든 문장에 쓴다."""
    toks, spans = [], []
    for k, attr in enumerate(order):
        pre, post = TEMPLATES[attr][template_idx[attr]].split("{v}")
        subj = person.name if (k == 0 or fullname) else PRONOUN[person.pronoun]
        toks += tok(pre.replace("{S}", subj))
        start = len(toks)
        toks += tok(person.value(attr))
        spans.append((attr, start, len(toks)))
        toks += tok(post)
    return Bio(person.pid, tuple(toks), tuple(spans), tuple(order))


def build_bios(people: list[Person], cfg: AugConfig, seed: int = 0) -> list[Bio]:
    """사람마다 전기 항목을 만든다. 개수는 M(permute>0이고 M=1이면 P)."""
    out = []
    for p in people:
        rng = random.Random(f"{seed}-{p.pid}")
        n_t = len(TEMPLATES[ATTRS[0]])
        if cfg.multiplicity > n_t:
            raise ValueError("템플릿보다 많은 다중성은 지원하지 않는다")
        picks = {a: rng.sample(range(n_t), cfg.multiplicity) for a in ATTRS}  # 속성별로 서로 다른 템플릿 M개
        if cfg.multiplicity == 1:
            n_entries = max(cfg.permute, 1)
            for _ in range(n_entries):
                order = tuple(rng.sample(ATTRS, 6)) if cfg.permute else ATTRS
                out.append(render(p, {a: picks[a][0] for a in ATTRS}, order, cfg.fullname))
        else:
            for j in range(cfg.multiplicity):
                order = tuple(rng.sample(ATTRS, 6)) if cfg.permute else ATTRS
                out.append(render(p, {a: picks[a][j] for a in ATTRS}, order, cfg.fullname))
    return out


def bio_values(bio: Bio) -> dict:
    """전기 토큰에서 속성 값 토큰열을 되읽는다(증강 뒤에도 같은 속성 집합인지 검사하는 데 쓴다)."""
    return {a: bio.tokens[s:e] for a, s, e in bio.spans}


def sentence_multiset(bio: Bio) -> list:
    """주어를 지운 문장 목록(정렬). 순서만 바꾼 전기끼리 같다."""
    sents, cur = [], []
    for t in bio.tokens:
        cur.append(t)
        if t == ".":
            sents.append(cur)
            cur = []
    return sorted(tuple(s[1:] if not s[0].startswith(("Fn",)) else s[3:]) for s in sents)


# ---- QA와 분할 -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class QA:
    pid: int
    attr: str
    question: tuple
    answer: tuple

    @property
    def tokens(self) -> tuple:
        return self.question + ("Answer", ":") + self.answer

    @property
    def answer_span(self) -> tuple:
        s = len(self.question) + 2
        return (s, s + len(self.answer))


def qa_items(person: Person) -> list[QA]:
    return [QA(person.pid, a, tuple(tok(QUESTIONS[a].format(n=person.name))), tuple(tok(person.value(a))))
            for a in ATTRS]


def split_people(people: list[Person], seed: int = 0, frac: float = 0.5):
    """P_train(QA 미세조정에 쓰는 사람)과 P_test(평가만 하는 사람)로 겹치지 않게 나눈다."""
    ids = [p.pid for p in people]
    random.Random(seed).shuffle(ids)
    k = int(round(len(ids) * frac))
    return sorted(ids[:k]), sorted(ids[k:])


def mixed_schedule(n_seq: int, qa_ratio: float) -> list[bool]:
    """혼합 학습에서 i번째 512토큰 시퀀스가 QA인지(QAr 비율을 결정적으로 배분). 논문 부록 C의 QAr."""
    return [math.floor((i + 1) * qa_ratio) > math.floor(i * qa_ratio) for i in range(n_seq)]


def pack(entries: list[tuple], seq_len: int, eos: str = "<eos>") -> list[list[str]]:
    """항목을 <eos>로 이어 붙여 seq_len 토큰 시퀀스로 자른다(마지막 조각은 버림)."""
    flat = []
    for e in entries:
        flat += list(e) + [eos]
    return [flat[i:i + seq_len] for i in range(0, len(flat) - seq_len + 1, seq_len)]


# ---- 어휘와 작은 트랜스포머 --------------------------------------------------------------------


class Vocab:
    SPECIALS = ["<pad>", "<bos>", "<eos>"]

    def __init__(self, token_lists):
        words = sorted({t for ts in token_lists for t in ts} - set(self.SPECIALS))
        self.itos = self.SPECIALS + words
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, toks):
        return [self.stoi[t] for t in toks]


def rope(x: torch.Tensor, positions: torch.Tensor, rot_dim: int, base: float = 10000.0) -> torch.Tensor:
    """x [..., T, Dh]의 앞 rot_dim 차원만 회전(논문 부록 B: 회전 차원 = 임베딩의 1/4). 절대 위치 임베딩은 없다."""
    half = rot_dim // 2
    freq = base ** (-torch.arange(half, dtype=x.dtype) / half)
    ang = positions.to(x.dtype)[:, None] * freq[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2, rest = x[..., :half], x[..., half:rot_dim], x[..., rot_dim:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, rest], dim=-1)


class Block(nn.Module):
    def __init__(self, d, n_head, rot_dim):
        super().__init__()
        self.h, self.rot = n_head, rot_dim
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        pos = torch.arange(T)
        q, k = rope(q, pos, self.rot), rope(k, pos, self.rot)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """무작위 초기화한 GPT 꼴(pre-LN, 회전 위치). forward는 마지막 층 은닉 상태 [B, T, d]를 돌려준다."""

    def __init__(self, vocab_size, d=64, n_layer=2, n_head=4, rot_frac=0.25, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList(Block(d, n_head, int(d // n_head * rot_frac) // 2 * 2) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)

    def forward(self, ids, emb=None):
        x = (emb if emb is not None else self.emb)(ids)
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x)


class LoRAEmbedding(nn.Module):
    """임베딩 층의 rank-r 갱신 E + A B. B를 0으로 시작하므로 초기 순전파는 원래 임베딩과 같다(논문 5.1, 부록 E)."""

    def __init__(self, base: nn.Embedding, r: int):
        super().__init__()
        self.base, self.r = base, r
        self.A = nn.Parameter(torch.randn(base.num_embeddings, r) * 0.02)
        self.B = nn.Parameter(torch.zeros(r, base.embedding_dim))

    def forward(self, ids):
        return self.base(ids) + self.A[ids] @ self.B


def lora_embed_params(vocab: int, d: int, r: int) -> int:
    return r * (vocab + d)


# ---- 탐침의 입력 위치와 표적 -------------------------------------------------------------------


def p_probe_positions(bio: Bio) -> list[int]:
    """i번째(문장 순서) 속성의 첫 토큰 바로 앞 토큰의 인덱스. 논문 5.1의 '여섯 특별 위치'."""
    return [s - 1 for _, s, _ in bio.spans]


def p_probe_tasks(bio: Bio) -> list[tuple]:
    """(위치 i, 표적 속성): 위치 i에서는 문장 순서가 i 이상인 속성만 아직 안 나왔으므로 표적이 된다. 21개."""
    return [(i, a) for i in range(6) for k, a in enumerate(bio.order) if k >= i]


def hidden_at(model: TinyGPT, ids: list[int], positions: list[int]) -> torch.Tensor:
    with torch.no_grad():
        h = model(torch.tensor([ids]))[0]
    return h[positions]


def q_probe_input(person: Person, vocab: Vocab) -> tuple[list[int], int]:
    """Q-probing 입력: <bos> 이름 <eos>. 은닉 상태를 읽는 위치는 마지막(<eos>)이다. 속성 토큰은 하나도 없다."""
    ids = vocab.encode(["<bos>"] + tok(person.name) + ["<eos>"])
    return ids, len(ids) - 1


def in_context_determined_cells(order: tuple) -> int:
    """이 문장 순서에서 company_city를 앞쪽 prefix의 company로부터 결정적으로 알 수 있는 (위치, 표적) 칸 수.
    company_city는 company의 함수라, 위치 i가 company 뒤이고 company_city 앞(또는 같음)이면 맥락만으로 맞힐 수 있다."""
    oc, oy = order.index("company"), order.index("company_city")
    return sum(1 for i in range(oy + 1) if i > oc)


def unique_prefix_fraction(n: int, cardinality: float) -> float:
    """균등 독립 속성 조합이 cardinality개일 때, 한 사람의 prefix 값이 나머지 n-1명과 모두 다를 확률."""
    return (1 - 1 / cardinality) ** (n - 1)
