"""minimal_impl.py 성질 시험. 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 수 초)"""
import itertools
import math

import pytest
import torch

import minimal_impl as mi

torch.set_num_threads(1)

PEOPLE = mi.make_people(300, seed=1)
PAPER = mi.PAPER_POOLS


def values_of(p):
    return {a: tuple(mi.tok(p.value(a))) for a in mi.ATTRS}


# ---- 데이터 생성기 ----------------------------------------------------------------------------


def test_generator_deterministic_and_unique_names():
    again = mi.make_people(300, seed=1)
    assert again == PEOPLE
    assert mi.make_people(300, seed=2) != PEOPLE
    assert len({p.name for p in PEOPLE}) == 300


def test_company_city_is_function_of_company():
    m = {}
    for p in PEOPLE:
        assert m.setdefault(p.value("company"), p.value("company_city")) == p.value("company_city")


def test_paper_pool_arithmetic():
    """부록 A.1·각주 25·표 1의 기준선 산술."""
    assert PAPER["first"] * PAPER["middle"] * PAPER["last"] == 160_000_000
    assert PAPER["years"] * PAPER["months"] * PAPER["days"] == 67_200 > 100_000 // 2
    nyc = PAPER["nyc_companies"] / PAPER["companies"]
    assert round(100 * nyc, 1) == 13.7
    base = [0.0 + 100 / 67_200, 100 / PAPER["cities"], 100 / PAPER["univ"], 100 / PAPER["majors"],
            100 / PAPER["companies"], 100 * nyc]
    assert [round(x, 1) for x in base[1:]] == [0.5, 0.3, 1.0, 0.4, 13.7]
    assert round(sum(base) / 6, 1) == 2.7  # 표 3의 baseline 평균 정확도


def test_prefix_uniqueness_formula():
    """생성기의 prefix 고유 비율이 (1-1/C)^(n-1)와 맞는다(논문 규모의 날짜 공간 67,200)."""
    n = 20_000
    people = mi.make_people(n, seed=3, pools=dict(mi.SMALL_POOLS, first=40, middle=40, last=40, cities=200))
    from collections import Counter
    c = Counter(p.value("birth_date") for p in people)
    obs = sum(1 for p in people if c[p.value("birth_date")] == 1) / n
    assert abs(obs - mi.unique_prefix_fraction(n, 67_200)) < 0.02
    # 논문 N=100k: 날짜만으로는 약 22.6%, 날짜+도시(200)면 99.3%가 유일
    assert 0.22 < mi.unique_prefix_fraction(100_000, 67_200) < 0.23
    assert mi.unique_prefix_fraction(100_000, 67_200 * 200) > 0.992


# ---- 증강: 인물별 속성 집합, 다중성, 순서 바꾸기, 전체 이름 ----------------------------------


CONFIGS = ["single", "single + fullname", "single + permute1", "single + permute5", "single + permute2 + fullname",
           "multi2", "multi5 + permute", "multi5 + permute + fullname", "multi2 + fullname"]


@pytest.mark.parametrize("name", CONFIGS)
def test_attribute_sets_preserved_by_every_augmentation(name):
    bios = mi.build_bios(PEOPLE, mi.parse_config(name), seed=0)
    by_pid = {p.pid: p for p in PEOPLE}
    for b in bios:
        assert mi.bio_values(b) == values_of(by_pid[b.pid])
        assert sorted(b.order) == sorted(mi.ATTRS)


@pytest.mark.parametrize("name,k", [("single", 1), ("single + permute1", 1), ("single + permute5", 5),
                                    ("multi2", 2), ("multi5 + permute + fullname", 5)])
def test_entries_per_person(name, k):
    bios = mi.build_bios(PEOPLE, mi.parse_config(name), seed=0)
    from collections import Counter
    assert set(Counter(b.pid for b in bios).values()) == {k}
    assert len(bios) == k * len(PEOPLE)


def test_multiplicity_resamples_templates_and_single_is_fixed_order():
    single = mi.build_bios(PEOPLE[:50], mi.parse_config("single"))
    assert all(b.order == mi.ATTRS for b in single)
    multi = mi.build_bios(PEOPLE[:50], mi.parse_config("multi5"))
    for p in PEOPLE[:50]:
        mine = [b.tokens for b in multi if b.pid == p.pid]
        assert len(set(mine)) == 5  # 템플릿이 서로 달라 다섯 항목이 모두 다르다


def test_permute_preserves_sentence_set_but_changes_order():
    base = mi.build_bios(PEOPLE, mi.parse_config("single"))
    perm = mi.build_bios(PEOPLE, mi.parse_config("single + permute5"))  # 같은 템플릿(같은 seed), 문장만 섞음
    bp = {b.pid: b for b in base}
    n_changed = 0
    for b in perm:
        assert mi.sentence_multiset(b) == mi.sentence_multiset(bp[b.pid])
        n_changed += b.order != mi.ATTRS
    assert n_changed > 0.9 * len(perm)  # 720가지 중 항등 순열은 1/720
    # 이름은 섞인 첫 문장에만 나온다
    for b in perm[:50]:
        assert sum(t.startswith("Fn") for t in b.tokens) == 1 and b.tokens[0].startswith("Fn")


def test_fullname_removes_pronouns_and_repeats_name_six_times():
    for b in mi.build_bios(PEOPLE[:30], mi.parse_config("multi2 + permute + fullname")):
        assert not {"He", "She", "They"} & set(b.tokens)
        assert sum(t.startswith("Fn") for t in b.tokens) == 6
    for b in mi.build_bios(PEOPLE[:30], mi.parse_config("single")):
        assert sum(t.startswith("Fn") for t in b.tokens) == 1


def test_config_parser_matches_paper_row_names():
    assert mi.parse_config("bioS multi5 + permute + fullname") == mi.AugConfig(5, 1, True)
    assert mi.parse_config("bioS single + permute2") == mi.AugConfig(1, 2, False)
    assert mi.parse_config("bioS single") == mi.AugConfig()


# ---- QA와 분할 -----------------------------------------------------------------------------------


def test_train_test_people_disjoint_and_cover():
    tr, te = mi.split_people(PEOPLE, seed=0)
    assert not set(tr) & set(te)
    assert sorted(tr + te) == [p.pid for p in PEOPLE] and len(tr) == len(te) == 150


def test_qa_items_answer_span_and_six_attributes():
    for p in PEOPLE[:20]:
        qs = mi.qa_items(p)
        assert [q.attr for q in qs] == list(mi.ATTRS)
        for q in qs:
            s, e = q.answer_span
            assert q.tokens[s:e] == tuple(mi.tok(p.value(q.attr)))
            assert p.name.split()[0] in q.question


def test_pretrain_finetune_setting_no_test_person_qa_in_finetune_set():
    tr, te = mi.split_people(PEOPLE, seed=0)
    by_pid = {p.pid: p for p in PEOPLE}
    ft = [q for pid in tr for q in mi.qa_items(by_pid[pid])]
    assert {q.pid for q in ft} == set(tr) and not {q.pid for q in ft} & set(te)
    assert len(ft) == 6 * len(tr)


def test_mixed_schedule_ratio_and_contents():
    sched = mi.mixed_schedule(1000, 0.8)
    assert sum(sched) == 800
    assert sum(mi.mixed_schedule(10, 0.2)) == 2
    tr, te = mi.split_people(PEOPLE, seed=0)
    by_pid = {p.pid: p for p in PEOPLE}
    qa_entries = [q.tokens for pid in tr for q in mi.qa_items(by_pid[pid])]
    seqs = mi.pack(qa_entries, 128)
    # 평가 인물의 전체 이름(세 토큰 조합)이 QA 시퀀스에 나오지 않는다
    text = " " + " ".join(t for s in seqs for t in s) + " "  # 토큰 경계(Ln4와 Ln41 구분)
    assert not any(f' {by_pid[pid].name} ' in text for pid in te)
    assert sum(1 for pid in tr if f' {by_pid[pid].name} ' in text) > 0.9 * len(tr)  # 학습 인물은 대부분 들어 있다


def test_pack_preserves_tokens_and_eos_count():
    bios = mi.build_bios(PEOPLE[:40], mi.parse_config("single"))
    seqs = mi.pack([b.tokens for b in bios], 64)
    total = sum(len(b.tokens) + 1 for b in bios)
    assert all(len(s) == 64 for s in seqs) and len(seqs) == total // 64
    assert sum(s.count("<eos>") for s in seqs) <= len(bios)


# ---- 모델과 탐침 위치 ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def setup():
    bios = mi.build_bios(PEOPLE, mi.parse_config("multi2 + permute"), seed=0)
    vocab = mi.Vocab([b.tokens for b in bios] + [mi.tok(p.name) for p in PEOPLE] + [["<bos>", "<eos>"]])
    return bios, vocab, mi.TinyGPT(len(vocab), d=64, n_layer=2, n_head=4, seed=0).eval()


def test_probe_positions_immediately_precede_attribute_tokens(setup):
    bios, _, _ = setup
    for b in bios[:100]:
        pos = mi.p_probe_positions(b)
        assert len(pos) == 6 and pos == sorted(pos)
        for (attr, s, e), p in zip(b.spans, pos):
            assert p == s - 1 and b.tokens[p] not in mi.tok(b.tokens[s])  # 직전 토큰은 값의 일부가 아니다
            assert p >= 0 and len(set(pos)) == 6


def test_p_probe_task_count_is_21_per_entry(setup):
    bios, _, _ = setup
    for b in bios[:50]:
        tasks = mi.p_probe_tasks(b)
        assert len(tasks) == 21 == 6 * 7 // 2
        # 위치 i의 표적은 문장 순서가 i 이상인 속성뿐이다(이미 나온 속성은 표적이 아니다)
        assert all(b.order.index(a) >= i for i, a in tasks)


def test_probe_state_sees_only_prefix(setup):
    """위치 i의 은닉 상태는 prefix에만 의존한다: 잘라낸 prefix에서 구한 값과 같고, prefix 안의 속성은 순서가 i 미만인 것뿐."""
    bios, vocab, model = setup
    for b in bios[:20]:
        ids = vocab.encode(list(b.tokens))
        pos = mi.p_probe_positions(b)
        full = mi.hidden_at(model, ids, pos)
        for i, p in enumerate(pos):
            part = mi.hidden_at(model, ids[:p + 1], [p])[0]
            assert torch.allclose(full[i], part, atol=1e-5)
            seen = [a for a, s, e in b.spans if e <= p + 1]
            assert seen == list(b.order[:i])


def test_hidden_state_changes_when_prefix_attribute_changes(setup):
    bios, vocab, model = setup
    b = bios[0]
    ids = vocab.encode(list(b.tokens))
    pos = mi.p_probe_positions(b)
    ids2 = list(ids)
    a, s, e = b.spans[0]
    ids2[s] = (ids2[s] + 1) % len(vocab)  # 첫 속성의 첫 토큰을 바꿈
    h1, h2 = mi.hidden_at(model, ids, pos), mi.hidden_at(model, ids2, pos)
    assert torch.allclose(h1[:1], h2[:1], atol=1e-6)  # 위치 0은 그 속성 앞이라 같다
    assert not torch.allclose(h1[1:], h2[1:], atol=1e-4)    # 뒤 위치는 달라진다


def test_q_probe_input_has_name_only_and_padding_invariant(setup):
    _, vocab, model = setup
    p = PEOPLE[3]
    ids, pos = mi.q_probe_input(p, vocab)
    toks = [vocab.itos[i] for i in ids]
    assert toks == ["<bos>"] + mi.tok(p.name) + ["<eos>"] and pos == len(ids) - 1
    assert not any(t in {v for a in mi.ATTRS for v in mi.tok(p.value(a))} for t in toks)
    h = mi.hidden_at(model, ids, [pos])[0]
    padded = ids + [0] * 5  # 오른쪽 패딩은 인과 마스크 때문에 마지막 위치 상태를 바꾸지 않는다
    assert torch.allclose(h, mi.hidden_at(model, padded, [pos])[0], atol=1e-5)
    # 이름이 다르면 상태가 다르다
    h2 = mi.hidden_at(model, *[mi.q_probe_input(PEOPLE[4], vocab)[0]], [mi.q_probe_input(PEOPLE[4], vocab)[1]])[0]
    assert not torch.allclose(h, h2, atol=1e-4)


def test_q_probe_state_independent_of_augmentation():
    """Q-probing 입력은 이름뿐이라 사전학습 데이터의 증강 설정과 무관하게 입력이 같다."""
    a = mi.build_bios(PEOPLE[:10], mi.parse_config("single"))
    b = mi.build_bios(PEOPLE[:10], mi.parse_config("multi5 + permute + fullname"))
    vocab = mi.Vocab([x.tokens for x in a + b] + [["<bos>", "<eos>"]])
    for p in PEOPLE[:10]:
        assert mi.q_probe_input(p, vocab) == mi.q_probe_input(p, vocab)


def test_rope_relative_and_zero_lora_embedding(setup):
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16, generator=g), torch.randn(1, 1, 1, 16, generator=g)
    d0 = (mi.rope(q, torch.tensor([3]), 4) * mi.rope(k, torch.tensor([1]), 4)).sum()
    d1 = (mi.rope(q, torch.tensor([13]), 4) * mi.rope(k, torch.tensor([11]), 4)).sum()
    assert torch.allclose(d0, d1, atol=1e-5)  # 상대 위치(2)만 중요
    # 회전하지 않는 뒷부분 차원은 그대로
    assert torch.equal(mi.rope(q, torch.tensor([5]), 4)[..., 4:], q[..., 4:])
    bios, vocab, model = setup
    lora = mi.LoRAEmbedding(model.emb, r=2)
    ids = torch.tensor([vocab.encode(list(bios[0].tokens))])
    with torch.no_grad():
        assert torch.allclose(model(ids), model(ids, emb=lora), atol=1e-6)  # B=0이면 순전파가 같다
    assert lora.A.numel() + lora.B.numel() == mi.lora_embed_params(len(vocab), 64, 2)


def test_lora_param_count_matches_paper_footnote():
    """논문 각주 16: GPT2-small(768차원) 어휘 V에서 rank-2 갱신은 2V + 2x768 개."""
    V, d = 50256, 768
    assert mi.lora_embed_params(V, d, 2) == 2 * V + 2 * d


# ---- 닫힌 식: 문장 순서와 맥락 속 결정 칸 ------------------------------------------------------


def test_in_context_cells_closed_form_over_all_720_orders():
    """company_city를 맥락만으로 알 수 있는 칸의 평균은 E[(o_y - o_c)+] = 7/6 (720개 순열 전수)."""
    tot = sum(mi.in_context_determined_cells(o) for o in itertools.permutations(mi.ATTRS))
    assert tot == 720 * 7 // 6 == 840
    # 고정 순서(bioS single): company가 4번째, company_city가 5번째 -> 위치 5의 한 칸
    assert mi.in_context_determined_cells(mi.ATTRS) == 1
    # company_city가 company 앞이면 0칸
    swapped = ("birth_date", "birth_city", "university", "major", "company_city", "company")
    assert mi.in_context_determined_cells(swapped) == 0
