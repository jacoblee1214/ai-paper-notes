"""minimal_impl.py 의 결정적 성질 확인. 학습 없음, 표본 평균 없음, 시드 고정, 전부 열거.

실행(공개본 폴더에서): PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider test_minimal_impl.py -q
"""
import math

import pytest
import torch

import minimal_impl as M

torch.set_default_dtype(torch.float64)
KINDS = [("fkl", 0.5), ("rkl", 0.5), ("jsd", 0.1), ("jsd", 0.5), ("jsd", 0.9)]


def make(V=3, L=3, eos=False, seed=0, scale=1.0):
    sp = M.Space(V, L, eos)
    g = torch.Generator().manual_seed(seed)
    thT = sp.random_theta(g, scale)
    thS = [t.clone().requires_grad_(True) for t in sp.random_theta(g, scale)]
    return sp, thT, thS


# ---- 열거와 정규화 -------------------------------------------------------------
@pytest.mark.parametrize("eos", [False, True])
def test_sequence_distribution_normalized(eos):
    sp, thT, thS = make(eos=eos)
    for th in (thT, thS):
        total = M.Space.seq_logp(sp, sp.logp_rows(th)).exp().sum()
        assert abs(total.item() - 1.0) < 1e-12


# ---- 연쇄 법칙: 토큰 단위 합 = 시퀀스 발산 (열거로 정확히) -----------------------------
@pytest.mark.parametrize("eos", [False, True])
def test_forward_kl_token_sum_equals_sequence_kl_under_teacher_prefixes(eos):
    sp, thT, thS = make(eos=eos)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    g = M.token_div_per_seq(sp, rT, rS, "fkl", normalize="none")
    lhs = (sp.seq_logp(rT).exp() * g).sum()  # 접두사를 교사에서 뽑은 토큰 단위 합
    rhs = M.seq_kl(sp.seq_logp(rT), sp.seq_logp(rS))
    assert abs(lhs.item() - rhs.item()) < 1e-12


@pytest.mark.parametrize("eos", [False, True])
def test_reverse_kl_token_sum_equals_sequence_kl_under_student_prefixes(eos):
    sp, thT, thS = make(eos=eos, seed=1)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    g = M.token_div_per_seq(sp, rT, rS, "rkl", normalize="none")
    lhs = (sp.seq_logp(rS).exp() * g).sum()
    rhs = M.seq_kl(sp.seq_logp(rS), sp.seq_logp(rT))
    assert abs(lhs.item() - rhs.item()) < 1e-12


def test_onpolicy_forward_kl_is_neither_sequence_kl():
    """GKD(lam=1, 정방향 KL)의 값은 접두사를 학생에서 뽑은 토큰 단위 정방향 KL이라 두 방향 시퀀스 KL 어느 쪽도 아니다."""
    sp, thT, thS = make(seed=2)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    val = M.gkd_loss(sp, rT, rS, "fkl", lam=1.0).item()
    fwd = M.seq_kl(sp.seq_logp(rT), sp.seq_logp(rS)).item()
    rev = M.seq_kl(sp.seq_logp(rS), sp.seq_logp(rT)).item()
    assert abs(val - fwd) > 1e-2 and abs(val - rev) > 1e-2


def test_supervised_lam0_with_teacher_data_equals_sequence_kl():
    sp, thT, thS = make(seed=3)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    val = M.gkd_loss(sp, rT, rS, "fkl", lam=0.0, data_logp=sp.seq_logp(rT))
    assert abs(val.item() - M.seq_kl(sp.seq_logp(rT), sp.seq_logp(rS)).item()) < 1e-12


def test_loss_is_linear_in_lambda():
    sp, thT, thS = make(seed=4)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    dl = sp.seq_logp(rT)
    l0 = M.gkd_loss(sp, rT, rS, "jsd", 0.0, 0.5, dl).item()
    l1 = M.gkd_loss(sp, rT, rS, "jsd", 1.0, 0.5, dl).item()
    lh = M.gkd_loss(sp, rT, rS, "jsd", 0.3, 0.5, dl).item()
    assert abs(lh - (0.7 * l0 + 0.3 * l1)) < 1e-12


# ---- 일반화 JSD (식 (1)) -------------------------------------------------------
def rand_dist(V, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(2.0 * torch.randn(V, generator=g), -1)


def test_jsd_beta_half_is_standard_js_and_symmetric_swap():
    P, Q = rand_dist(5, 0), rand_dist(5, 1)
    lp, lq = P.log(), Q.log()
    Mx = 0.5 * (P + Q)
    js = 0.5 * (P * (lp - Mx.log())).sum() + 0.5 * (Q * (lq - Mx.log())).sum()
    assert abs(M.jsd_rows(lp, lq, 0.5).item() - js.item()) < 1e-14
    for b in (0.1, 0.3, 0.9):  # JSD_b(P||Q) = JSD_{1-b}(Q||P)
        assert abs(M.jsd_rows(lp, lq, b).item() - M.jsd_rows(lq, lp, 1 - b).item()) < 1e-14


@pytest.mark.parametrize("beta", [0.1, 0.5, 0.9])
def test_jsd_bounded_by_binary_entropy_with_equality_on_disjoint_support(beta):
    P = torch.tensor([0.6, 0.4, 0.0, 0.0])
    Q = torch.tensor([0.0, 0.0, 0.3, 0.7])
    lp = torch.where(P > 0, P.log(), torch.tensor(-1e9))
    lq = torch.where(Q > 0, Q.log(), torch.tensor(-1e9))
    val = M.jsd_rows(lp, lq, beta).item()
    assert abs(val - M.binary_entropy(beta)) < 1e-12  # KL은 무한대인데 JSD는 H_b(beta)로 유한
    R, S = rand_dist(6, 5), rand_dist(6, 6)
    assert M.jsd_rows(R.log(), S.log(), beta).item() <= M.binary_entropy(beta)


def test_jsd_limits_to_forward_and_reverse_kl_with_linear_error():
    P, Q = rand_dist(6, 2), rand_dist(6, 3)
    lp, lq = P.log(), Q.log()
    fkl, rkl = M.kl_rows(lp, lq).item(), M.kl_rows(lq, lp).item()
    errs_f, errs_r = [], []
    for b in (1e-2, 1e-3, 1e-4):
        errs_f.append(abs(M.jsd_rows(lp, lq, b).item() / b - fkl))  # beta -> 0 : JSD/beta -> KL(P||Q)
        errs_r.append(abs(M.jsd_rows(lp, lq, 1 - b).item() / b - rkl))  # beta -> 1 : JSD/(1-beta) -> KL(Q||P)
    assert errs_f[-1] < 1e-3 * fkl and errs_r[-1] < 1e-3 * rkl
    for errs in (errs_f, errs_r):  # 오차가 beta에 비례해 줄어든다 (10배씩)
        assert 5 < errs[0] / errs[1] < 20 and 5 < errs[1] / errs[2] < 20


def test_token_sum_of_jsd_is_not_the_sequence_jsd():
    """KL과 달리 JSD는 연쇄 법칙으로 분해되지 않는다: 토큰 단위 합은 접두사를 교사, 학생 어느 쪽에서 뽑아도 시퀀스 JSD가 아니다."""
    sp, thT, thS = make(seed=17)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    for beta in (0.1, 0.5, 0.9):
        seq = M.seq_jsd(sp.seq_logp(rT), sp.seq_logp(rS), beta).item()
        g = M.token_div_per_seq(sp, rT, rS, "jsd", beta, normalize="none")
        under_teacher = (sp.seq_logp(rT).exp() * g).sum().item()
        under_student = (sp.seq_logp(rS).exp() * g).sum().item()
        assert abs(under_teacher - seq) > 1e-3 and abs(under_student - seq) > 1e-3


# ---- 로짓 기울기의 닫힌 식 ---------------------------------------------------------
@pytest.mark.parametrize("kind,beta", KINDS)
def test_closed_form_logit_gradient_matches_autograd(kind, beta):
    P = rand_dist(6, 7)
    z = torch.randn(6, generator=torch.Generator().manual_seed(8), requires_grad=True)
    lq = torch.log_softmax(z, -1)
    d = M.divergence_rows(kind, P.log(), lq, beta)
    (g,) = torch.autograd.grad(d, z)
    assert (g - M.closed_grad_logits(kind, P, lq.exp().detach(), beta)).abs().max() < 1e-13


def test_jsd_gradient_limits_to_kl_gradients():
    P, Q = rand_dist(6, 9), rand_dist(6, 10)
    gf = M.closed_grad_logits("fkl", P, Q)
    gr = M.closed_grad_logits("rkl", P, Q)
    for b in (1e-3, 1e-5):
        assert (M.closed_grad_logits("jsd", P, Q, b) / b - gf).abs().max() < 2 * b * 20
        assert (M.closed_grad_logits("jsd", P, Q, 1 - b) / b - gr).abs().max() < 2 * b * 20
    b = 1e-6
    assert (M.closed_grad_logits("jsd", P, Q, b) / b - gf).abs().max() < 1e-4
    assert (M.closed_grad_logits("jsd", P, Q, 1 - b) / b - gr).abs().max() < 1e-4


# ---- 교사 = 학생이면 기울기 0 -------------------------------------------------------
@pytest.mark.parametrize("kind,beta", KINDS)
@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("eos", [False, True])
def test_teacher_equals_student_gives_zero_loss_and_gradient(kind, beta, lam, eos):
    sp = M.Space(3, 3, eos)
    g = torch.Generator().manual_seed(11)
    th = [t.requires_grad_(True) for t in sp.random_theta(g)]
    rows = sp.logp_rows(th)
    dl = (sp.seq_logp(rows)).detach()  # 데이터 분포는 아무거나(여기서는 같은 모델)
    loss = M.gkd_loss(sp, [r.detach() for r in rows], rows, kind, lam, beta, dl, normalize="len")
    assert abs(loss.item()) < 1e-12
    gr = M.flat_grad(M.grad_of(loss, th))
    assert gr.abs().max() < 1e-12


# ---- 온정책 정방향 KL의 기울기는 위치 0에서만 시퀀스 정방향 KL과 같다 ------------------------
def test_onpolicy_forward_gradient_differs_from_sequence_forward_gradient_after_first_position():
    sp, thT, thS = make(seed=12)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    g_on = M.grad_of(M.gkd_loss(sp, rT, rS, "fkl", 1.0), thS)
    seq = M.seq_kl(sp.seq_logp(rT), sp.seq_logp(rS))
    g_seq = M.grad_of(seq, thS)
    assert (g_on[0] - g_seq[0]).abs().max() < 1e-13  # 빈 접두사: 가중치가 같다
    assert (g_on[1] - g_seq[1]).abs().max() > 1e-3  # 접두사 분포가 교사 대 학생으로 다르다
    assert (g_on[2] - g_seq[2]).abs().max() > 1e-3


# ---- 역 KL: 시퀀스 기울기 = GKD 기울기 + 미래 항 (식으로 유도, 열거로 확인) -------------------
@pytest.mark.parametrize("eos", [False, True])
def test_sequence_reverse_kl_gradient_equals_gkd_plus_future_term(eos):
    sp, thT, thS = make(eos=eos, seed=13)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    full = M.flat_grad(M.grad_of(M.seq_kl(sp.seq_logp(rS), sp.seq_logp(rT)), thS))
    gkd = M.flat_grad(M.grad_of(M.gkd_loss(sp, rT, rS, "rkl", 1.0, normalize="none"), thS))
    fut = M.flat_grad(M.grad_of(M.future_term_loss(sp, rT, rS), thS))
    assert (full - gkd - fut).abs().max() < 1e-12
    assert fut.abs().max() > 1e-3  # L>=2 이면 미래 항은 0이 아니다


def test_future_term_vanishes_for_length_one():
    sp, thT, thS = make(V=4, L=1, seed=14)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    full = M.flat_grad(M.grad_of(M.seq_kl(sp.seq_logp(rS), sp.seq_logp(rT)), thS))
    gkd = M.flat_grad(M.grad_of(M.gkd_loss(sp, rT, rS, "rkl", 1.0), thS))
    assert (full - gkd).abs().max() < 1e-13


# ---- 학생의 표본 추출을 미분하지 않는다는 것이 버리는 항 -------------------------------------
@pytest.mark.parametrize("kind,beta", [("fkl", 0.5), ("rkl", 0.5), ("jsd", 0.9)])
def test_stop_gradient_drops_exactly_the_score_function_term(kind, beta):
    sp, thT, thS = make(seed=15)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    sg = M.flat_grad(M.grad_of(M.gkd_loss(sp, rT, rS, kind, 1.0, beta), thS))
    full = M.flat_grad(M.grad_of(M.gkd_loss(sp, rT, rS, kind, 1.0, beta, backprop_sampling=True), thS))
    g = M.token_div_per_seq(sp, rT, rS, kind, beta).detach()
    score = M.flat_grad(M.grad_of((sp.seq_logp(rS).exp() * g).sum(), thS))
    # sum_y pS(y) g(y) ∇log pS(y) = ∇_theta sum_y pS(y;theta) g_const(y)
    assert (full - sg - score).abs().max() < 1e-12
    assert score.abs().max() > 1e-4


# ---- 길이 정규화 1/L_y (식 (2)) 는 EOS가 있을 때 시퀀스 KL의 상수배가 아니다 ----------------------
def test_length_normalization_breaks_sequence_kl_identity_when_lengths_vary():
    sp, thT, thS = make(V=3, L=3, eos=True, seed=16)
    rT, rS = sp.logp_rows(thT), sp.logp_rows(thS)
    wT = sp.seq_logp(rT).exp()
    lens = sp.length
    assert lens.min() < lens.max()  # 길이가 실제로 다양하다
    unnorm = (wT * M.token_div_per_seq(sp, rT, rS, "fkl", normalize="none")).sum()
    norm = (wT * M.token_div_per_seq(sp, rT, rS, "fkl", normalize="len")).sum()
    kl = M.seq_kl(sp.seq_logp(rT), sp.seq_logp(rS))
    assert abs(unnorm.item() - kl.item()) < 1e-12
    mean_len = (wT * lens).sum()
    assert abs(norm.item() - kl.item() / mean_len.item()) > 1e-3  # 평균 길이로 나눈 값과도 다르다
    # 수식 그대로: sum_y pT(y) (1/L_y) sum_n D_n(y)
    g = M.token_div_per_seq(sp, rT, rS, "fkl", normalize="none")
    assert abs(norm.item() - (wT * g / lens).sum().item()) < 1e-14


# ---- 교사 온도 (부록 A.3, A.4) ------------------------------------------------------
def test_forward_kl_to_sharpened_teacher_becomes_nll_of_teacher_argmax():
    z = torch.tensor([1.0, 0.0, -0.5, 0.4])
    lq = torch.log_softmax(torch.tensor([0.2, 0.9, -0.3, 0.1]), -1)
    prev = None
    for T in (1.0, 0.1, 0.01):
        lp = torch.log_softmax(M.temper_logits(z, T), -1)
        ent = -(lp.exp() * lp).sum().item()
        if prev is not None:
            assert ent < prev  # 온도를 낮출수록 교사 엔트로피가 줄어든다
        prev = ent
    lp = torch.log_softmax(M.temper_logits(z, 1e-3), -1)
    assert abs(M.kl_rows(lp, lq).item() - (-lq[z.argmax()].item())) < 1e-9  # KL(one-hot || q) = -log q(argmax)


# ---- 역 KL의 모드 추구와 GKD의 토큰 단위 정지점 (문맥을 보지 못하는 학생, L=2) ---------------------
def bimodal_teacher():
    sp = M.Space(3, 2)
    th1 = torch.tensor([[0.0, 0.0, -3.0]])
    th2 = torch.tensor([[3.0, 0.0, -3.0], [0.0, 3.0, -3.0], [0.0, 0.0, 0.0]])  # 접두사 a 이면 다음도 a
    rows = sp.logp_rows([th1, th2])
    joint = (rows[0][0][:, None] + rows[1]).detach()  # log p(a, b)
    return sp, rows, joint


def seq_rev_kl_blind(sp, rowsT, free):
    return M.seq_kl(M.seq_logp_of_blind(sp, free), sp.seq_logp(rowsT))


def seq_fwd_kl_blind(sp, rowsT, free):
    return M.seq_kl(sp.seq_logp(rowsT), M.seq_logp_of_blind(sp, free))


def min_hessian_eig(fn, free):
    H = torch.autograd.functional.hessian(lambda v: fn(v.reshape(free.shape)), free.reshape(-1))
    return torch.linalg.eigvalsh(H).min().item()


def test_forward_kl_minimizer_is_marginal_product_and_covers_both_modes():
    sp, rT, joint = bimodal_teacher()
    pj = joint.exp()
    q = torch.stack([pj.sum(1), pj.sum(0)])  # 주변 분포의 곱
    free = M.free_logits_from_probs(q).clone().requires_grad_(True)
    val = seq_fwd_kl_blind(sp, rT, free)
    (g,) = torch.autograd.grad(val, free)
    assert g.abs().max() < 1e-12
    assert min_hessian_eig(lambda f: seq_fwd_kl_blind(sp, rT, f), free.detach()) > 0  # 볼록, 유일한 최소
    assert q[0, 0] > 0.45 and q[0, 1] > 0.45  # 두 모드에 거의 반반


def test_reverse_kl_has_two_one_mode_local_minima_better_than_the_marginal_product():
    sp, rT, joint = bimodal_teacher()
    pj = joint.exp()
    marg = torch.stack([pj.sum(1), pj.sum(0)])
    vals, modes = [], []
    for k in (0, 1):
        q1 = torch.tensor([0.1, 0.1, 0.1]).clone()
        q1[k] = 0.8
        q1 = q1 / q1.sum()
        q1f, q2f = M.meanfield_fixed_point(joint, q1, q1)
        q = torch.stack([q1f, q2f])
        free = M.free_logits_from_probs(q).clone().requires_grad_(True)
        v = seq_rev_kl_blind(sp, rT, free)
        (g,) = torch.autograd.grad(v, free)
        assert g.abs().max() < 1e-9  # 정지점
        assert min_hessian_eig(lambda f: seq_rev_kl_blind(sp, rT, f), free.detach()) > 0  # 국소 최소
        assert q[0, k] > 0.9 and q[1, k] > 0.9  # 한 모드(두 위치 모두 같은 토큰)
        vals.append(v.item())
        modes.append(k)
    assert abs(vals[0] - vals[1]) < 1e-9  # 대칭
    free_m = M.free_logits_from_probs(marg)
    v_marg = seq_rev_kl_blind(sp, rT, free_m).item()
    assert vals[0] < v_marg  # 역 KL 기준으로는 한 모드가 주변 곱보다 낫다
    f_one = seq_fwd_kl_blind(sp, rT, M.free_logits_from_probs(torch.stack(M.meanfield_fixed_point(joint, torch.tensor([.8, .1, .1]), torch.tensor([.8, .1, .1]))))).item()
    f_marg = seq_fwd_kl_blind(sp, rT, free_m).item()
    assert f_marg < f_one  # 정방향 KL 기준으로는 반대


def test_gkd_onpolicy_reverse_kl_fixed_point_is_the_marginal_product_not_a_mode():
    """GKD(lam=1, 역 KL, 합)의 기울기장은 위치 0에서 KL(q1||pT1)만 본다. 그래서 영점이 q1 = 교사의 첫 토큰 주변 분포이고,
    문맥을 보지 못하는 학생의 q2는 조건부들의 기하 평균이다. 이 점은 (1) 장의 영점이고, (2) 장의 대각 블록이 모두 양의 정부호라
    (블록 삼각 야코비안) 국소 안정이며, (3) 시퀀스 수준 역 KL에서는 안장점이고 한 모드 해보다 나쁘다."""
    sp, rT, joint = bimodal_teacher()
    q1, q2 = M.gkd_reverse_blind_fixed_point(sp, rT)
    q = torch.stack([q1, q2])
    free = M.free_logits_from_probs(q).clone().requires_grad_(True)

    def gkd_field_loss(f):
        rS = sp.logp_rows(M.blind_theta(f, 3, 2))
        return M.gkd_loss(sp, rT, rS, "rkl", 1.0, normalize="none")  # 가중치 pS(y)는 detach

    (g_gkd,) = torch.autograd.grad(gkd_field_loss(free), free)
    assert g_gkd.abs().max() < 1e-12  # (1) GKD 기울기장의 영점
    fd = free.detach()
    H = torch.autograd.functional.hessian(lambda v: gkd_field_loss(v.reshape(fd.shape)), fd.reshape(-1))
    assert torch.linalg.eigvalsh(H).min() > 0  # (2) 대각 블록(위치 0, 위치 1)이 양의 정부호
    # (3) 시퀀스 수준 역 KL 관점
    v_gkd = seq_rev_kl_blind(sp, rT, fd).item()
    assert min_hessian_eig(lambda f: seq_rev_kl_blind(sp, rT, f), fd) < -0.1  # 안장점
    q1m, q2m = M.meanfield_fixed_point(joint, torch.tensor([0.8, 0.1, 0.1]), torch.tensor([0.8, 0.1, 0.1]))
    v_mode = seq_rev_kl_blind(sp, rT, M.free_logits_from_probs(torch.stack([q1m, q2m]))).item()
    assert v_mode < v_gkd - 0.1
    pj = joint.exp()
    marg = torch.stack([pj.sum(1), pj.sum(0)])
    assert (q - marg).abs().max() < 1e-2  # 정방향 KL 최소해(주변 분포의 곱)와 거의 같다
    off_diag = q1[0] * q2[1] + q1[1] * q2[0]  # 교사가 거의 만들지 않는 (0,1), (1,0) 조합의 학생 확률
    teacher_off = pj[0, 1] + pj[1, 0]
    assert off_diag > 5 * teacher_off


# ---- 계산 비용 산술 (부록 A.2) ---------------------------------------------------------
def test_implied_decode_penalty_matches_hand_arithmetic():
    # r=12, overhead=2: kappa = (2-1)(24+6)/2 = 15
    assert abs(M.implied_decode_penalty(12, 2.0) - 15.0) < 1e-12
    assert abs(M.implied_decode_penalty(38, 1.8) - 0.8 * 82 / 2) < 1e-12
    assert abs(M.implied_decode_penalty(3.8, 2.2) - 1.2 * 13.6 / 2) < 1e-12
