"""Self-Distilled RLVR(arXiv:2604.03128v2) 식 검산. 고정된 작은 배열에서 결정적 산술만 쓴다(난수 없음).
출력: derivation_results.json
  1. Theorem 1 (식 10): L_OPSD = L* + I(Y;R)
  2. Proposition 1 (식 12) 분해, (i) 평균 0, (ii) 분산 식과 '하한' 주장
  3. 상호정보량과 분산의 단조성 주장
  4. 식 15 / Alg. 1 / 공개 코드의 가중치 vs 식 16 (min 형태)
  5. 한 토큰 소프트맥스에서 RLSD 기대 갱신 vs GRPO 기대 갱신 (정확한 기댓값)
  6. Theorem 4 (식 34, 37) 베이즈 항등식
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
np.set_printoptions(precision=6, suppress=True)

def softmax(z):
    z = np.asarray(z, float); e = np.exp(z - z.max()); return e / e.sum()

def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

# ---------------------------------------------------------------- 1. Theorem 1
# r 3가지(확률 Pr), 어휘 4개. P_T(v|r) 고정.
Pr = np.array([0.5, 0.3, 0.2])
PT = np.array([[0.70, 0.10, 0.10, 0.10],
               [0.10, 0.60, 0.20, 0.10],
               [0.15, 0.15, 0.15, 0.55]])
PS = np.array([0.30, 0.30, 0.20, 0.20])
Pbar = Pr @ PT
L_opsd = float(sum(Pr[i] * kl(PT[i], PS) for i in range(3)))
L_star = kl(Pbar, PS)
MI = float(sum(Pr[i] * kl(PT[i], Pbar) for i in range(3)))
out['1_theorem1'] = {'L_OPSD': L_opsd, 'L_star': L_star, 'I(Y;R)': MI,
                     'L_star_plus_I': L_star + MI, 'abs_err': abs(L_opsd - (L_star + MI)),
                     'min_over_PS_equals_I_at_PS=Pbar': float(sum(Pr[i] * kl(PT[i], Pbar) for i in range(3)))}

# ---------------------------------------------------------------- 2. Proposition 1
# 로짓 z에 대한 기울기: grad_z log P_S(v) = e_v - p
p = PS
E = np.eye(4)
glog = E - p  # 행 v = grad_z log P_S(v)
def g(r):  # g(theta; r) = - sum_v P_T(v|r) grad log P_S(v)
    return -(PT[r] @ glog)
gstar = -(Pbar @ glog)
delta = [g(r) - gstar for r in range(3)]
mean_delta = sum(Pr[r] * delta[r] for r in range(3))
var_v = np.array([sum(Pr[r] * (PT[r, v] - Pbar[v]) ** 2 for r in range(3)) for v in range(4)])
E_norm2 = float(sum(Pr[r] * delta[r] @ delta[r] for r in range(3)))
diag = float(sum(var_v[v] * (glog[v] @ glog[v]) for v in range(4)))
cross = E_norm2 - diag
# 로짓 공간 정확식: ||sum_v c_v (e_v - p)||^2 = ||c||^2 (sum c_v = 0) -> E||delta||^2 = sum_v Var_r P_T(v|r)
out['2_prop1'] = {'E_delta_is_zero': float(np.abs(mean_delta).max()),
                  'E||delta||^2_exact': E_norm2, 'diag_sum_claimed_form': diag, 'cross_terms': cross,
                  'logit_space_closed_form_sum_Var': float(var_v.sum()),
                  'diag_over_exact': diag / E_norm2,
                  'claim_diag_is_lower_bound_holds_here': bool(diag <= E_norm2 + 1e-12)}
# 반례 탐색(고정 격자, 난수 없음): 학생 p와 교사 분산 구조를 바꿔 diag > exact 인 경우 존재 확인
cases = []
for pp in ([0.9, 0.05, 0.05, 0.0 + 1e-9], [0.97, 0.01, 0.01, 0.01], [0.25] * 4, [0.55, 0.15, 0.15, 0.15]):
    pp = np.array(pp) / np.sum(pp)
    gl = E - pp
    # 두 r(확률 1/2)이 토큰 (0,1) 사이에서 질량을 맞바꿈, 그리고 (1,2) 사이
    for pair in ((0, 1), (1, 2), (2, 3)):
        a, b = pair
        T0 = np.full(4, 0.25); T1 = np.full(4, 0.25)
        T0[a] += 0.2; T0[b] -= 0.2; T1[a] -= 0.2; T1[b] += 0.2
        pr = np.array([0.5, 0.5]); pb = pr[0] * T0 + pr[1] * T1
        d0 = -(T0 @ gl) + (pb @ gl); d1 = -(T1 @ gl) + (pb @ gl)
        ex = float(0.5 * d0 @ d0 + 0.5 * d1 @ d1)
        vv = np.array([0.5 * (T0[v] - pb[v]) ** 2 + 0.5 * (T1[v] - pb[v]) ** 2 for v in range(4)])
        dg = float(sum(vv[v] * (gl[v] @ gl[v]) for v in range(4)))
        cases.append({'p_student': [round(float(x), 4) for x in pp], 'swap_tokens': list(pair),
                      'exact': ex, 'diag_form': dg, 'diag_over_exact': dg / ex})
out['2_prop1_counterexamples'] = {'cases': cases,
                                  'diag_exceeds_exact_in_any_case': any(c['diag_form'] > c['exact'] + 1e-12 for c in cases),
                                  'diag_below_exact_in_any_case': any(c['diag_form'] < c['exact'] - 1e-12 for c in cases)}

# ---------------------------------------------------------------- 3. MI vs Var 단조성
# 두 교사 설정 A, B: 같은 r 분포. Var 합은 A>B 인데 MI는 A<B 가 되는 예 (희귀 토큰이 MI를 키움)
def mi_and_var(T0, T1):
    pr = np.array([0.5, 0.5]); pb = pr[0] * np.array(T0) + pr[1] * np.array(T1)
    mi = sum(pr[i] * kl(t, pb) for i, t in enumerate((np.array(T0), np.array(T1))))
    var = float(sum(0.5 * (T0[v] - pb[v]) ** 2 + 0.5 * (T1[v] - pb[v]) ** 2 for v in range(len(pb))))
    return float(mi), var
A_ = mi_and_var([0.52, 0.48], [0.48, 0.52])   # 큰 토큰들 사이의 작은 이동
# 더 확실한 쌍: B는 희귀 토큰의 비율이 크게 변함(10배)
B_ = mi_and_var([0.9899, 0.0100, 0.0001], [0.9899, 0.0001, 0.0100])
out['3_MI_vs_Var'] = {'setting_A(MI, sumVar)': A_, 'setting_B(MI, sumVar)': B_,
                      'A_has_larger_sumVar': A_[1] > B_[1], 'B_has_larger_MI': B_[0] > A_[0],
                      'monotone_claim_counterexample': (A_[1] > B_[1]) and (B_[0] > A_[0])}

# ---------------------------------------------------------------- 4. 식 15 vs 식 16 vs 코드
def eq15(w, A, eps):            # 식 15: A * clip(w)
    return A * np.clip(w, 1 - eps, 1 + eps)
def eq16(w, A, eps):            # 식 16 (PPO 형식): min(w A, clip(w) A)
    return np.minimum(w * A, np.clip(w, 1 - eps, 1 + eps) * A)
def code(w, A, eps, lam):       # Alg. 1 줄 17 / 공개 코드 _build_stgca_advantages
    return A * ((1 - lam) + lam * np.clip(w, 1 - eps, 1 + eps))
ws = np.array([0.1, 0.5, 0.8, 1.0, 1.2, 2.0, 5.0])
tab = {}
for A in (+1.0, -1.0):
    tab[f'A={A:+.0f}'] = {'w': ws.tolist(), 'eq15': eq15(ws, A, .2).tolist(), 'eq16': eq16(ws, A, .2).tolist(),
                          'code_lam0.5': code(ws, A, .2, .5).tolist(), 'code_lam0': code(ws, A, .2, 0.0).tolist()}
out['4_eq15_eq16_code'] = tab
out['4_note'] = ('식 16은 A>0에서 w<0.8이면 클립되지 않고(wA), A<0에서 w>1.2이면 클립되지 않는다(wA). 식 15/Alg.1/코드는 항상 클립. '
                 '코드의 weights = exp(sign(A)*(log P_T - log P_S)) 이며 sign(0)=0이라 A=0이면 가중 1.')

# ---------------------------------------------------------------- 5. 한 토큰 소프트맥스: 기댓값 갱신 비교
# 어휘 4, 정답 토큰=0. 로짓 공간 기울기 u_y = e_y - pi. GRPO(모집단 형태): A(y)=(R-mu)/sigma.
pi = np.array([0.4, 0.3, 0.2, 0.1])
R = np.array([1.0, 0, 0, 0])
mu = float(pi @ R); sd = float(np.sqrt(pi @ (R - mu) ** 2)); A = (R - mu) / sd
U = np.eye(4) - pi
def expected_update(mult):
    return sum(pi[y] * A[y] * mult[y] * U[y] for y in range(4))
g_grpo = expected_update(np.ones(4))
gradJ = sum(pi[y] * R[y] * U[y] for y in range(4))  # 참 정책 기울기(로짓 공간)
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
def mult_from_teacher(PTd, eps=0.2, lam=1.0):
    w = np.where(A > 0, PTd / pi, pi / PTd)  # sign(A)=+1: P_T/P_S, -1: P_S/P_T
    return (1 - lam) + lam * np.clip(w, 1 - eps, 1 + eps), w
res5 = {'pi': pi.tolist(), 'A': A.tolist(), 'cos(GRPO,gradJ)': cos(g_grpo, gradJ)}
teachers = {'teacher_boosts_correct_token(GT answer)': np.array([0.70, 0.10, 0.10, 0.10]),
            'teacher_neutral': pi.copy(),
            'teacher_misreads_r(boosts_wrong_token_1)': np.array([0.10, 0.70, 0.10, 0.10])}
for name, PTd in teachers.items():
    for lam in (1.0, 0.5):
        m, w = mult_from_teacher(PTd, lam=lam)
        gr = expected_update(m)
        res5[f'{name}|lam={lam}'] = {'raw_w': w.round(3).tolist(), 'multiplier': m.round(3).tolist(),
                                     'cos_to_GRPO_update': cos(gr, g_grpo), 'cos_to_gradJ': cos(gr, gradJ),
                                     'norm_ratio_to_GRPO': float(np.linalg.norm(gr) / np.linalg.norm(g_grpo)),
                                     'sign_of_each_token_advantage_preserved': bool(np.all(np.sign(A * m) == np.sign(A)))}
# r 의존성: 같은 표본과 같은 A에서 r=정답 토큰 0 vs r=토큰 1일 때 갱신 벡터가 다르다(Theorem 5(i)의 '방향' 주장 점검)
m0, _ = mult_from_teacher(np.array([0.70, 0.10, 0.10, 0.10]))
m1, _ = mult_from_teacher(np.array([0.10, 0.70, 0.10, 0.10]))
res5['update_differs_by_r'] = {'cos_between_updates(r=0 vs r=1)': cos(expected_update(m0), expected_update(m1)),
                               'max_abs_diff': float(np.abs(expected_update(m0) - expected_update(m1)).max())}
out['5_one_token_bandit'] = res5

# ---------------------------------------------------------------- 6. Theorem 4 (식 34, 37): 결합분포로 검산
# r in {0,1}, 토큰 y1,y2 in {0,1}. 임의의 고정 결합분포.
rng_tab = np.array([[[0.10, 0.05], [0.04, 0.06]],   # r=0: [y1][y2]
                    [[0.05, 0.12], [0.20, 0.38]]])  # r=1
rng_tab = rng_tab / rng_tab.sum()
Pjoint = lambda r, y1, y2: rng_tab[r, y1, y2]
P_y1 = lambda y1: rng_tab[:, y1, :].sum()
P_r = lambda r: rng_tab[r].sum()
P_y1_given_r = lambda y1, r: rng_tab[r, y1, :].sum() / P_r(r)
P_r_given_y1 = lambda r, y1: rng_tab[r, y1, :].sum() / P_y1(y1)
P_y2_given_y1 = lambda y2, y1: rng_tab[:, y1, y2].sum() / P_y1(y1)
P_y2_given_r_y1 = lambda y2, r, y1: rng_tab[r, y1, y2] / rng_tab[r, y1, :].sum()
P_r_given_y1y2 = lambda r, y1, y2: rng_tab[r, y1, y2] / rng_tab[:, y1, y2].sum()
errs = []
for r in (0, 1):
    for y1 in (0, 1):
        for y2 in (0, 1):
            w1 = P_y1_given_r(y1, r) / P_y1(y1)
            w2 = P_y2_given_r_y1(y2, r, y1) / P_y2_given_y1(y2, y1)
            b1 = P_r_given_y1(r, y1) / P_r(r)
            b2 = P_r_given_y1y2(r, y1, y2) / P_r_given_y1(r, y1)
            tele = P_r_given_y1y2(r, y1, y2) / P_r(r)
            errs += [abs(w1 - b1), abs(w2 - b2), abs(w1 * w2 - tele)]
out['6_theorem4_bayes_identity'] = {'max_abs_err_over_all_(r,y1,y2)': max(errs),
                                    'note': '참 조건분포를 쓰면 항등식이 정확히 성립. 논문의 가정 1(모델이 참 조건분포를 근사)이 깨지는 정도만큼 w_t는 베이즈 갱신비에서 벗어난다'}
# 증거비의 로그 합(식 37)은 sequence-level로 telescoping: sum_t Delta_t = log P(r|x,y)/P(r|x) -> 정답 r이 확률 0.01일 때 상한 예
out['6_note_sum_delta_bound'] = {'if_P(r|x)=0.01_and_P(r|x,y)=1': 'sum_t Delta_t = ln(100)=%.3f nats' % float(np.log(100))}

# ---------------------------------------------------------------- 7. 추가 계산량(갱신 단계)
# 활성화 체크포인팅을 쓰는 갱신: 순전파 2N + 재계산 2N + 역전파 4N = 8N FLOPs/토큰, 교사 순전파는 +2N (prompt에 참조해를 붙여 더 김)
extra = 2.0 / 8.0
out['7_update_flops'] = {'extra_teacher_forward_over_update_phase_with_grad_ckpt': extra,
                         'extra_over_update_phase_without_ckpt(6N)': 2.0 / 6.0,
                         'note': '롤아웃(생성)과 평가 비용은 별도. 논문은 "롤아웃이 지배하므로 무시할 만하다"고만 쓰고 시간·토큰 수를 보고하지 않음. 교사 입력은 참조해(정답 문자열)가 앞에 붙어 학생 입력보다 길다'}

json.dump(out, open(os.path.join(HERE, 'derivation_results.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ('1_theorem1', '2_prop1', '2_prop1_counterexamples', '3_MI_vs_Var', '5_one_token_bandit', '6_theorem4_bayes_identity')}, ensure_ascii=False, indent=1))
