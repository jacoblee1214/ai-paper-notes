"""Progressive Distillation(Salimans & Ho, ICLR 2022)의 최소 구현. 학습 없는 순전파판(CPU, float64).

무작위 초기화한 작은 잡음 예측기(차원 16, 은닉 64)를 교사로 두고, 논문 알고리즘 2의 목표 x̃(식 43)와
공식 코드(google-research/diffusion_distillation)의 같은 계산을 구현해 결정적 항등식만 확인한다.
학습, 가중치 갱신, 데이터셋, 표본 평균(몬테카를로)은 없다. 기댓값이 필요한 곳은 닫힌 식(가우스 데이터)을 쓴다.

구성
  1. 스케줄: logsnr 코사인 일정(공식 코드의 ±20 절단 / 논문의 이상형), VP 계수 alpha, sigma
  2. 매개화 변환: x, eps, v, both 사이의 항등식 (논문 §4, 부록 D)
  3. 교사 후보: TinyDenoiser(무작위 MLP), GaussTeacher(가우스 데이터의 정확한 x̂)
  4. DDIM 한 스텝(식 7, 8, 공식 코드 형태), 교사 두 스텝, 증류 목표 x̃(식 43), 학생 한 스텝
  5. 손실 가중(식 9 이후): 상수, SNR, 절단 SNR, SNR+1(v-mse)과 시간 격자 위의 밀도
  6. 시간 격자, 스텝 절반 스케줄, 갱신 수·교사 평가 수 산술
  7. 가우스 닫힌 식: N스텝 DDIM의 출력 분산, 증류 사다리(학생이 교사 두 스텝과 정확히 같음)

실행: python minimal_impl.py  -> minimal_impl_results.json
"""
import json
import math
from pathlib import Path

import torch

torch.set_default_dtype(torch.float64)

LOGSNR_MIN, LOGSNR_MAX = -20.0, 20.0  # 공식 코드 config의 train/eval_logsnr_schedule


# ---------------------------------------------------------------- 1. 스케줄
def logsnr_cosine(u, logsnr_min=LOGSNR_MIN, logsnr_max=LOGSNR_MAX):
    """공식 코드 schedules._logsnr_schedule_cosine. u=0 -> logsnr_max, u=1 -> logsnr_min.
    phi = a*u + b 가 u에 선형이고 logsnr = -2 log tan(phi). 절단이 없으면 alpha = cos(pi u / 2)와 같다."""
    b = math.atan(math.exp(-0.5 * logsnr_max))
    a = math.atan(math.exp(-0.5 * logsnr_min)) - b
    u = torch.as_tensor(u)
    return -2.0 * torch.log(torch.tan(a * u + b))


def logsnr_ideal(u):
    """논문의 코사인 일정 alpha_t = cos(pi t / 2), VP. 0 < u < 1에서만 유한."""
    u = torch.as_tensor(u)
    return -2.0 * torch.log(torch.tan(0.5 * math.pi * u))


def alpha_sigma(logsnr):
    """VP: alpha^2 = sigmoid(logsnr), sigma^2 = sigmoid(-logsnr)."""
    logsnr = torch.as_tensor(logsnr)
    return torch.sqrt(torch.sigmoid(logsnr)), torch.sqrt(torch.sigmoid(-logsnr))


def bc(v, like):
    """(B,)를 like의 (B, ...)에 맞게 오른쪽에 차원을 붙인다."""
    v = torch.as_tensor(v)
    while v.dim() < like.dim():
        v = v.unsqueeze(-1)
    return v


# ---------------------------------------------------------------- 2. 매개화 변환
def x_from_eps(z, eps, logsnr):
    a, s = alpha_sigma(bc(logsnr, z))
    return (z - s * eps) / a


def eps_from_x(z, x, logsnr):
    a, s = alpha_sigma(bc(logsnr, z))
    return (z - a * x) / s


def v_from_x_eps(x, eps, logsnr):
    a, s = alpha_sigma(bc(logsnr, x))
    return a * eps - s * x


def x_from_v(z, v, logsnr):
    a, s = alpha_sigma(bc(logsnr, z))
    return a * z - s * v


def eps_from_v(z, v, logsnr):
    a, s = alpha_sigma(bc(logsnr, z))
    return s * z + a * v


def v_from_x(z, x, logsnr):
    """v = (alpha z - x)/sigma (z = alpha x + sigma eps를 대입한 형태)."""
    a, s = alpha_sigma(bc(logsnr, z))
    return (a * z - x) / s


def merge_x_eps(z, x_out, eps_out, logsnr):
    """논문 §4 두 번째 선택지: x̂ = sigma^2 x̃ + alpha (z - sigma ε̃). 공식 코드 mean_type='both'."""
    a, s = alpha_sigma(bc(logsnr, z))
    return s**2 * x_out + a * (z - s * eps_out)


def run_model(raw, mean_type, z, logsnr, clip_x=False):
    """공식 코드 Model._run_model: 신경망 원출력 -> {model_x, model_eps, model_v}."""
    if mean_type == "x":
        x = raw
    elif mean_type == "eps":
        x = x_from_eps(z, raw, logsnr)
    elif mean_type == "v":
        x = x_from_v(z, raw, logsnr)
    elif mean_type == "both":
        xo, eo = torch.chunk(raw, 2, dim=-1)
        x = merge_x_eps(z, xo, eo, logsnr)
    else:
        raise ValueError(mean_type)
    if clip_x:
        x = torch.clamp(x, -1.0, 1.0)
    eps = eps_from_x(z, x, logsnr)
    v = v_from_x_eps(x, eps, logsnr)
    return {"model_x": x, "model_eps": eps, "model_v": v}


# ---------------------------------------------------------------- 3. 교사
class TinyDenoiser:
    """무작위 초기화 MLP 잡음 예측기. 학습하지 않는다. (z, logsnr) -> 원출력. 시드로 완전히 결정된다."""

    def __init__(self, dim=16, hidden=64, mean_type="x", seed=0, scale=0.7):
        g = torch.Generator().manual_seed(seed)
        self.dim, self.hidden, self.mean_type = dim, hidden, mean_type
        n_in = dim + 3
        n_out = 2 * dim if mean_type == "both" else dim
        self.w1 = torch.randn(n_in, hidden, generator=g) / math.sqrt(n_in)
        self.b1 = 0.1 * torch.randn(hidden, generator=g)
        self.w2 = scale * torch.randn(hidden, hidden, generator=g) / math.sqrt(hidden)
        self.b2 = 0.1 * torch.randn(hidden, generator=g)
        self.w3 = scale * torch.randn(hidden, n_out, generator=g) / math.sqrt(hidden)

    def raw(self, z, logsnr):
        logsnr = bc(logsnr, z).expand(z.shape[0], 1)
        a, s = alpha_sigma(logsnr)
        feat = torch.cat([z, logsnr / 10.0, a, s], dim=-1)
        h = torch.tanh(feat @ self.w1 + self.b1)
        h = torch.tanh(h @ self.w2 + self.b2)
        return h @ self.w3

    def run(self, z, logsnr, clip_x=False):
        return run_model(self.raw(z, logsnr), self.mean_type, z, logsnr, clip_x)


class GaussTeacher:
    """데이터가 N(0, s2 I)일 때의 정확한 x̂ = E[x | z] = alpha s2 z / (alpha^2 s2 + sigma^2). 닫힌 식."""

    def __init__(self, s2=0.25):
        self.s2 = s2

    def run(self, z, logsnr, clip_x=False):
        a, s = alpha_sigma(bc(logsnr, z))
        x = a * self.s2 * z / (a**2 * self.s2 + s**2)
        eps = eps_from_x(z, x, logsnr)
        return {"model_x": x, "model_eps": eps, "model_v": v_from_x_eps(x, eps, logsnr)}


# ---------------------------------------------------------------- 4. DDIM과 증류 목표
def ddim_from_x_eps(x, eps, logsnr_s):
    """공식 코드 ddim_step의 갱신: z_s = alpha_s x̂ + sigma_s ε̂."""
    a_s, s_s = alpha_sigma(bc(logsnr_s, x))
    return a_s * x + s_s * eps


def ddim_eq7(z, x, logsnr_t, logsnr_s):
    """논문 식 7: z_s = alpha_s x̂ + sigma_s (z_t - alpha_t x̂)/sigma_t."""
    a_t, s_t = alpha_sigma(bc(logsnr_t, z))
    a_s, s_s = alpha_sigma(bc(logsnr_s, z))
    return a_s * x + s_s * (z - a_t * x) / s_t


def ddim_eq8(z, x, logsnr_t, logsnr_s):
    """논문 식 8: z_s = e^{(λt-λs)/2} (alpha_s/alpha_t) z_t + (1 - e^{(λt-λs)/2}) alpha_s x̂."""
    a_t, _ = alpha_sigma(bc(logsnr_t, z))
    a_s, _ = alpha_sigma(bc(logsnr_s, z))
    r = torch.exp(0.5 * (bc(logsnr_t, z) - bc(logsnr_s, z)))
    return r * (a_s / a_t) * z + (1 - r) * a_s * x


def ddim_step(teacher, z, logsnr_t, logsnr_s, final=False):
    """교사 한 스텝. final=True면 공식 코드처럼 x̂를 그대로 돌려준다(i == 0, s = 0)."""
    out = teacher.run(z, logsnr_t, clip_x=False)
    if final:
        return out["model_x"]
    return ddim_from_x_eps(out["model_x"], out["model_eps"], logsnr_s)


def teacher_two_steps(teacher, z_t, u, N, schedule=logsnr_cosine):
    """알고리즘 2: t -> t - 0.5/N -> t - 1/N, 교사 DDIM 두 번.
    반환: z_s(두 스텝 결과), x̂ at mid (공식 코드가 i == 0에서 쓰는 값), logsnr 세 개."""
    B = z_t.shape[0]
    u = torch.as_tensor(u).expand(B)
    l_t = schedule(u)
    l_m = schedule(u - 0.5 / N)
    l_s = schedule(u - 1.0 / N)
    o1 = teacher.run(z_t, l_t)
    z_m = ddim_from_x_eps(o1["model_x"], o1["model_eps"], l_m)
    o2 = teacher.run(z_m, l_m)
    z_s = ddim_from_x_eps(o2["model_x"], o2["model_eps"], l_s)
    return z_s, o2["model_x"], (l_t, l_m, l_s)


def target_eq43(z_t, z_s, l_t, l_s):
    """식 43: x̃ = (z_s - (sigma_s/sigma_t) z_t) / (alpha_s - (sigma_s/sigma_t) alpha_t)."""
    a_t, s_t = alpha_sigma(bc(l_t, z_t))
    a_s, s_s = alpha_sigma(bc(l_s, z_t))
    r = s_s / s_t
    return (z_s - r * z_t) / (a_s - r * a_t)


def target_repo(z_t, z_s, l_t, l_s):
    """공식 코드: stdv_frac = exp(0.5 (softplus(λt) - softplus(λs))) = sigma_s/sigma_t."""
    a_t = bc(torch.sqrt(torch.sigmoid(l_t)), z_t)
    a_s = bc(torch.sqrt(torch.sigmoid(l_s)), z_t)
    frac = bc(torch.exp(0.5 * (torch.nn.functional.softplus(l_t) - torch.nn.functional.softplus(l_s))), z_t)
    return (z_s - frac * z_t) / (a_s - frac * a_t)


def target_sin_form(z_t, z_s, l_t, l_s):
    """같은 값의 다른 꼴: x̃ = (sigma_t z_s - sigma_s z_t) / sin(phi_t - phi_s). 분모가 스텝 각도 δ.
    phi = arctan(sigma/alpha). 큰 N에서 분모가 작아 수치 조건이 나빠지는 이유가 보인다."""
    a_t, s_t = alpha_sigma(bc(l_t, z_t))
    a_s, s_s = alpha_sigma(bc(l_s, z_t))
    phi_t, phi_s = torch.atan2(s_t, a_t), torch.atan2(s_s, a_s)
    return (s_t * z_s - s_s * z_t) / torch.sin(phi_t - phi_s)


def distill_target(teacher, z_t, i, N, schedule=logsnr_cosine, special_last=True):
    """공식 코드 training_losses의 증류 분기. i는 0..N-1, 학생 시각 u=(i+1)/N.
    i == 0이면 s = 0이라 식 43 대신 교사 두 번째 스텝의 x̂를 그대로 쓴다(special_last)."""
    u = (i + 1.0) / N
    z_s, x_mid, (l_t, _, l_s) = teacher_two_steps(teacher, z_t, torch.as_tensor(u), N, schedule)
    x_tilde = target_repo(z_t, z_s, l_t, l_s)
    if special_last and i == 0:
        x_tilde = x_mid
    return x_tilde, z_s, l_t, l_s


def student_one_step(x_tilde, z_t, l_t, l_s):
    """학생 DDIM 한 스텝: 예측이 정확히 x̃일 때 z_s."""
    return ddim_eq7(z_t, x_tilde, l_t, l_s)


# ---------------------------------------------------------------- 5. 손실 가중
def loss_terms(x_hat, x_target, z, logsnr):
    """x, eps, v 공간의 제곱오차(차원 평균). 목표의 eps, v는 z와 x_target에서 정해진다(공식 코드)."""
    eps_t = eps_from_x(z, x_target, logsnr)
    eps_h = eps_from_x(z, x_hat, logsnr)
    v_t = v_from_x_eps(x_target, eps_t, logsnr)
    v_h = v_from_x_eps(x_hat, eps_h, logsnr)
    ms = lambda a, b: ((a - b) ** 2).mean(dim=-1)
    return {"x": ms(x_hat, x_target), "eps": ms(eps_h, eps_t), "v": ms(v_h, v_t)}


def weighted_loss(terms, weight_type):
    """공식 코드 mean_loss_weight_type: constant, snr, snr_trunc, v_mse."""
    if weight_type == "constant":
        return terms["x"]
    if weight_type == "snr":
        return terms["eps"]
    if weight_type == "snr_trunc":
        return torch.maximum(terms["x"], terms["eps"])
    if weight_type == "v_mse":
        return terms["v"]
    raise ValueError(weight_type)


def weight_fn(weight_type, logsnr):
    """식 (2)의 w(λ): ||x - x̂||^2 앞의 계수. 상수 1, SNR e^λ, 절단 max(e^λ, 1), SNR+1 = 1 + e^λ."""
    snr = torch.exp(torch.as_tensor(logsnr))
    return {"constant": torch.ones_like(snr), "snr": snr, "snr_trunc": torch.clamp(snr, min=1.0), "v_mse": 1.0 + snr}[weight_type]


def lambda_density_cosine(logsnr):
    """u ~ U[0,1], logsnr = -2 log tan(pi u/2)일 때 logsnr의 밀도 p(λ) = |du/dλ| = sech(λ/2)/(2 pi)."""
    return 1.0 / (2.0 * math.pi * torch.cosh(torch.as_tensor(logsnr) / 2.0))


def effective_weight(weight_type, logsnr):
    """x-오차에 대한 유효 가중 w(λ) p(λ): 가중 w에 일정이 만드는 밀도 p(λ)를 곱한 것(상수는 미정).
    논문 그림 2 오른쪽이 같은 양인지는 확인하지 못했다(그 곡선은 고 SNR에서 포화하고 이 값은 e^{λ/2}로 늘어난다)."""
    return weight_fn(weight_type, logsnr) * lambda_density_cosine(logsnr)


# ---------------------------------------------------------------- 6. 격자와 비용 산술
def student_times(N):
    """학생이 평가되는 시각 u = i/N, i = 1..N (논문 알고리즘 2의 Cat[1..N])."""
    return [i / N for i in range(1, N + 1)]


def halving_schedule(N0, N_end=1):
    """N0, N0/2, ..., N_end."""
    out, n = [N0], N0
    while n > N_end:
        assert n % 2 == 0
        n //= 2
        out.append(n)
    return out


def updates_per_student(N, base=50_000, last_two=100_000):
    """§5.2: 학생이 2스텝, 1스텝이면 10만 번, 나머지는 5만 번 갱신."""
    return last_two if N <= 2 else base


def distillation_cost(N0, N_end=1, batch=128):
    """학생 N0/2, ..., N_end를 차례로 만드는 총 갱신 수와 교사 순전파 수(갱신당 2개 x 배치)."""
    students = halving_schedule(N0, N_end)[1:]
    updates = sum(updates_per_student(n) for n in students)
    return {
        "N0": N0, "N_end": N_end, "students": len(students), "updates": updates,
        "teacher_forwards": 2 * updates * batch, "student_fwd_bwd": updates * batch,
    }


def update_units(cost, fwd_frac=1.0 / 3.0):
    """학생 순전파+역전파를 1로 두고 교사 순전파 2개를 fwd_frac 비용으로 센 갱신당 비용(가정: 순전파 = 1/3)."""
    return cost["updates"] * (1.0 + 2.0 * fwd_frac)


# ---------------------------------------------------------------- 7. 가우스 닫힌 식
def gauss_step_coeff(s2, l_t, l_s, final=False):
    """N(0, s2) 데이터, 정확한 x̂에서 DDIM 한 스텝이 z에 곱하는 계수(스칼라 선형).
    final이면 x̂ = alpha_t s2 z / V_t 의 계수."""
    a_t, s_t = alpha_sigma(torch.as_tensor(l_t))
    V = a_t**2 * s2 + s_t**2
    if final:
        return a_t * s2 / V
    a_s, s_s = alpha_sigma(torch.as_tensor(l_s))
    return (a_s * a_t * s2 + s_s * s_t) / V


def gauss_ddim_coeffs(N, s2, schedule=logsnr_cosine):
    """N스텝 DDIM의 스텝별 선형 계수 [c_N, ..., c_1] (t = 1 -> 0 순서, 마지막은 x̂ 출력)."""
    cs = []
    for i in range(N - 1, -1, -1):
        l_t = schedule(torch.tensor((i + 1.0) / N))
        l_s = schedule(torch.tensor(i / N))
        cs.append(gauss_step_coeff(s2, l_t, l_s, final=(i == 0)))
    return torch.stack(cs)


def gauss_output_variance(N, s2, schedule=logsnr_cosine):
    """z_1 ~ N(0,1)에서 시작한 N스텝 DDIM(정확한 x̂)의 출력 분산 = (계수의 곱)^2."""
    return torch.prod(gauss_ddim_coeffs(N, s2, schedule)) ** 2


def gauss_exact_ode_variance(s2):
    """확률 흐름 ODE를 정확히 풀면 출력 분산은 데이터 분산 s2와 같다(주변분포 보존)."""
    return torch.tensor(s2)


def gauss_distill_ladder(N0, s2, schedule=logsnr_cosine):
    """학생을 정확한 선형 함수로 가정한 증류 사다리(표본 없음).
    매 반복에서 교사의 스텝 쌍 (i, i-1)을 목표 x̃ = k z (식 43)로 압축하고, 학생 DDIM 한 스텝의 계수가
    교사 두 스텝의 곱과 같은지(상대 오차)를 센다. 반환: 반복별 최대 상대 오차, 최종 1스텝 총 계수, N0스텝 총 계수."""
    c = gauss_ddim_coeffs(N0, s2, schedule)  # 길이 N0, 순서 i = N0-1 ... 0
    N = N0
    errs = []
    while N > 1:
        Nn = N // 2
        new = []
        for j in range(Nn):
            i_t = N - 1 - 2 * j  # 교사 격자에서 이 학생 스텝이 시작하는 인덱스(= 학생 시각 (i_t+1)/N)
            c2 = c[2 * j] * c[2 * j + 1]
            l_t = schedule(torch.tensor((i_t + 1.0) / N))
            l_s = schedule(torch.tensor((i_t - 1.0) / N))
            a_t, s_t = alpha_sigma(l_t)
            a_s, s_s = alpha_sigma(l_s)
            r = s_s / s_t
            if i_t - 1 == 0:  # 마지막 스텝(s = 0): 교사의 출력이 x̂ 그대로이므로 목표는 x̂의 계수
                k = c2
                c_new = k
            else:
                k = (c2 - r) / (a_s - r * a_t)  # 식 43을 z에 선형인 경우로
                c_new = a_s * k + s_s * (1 - a_t * k) / s_t  # 학생 DDIM 한 스텝(식 7)
            errs.append(abs(float(c_new / c2 - 1)))
            new.append(c_new)
        c = torch.stack(new)
        N = Nn
    full = torch.prod(gauss_ddim_coeffs(N0, s2, schedule))
    return {"max_rel_err": max(errs), "one_step_coeff": float(c[0]), "N0_total_coeff": float(full)}


# ---------------------------------------------------------------- 결과 파일
def main():
    torch.manual_seed(0)
    out = {}
    # (a) 목표 x̃로 학생 한 스텝 = 교사 두 스텝, 교사 매개화 4종 x N
    d = 16
    z_t = torch.randn(4, d, generator=torch.Generator().manual_seed(1))
    rows = []
    for mt in ["x", "eps", "v", "both"]:
        T = TinyDenoiser(d, 64, mt, seed=3)
        for N in [1, 2, 4, 8, 64, 1024]:
            for i in [N - 1, max(N // 2, 1)]:
                x_t, z_s, l_t, l_s = distill_target(T, z_t, i, N, special_last=False)
                z_stu = student_one_step(x_t, z_t, l_t, l_s)
                rows.append({"mean_type": mt, "N": N, "i": i,
                             "max_abs_err": float((z_stu - z_s).abs().max())})
    out["student_equals_teacher_2step"] = {"max_abs_err": max(r["max_abs_err"] for r in rows), "n_cases": len(rows)}
    # (b) 큰 N에서 목표 x̃의 수치 조건(float32 대 float64)과 신호 크기
    out["target_conditioning"] = target_conditioning()
    # (c) 가우스 사다리
    lad = {}
    for N0 in [8, 64, 1024, 8192]:
        lad[str(N0)] = gauss_distill_ladder(N0, 0.25)
    out["gauss_ladder_s2_0.25"] = lad
    out["gauss_ddim_variance_ratio"] = {
        str(s2): {str(N): float(gauss_output_variance(N, s2) / s2) for N in [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 8192]}
        for s2 in [0.04, 0.25, 1.0]
    }
    # (d) 매개화별 예측 오차 증폭
    ls = torch.tensor([-20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0])
    a, s = alpha_sigma(ls)
    out["error_amplification"] = {
        "logsnr": ls.tolist(), "eps_to_x": (s / a).tolist(), "v_to_x": s.tolist(), "x_to_x": [1.0] * len(ls),
    }
    # (e) 비용 산술
    out["cost"] = {
        "cifar_to_1": distillation_cost(8192, 1, 128), "cifar_to_4": distillation_cost(8192, 4, 128),
        "imagenet_to_1": distillation_cost(1024, 1, 2048), "imagenet_to_4": distillation_cost(1024, 4, 2048),
    }
    Path(__file__).with_name("minimal_impl_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ["student_equals_teacher_2step", "gauss_ladder_s2_0.25"]}, indent=1))


def target_conditioning(dim=16, seeds=(3,), Ns=(4, 16, 64, 256, 1024, 4096, 8192)):
    """float32로 계산한 x̃가 float64 기준에서 얼마나 벗어나는지와, 신호 크기 |x̃ - x̂(z_t)|.
    교사는 무작위 MLP라 '신호'의 N 의존성은 매끄러운 함수 일반의 성질이지 실제 학습된 교사의 값이 아니다."""
    res = []
    for N in Ns:
        for sd in seeds:
            z64 = torch.randn(4, dim, generator=torch.Generator().manual_seed(7))
            T64 = TinyDenoiser(dim, 64, "x", seed=sd)
            i = N // 2  # 격자 중간 시각
            x64, _, l_t, l_s = distill_target(T64, z64, i, N, special_last=False)
            x_hat = T64.run(z64, l_t)["model_x"]
            sig = float((x64 - x_hat).abs().mean())
            # float32 경로: 같은 가중치와 입력을 float32로
            torch.set_default_dtype(torch.float32)
            try:
                T32 = TinyDenoiser.__new__(TinyDenoiser)
                T32.__dict__.update({k: (v.float() if torch.is_tensor(v) else v) for k, v in T64.__dict__.items()})
                x32, _, _, _ = distill_target(T32, z64.float(), i, N, special_last=False)
            finally:
                torch.set_default_dtype(torch.float64)
            rel = float((x32.double() - x64).abs().mean())
            delta = float(math.pi / 2 / N)  # 코사인 격자에서 스텝 각도 (절단 무시)
            res.append({"N": N, "delta": delta, "f32_abs_err": rel, "signal_abs": sig, "signal_over_err": sig / rel if rel > 0 else None})
    return res


if __name__ == "__main__":
    main()
