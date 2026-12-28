"""토큰별 시그모이드 적합(식 1)을 직접 구현한 작은 적합기. 공식 코드를 쓰지 않는다.
loss_i(a) ~ end + delta * (1 - sigmoid(lam * (a - tau))), 축은 [0,1]로 정규화해 적합한다."""
import numpy as np
import torch


def fit_sigmoids(x, Y, epochs=3000, lr=0.03, tau_lo=-0.5, tau_hi=1.5, seed=0):
    """x: (n,), Y: (N, n). 반환: tau, lam, delta, start, end, r2 (축 원래 단위)."""
    torch.manual_seed(seed)
    x = np.asarray(x, dtype=np.float64)
    x0, rng = x.min(), x.max() - x.min()
    xs = torch.tensor((x - x0) / rng, dtype=torch.float32)[None, :]
    Yt = torch.tensor(Y, dtype=torch.float32)
    N, n = Yt.shape
    e = 3
    ys = torch.tensor(np.stack([
        np.convolve(r, np.ones(3) / 3, mode="same") for r in Y]), dtype=torch.float32)
    start0 = ys[:, :e].mean(1, keepdim=True)
    end0 = ys[:, -e:].mean(1, keepdim=True)
    d0 = start0 - end0
    prog = (start0 - ys) / torch.where(d0.abs() > 1e-6, d0, torch.full_like(d0, 1e-6))
    crossed = prog >= 0.5
    first = crossed.float().argmax(1)
    has = crossed.any(1)
    tau0 = torch.where(has, xs[0, first], torch.full((N,), 1.2))[:, None]
    u = ((tau0 - tau_lo) / (tau_hi - tau_lo)).clamp(1e-3, 1 - 1e-3)
    u_p = torch.nn.Parameter(torch.log(u / (1 - u)))
    lam_p = torch.nn.Parameter(torch.full((N, 1), 2.5))  # softplus^-1(10) ~ 10
    s_p = torch.nn.Parameter(start0.clone())
    e_p = torch.nn.Parameter(end0.clone())
    opt = torch.optim.Adam([u_p, lam_p, s_p, e_p], lr=lr)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        lam = torch.nn.functional.softplus(lam_p) + 1e-3
        tau = tau_lo + (tau_hi - tau_lo) * torch.sigmoid(u_p)
        pred = e_p + (s_p - e_p) * (1 - torch.sigmoid(lam * (xs - tau)))
        loss = ((pred - Yt) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        lam = torch.nn.functional.softplus(lam_p) + 1e-3
        tau = tau_lo + (tau_hi - tau_lo) * torch.sigmoid(u_p)
        pred = e_p + (s_p - e_p) * (1 - torch.sigmoid(lam * (xs - tau)))
        rss = ((pred - Yt) ** 2).sum(1)
        tss = ((Yt - Yt.mean(1, keepdim=True)) ** 2).sum(1)
        r2 = 1 - rss / tss.clamp_min(1e-8)
    out = dict(
        tau=tau.numpy().ravel() * rng + x0, lam=lam.numpy().ravel() / rng,
        delta=(s_p - e_p).detach().numpy().ravel(), start=s_p.detach().numpy().ravel(),
        end=e_p.detach().numpy().ravel(), r2=r2.numpy().ravel())
    return out
