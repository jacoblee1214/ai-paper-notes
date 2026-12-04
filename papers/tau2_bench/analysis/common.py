"""공통 도구: 요약 파일 읽기, pass^k, 과제 단위 짝지은 부트스트랩, Holm, Wilson, Fisher.
입력은 analysis/extract.py가 만든 .scratch/compact/*.json (저장된 궤적의 보상 등). 모델 호출 없음."""
import glob, json
from math import comb
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPACT = ROOT / ".scratch" / "compact"
RNG = np.random.default_rng(20261205)
B = 20000

SHORT = {"gpt-4.1-2025-04-14": "gpt-4.1", "o4-mini-2025-04-16": "o4-mini",
         "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini", "claude-3-7-sonnet-20250219": "claude-3.7"}

AGENT_WRITE = {"suspend_line", "resume_line", "send_payment_request", "enable_roaming", "disable_roaming", "refuel_data"}
USER_WRITE = {"set_network_mode_preference", "toggle_airplane_mode", "reseat_sim_card", "toggle_data", "toggle_roaming",
              "toggle_data_saver_mode", "set_apn_settings", "reset_apn_settings", "toggle_wifi", "toggle_wifi_calling",
              "connect_vpn", "disconnect_vpn", "grant_app_permission", "reboot_device", "make_payment"}


def load_all():
    """key=(agent, domain, mode) -> dict(meta, tasks, sims). domain: airline/retail/telecom/telecom-workflow"""
    out = {}
    for f in sorted(glob.glob(str(COMPACT / "*.json"))):
        d = json.load(open(f))
        m = d["meta"]
        out[(SHORT[m["agent"] + ""] if m["agent"] in SHORT else m["agent"], m["domain"], m["mode"])] = d
    return out


def reward_matrix(d, task_ids=None):
    """과제 x 시행 보상 행렬 (과제 순서는 task_ids 또는 파일의 과제 순서)."""
    ids = task_ids or [t["id"] for t in d["tasks"]]
    idx = {t: i for i, t in enumerate(ids)}
    nt = max(s["trial"] for s in d["sims"]) + 1
    M = np.full((len(ids), nt), np.nan)
    for s in d["sims"]:
        if s["task_id"] in idx:
            M[idx[s["task_id"]], s["trial"]] = s["reward"]
    return ids, M


def passk_task(M, k):
    n = M.shape[1]
    c = np.round(M.sum(1)).astype(int)
    return np.array([comb(int(ci), k) / comb(n, k) for ci in c])


def passk(M, k):
    return float(passk_task(M, k).mean())


def boot_ci(x, B=B, rng=RNG, alpha=0.05):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def paired_boot(a, b, B=B, rng=RNG):
    """과제 단위 짝지은 차 a-b: 평균, 95% 구간, 양측 부트스트랩 p(분포의 0 쪽 꼬리 x2, 하한 1/(B+1))"""
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=float(max(p, 1 / (B + 1))), n=int(len(d)))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def wilson(x, n, z=1.959964):
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def n_subtasks(tid):
    core = tid.split("]", 1)[1].rsplit("[PERSONA", 1)[0]
    return len(core.split("|"))


def intent(tid):
    return tid[1:].split("]", 1)[0]


def persona(tid):
    return tid.rsplit("[PERSONA:", 1)[1].rstrip("]")
