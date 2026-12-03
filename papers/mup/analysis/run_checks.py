"""식 검산과 coord check 수치를 results.json으로 저장한다. 학습 없음(갱신 최대 4스텝), CPU, 스레드 1.

실행: python run_checks.py   (수 초에서 수십 초, 메모리 < 1 GB)
"""
import gc
import json
import math
from pathlib import Path

import torch

import minimal_impl as M

OUT = Path(__file__).with_name("results.json")
NS = [64, 128, 256, 512, 1024]
NS_TF = [64, 128, 256, 384]
ETA = {"adam": 0.01, "sgd": 0.02}


def exps():
    out = {}
    for table in ("SP", "T3", "T8", "T9"):
        for opt in M.OPTS:
            for kind in M.KINDS:
                a, b, c = M.abc_exponents(table, kind, opt)
                out[f"{table}/{opt}/{kind}"] = {"a": str(a), "b": str(b), "c": str(c),
                                                "a+b": str(a + b), "2a+c": str(2 * a + c), "a+c": str(a + c)}
    return out


def mlp_block():
    res = {}
    for table in ("SP", "T3"):
        for opt in M.OPTS:
            runs = {n: M.coord_trace(M._mlp_setup, n, 64, table, opt, ETA[opt], steps=4) for n in NS}
            pred = M.predict_exponents(table, opt)
            ent = {"widths": NS}
            for k, pk in (("h1", "d_h1"), ("h2", "d_h2"), ("f", "d_f")):
                ent[k] = {
                    "init_rms": [runs[n][0][k] for n in NS],
                    "init_slope": M.slope(NS, [runs[n][0][k] for n in NS]),
                    "delta_t1_rms": [runs[n][1][k][0] for n in NS],
                    "delta_t1_slope": M.slope(NS, [runs[n][1][k][0] for n in NS]),
                    "delta_t4_slope": M.slope(NS, [runs[n][1][k][3] for n in NS]),
                    "predicted_delta_exponent": str(pred[pk]),
                }
            ent["predicted_init_f_exponent"] = str(pred["init_f"])
            g = {n: M.init_grad_rms(n, 64, table, opt) for n in NS}
            ent["init_grad_slope"] = {k: M.slope(NS, [g[n][k] for n in NS]) for k in ("W1", "W2", "W3")}
            ent["predicted_grad_exponent"] = {k: str(v) for k, v in pred["grad"].items()}
            res[f"{table}/{opt}"] = ent
            gc.collect()
    return res


def tf_block():
    res = {}
    for table in ("SP", "T3"):
        for opt in M.OPTS:
            runs = {}
            for n in NS_TF:
                runs[n] = M.coord_trace(M._tf_setup, n, 64, table, opt, ETA[opt] if opt == "adam" else 0.1, steps=4)
                gc.collect()
            ent = {"widths": NS_TF}
            for k in ("emb", "att", "logits"):
                ent[k] = {
                    "init_slope": M.slope(NS_TF, [runs[n][0][k] for n in NS_TF]),
                    "delta_t1_rms": [runs[n][1][k][0] for n in NS_TF],
                    "delta_t1_slope": M.slope(NS_TF, [runs[n][1][k][0] for n in NS_TF]),
                    "delta_t4_slope": M.slope(NS_TF, [runs[n][1][k][3] for n in NS_TF]),
                }
            res[f"{table}/{opt}"] = ent
    return res


def table_equivalence():
    out = {}
    for opt in M.OPTS:
        for name, setup, n in (("mlp", M._mlp_setup, 48), ("transformer", M._tf_setup, 32)):
            trajs = {}
            for table in ("T3", "T8"):
                P, R, fwd, loss = setup(n, 1, table, opt, 0)
                st, fs = {}, []
                for _ in range(3):
                    o = fwd()
                    fs.append(torch.cat([v.detach().flatten() for v in o.values()]))
                    M.update(P, R, torch.autograd.grad(loss(o), list(P.values())), opt, ETA[opt], st)
                trajs[table] = torch.stack(fs)
            d = (trajs["T3"] - trajs["T8"]).abs().max().item()
            out[f"{name}/{opt}/T3_vs_T8_max_abs_diff"] = d
    return out


def attn_scale():
    return {str(d): {"correlated": M.qk_scale_stats(d, True), "independent": M.qk_scale_stats(d, False)}
            for d in (64, 128, 256, 512, 1024)}


def eps_check():
    out = {}
    eps0 = 3e-3
    for n in (64, 256, 1024):
        P, R, fwd, loss = M._mlp_setup(n, 64, "T3", "adam", 0)
        g = torch.autograd.grad(loss(fwd()), [P["W2"]])[0].abs()
        out[str(n)] = {"median_abs_grad_W2": float(g.median()),
                       "step_ratio_fixed_eps": float((g / (g + eps0)).median()),
                       "step_ratio_eps_over_fan_in": float((g / (g + eps0 * 64 / n)).median())}
    return out


def sp_vs_mup_base():
    d = {}
    for opt in M.OPTS:
        a = M.coord_trace(M._mlp_setup, 64, 64, "SP", opt, ETA[opt], steps=2)[1]
        b = M.coord_trace(M._mlp_setup, 64, 64, "T3", opt, ETA[opt], steps=2)[1]
        d[opt] = max(abs(a[k][i] - b[k][i]) for k in a for i in range(2))
    return d


if __name__ == "__main__":
    res = {
        "eta": ETA, "base_width": 64,
        "abc_exponents": exps(),
        "invariants": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in M.mup_invariants().items()},
        "mlp": mlp_block(),
        "transformer": tf_block(),
        "table_equivalence": table_equivalence(),
        "attention_scale": attn_scale(),
        "cost_arithmetic": {
            "gpt3_6.7B_tuning_over_pretrain": M.tuning_cost_ratio(40e6, 6.7e9, [(4e9, 350), (16e9, 117)], 300e9),
            "bert_large_by_params": M.tuning_cost_ratio(13e6, 350e6, [(1e5, 256)], 1e6),
            "bert_large_by_table6_speedup_22x": 256 * 1e5 / (22 * 1e6),
        },
        "eps": eps_check(),
        "clt_primer_alpha_star": {str(n): M.clt_primer(n) for n in (1, 4, 16, 64, 256, 1024, 4096)},
        "sp_equals_mup_at_base_width_max_abs_diff": sp_vs_mup_base(),
    }
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("saved", OUT)
