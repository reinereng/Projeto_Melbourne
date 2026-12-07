"""Balanço de incerteza com as entradas (Seção 4.12 do artigo).

Acrescenta à análise de incerteza_escura.py a incerteza das 11 variáveis de entrada (vazões, DBO, DQO,
amônia, NT e meteorologia), propagada pela lei de propagação de incertezas do GUM (JCGM 100:2008, 5.1.2):
    u2_ent,t = sum_i beta_i^2 u^2(x_i,t)
e reestima tau com variância conhecida d_t = u_E,t^2 + u2_ent,t + tau^2.
Também calcula a razão de confiabilidade lambda_i = 1 - mean(u_i^2)/Var(x_i) (diluição da regressão).

Uso: python incerteza_entradas.py   (a partir de artigo/resultados)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
AQUI = Path(__file__).resolve().parent
BASE = next(p for p in [AQUI.parent.parent / "disciplina/dados/Data-Melbourne_F_fixed.csv", AQUI / "Data-Melbourne_F_fixed.csv"] if p.exists())
SAIDA = AQUI / "incerteza_escura"; SAIDA.mkdir(exist_ok=True)

# ---------------------------------------------------------------- mesma preparação de incerteza_escura.py
D = pd.read_csv(BASE)
D.index = pd.to_datetime(D[["Year", "Month", "Day"]]); D = D.sort_index()
y = (D["Energy Consumption"] / 1000).to_numpy(); n = len(y); ntr = 1016
S = ["Average Inflow", "Average Outflow", "Ammonia", "Biological Oxygen Demand", "Chemical Oxygen Demand", "Total Nitrogen",
     "Average Temperature", "Maximum temperature", "Minimum temperature", "Average humidity", "Average wind speed"]
MET = ["Average Temperature", "Maximum temperature", "Minimum temperature", "Average humidity", "Average wind speed",
       "Maximum wind speed", "Average visibility"]
X_s = D[S].copy()
X_s.loc[D[MET].eq(0).all(axis=1), [c for c in S if c in MET]] = np.nan
X_s = X_s.fillna(X_s.iloc[:ntr].median())
ys = pd.Series(y, index=D.index)
gap = D.index.to_series().diff().dt.days.fillna(1).to_numpy()
doy = D.index.dayofyear.to_numpy(); dow = D.index.dayofweek.to_numpy()
cal = np.column_stack([f(2 * np.pi * k * doy / 365.25) for k in (1, 2) for f in (np.sin, np.cos)]
                      + [(dow == d).astype(float) for d in range(1, 7)])
hist = np.column_stack([ys.shift(k).to_numpy() for k in (1, 2, 3, 7)]
                       + [ys.shift(1).rolling(7).mean().to_numpy(), ys.shift(1).rolling(30).mean().to_numpy(), gap])


def stat(M):
    M = np.asarray(M, float); mu = np.nanmean(M[:ntr], 0); sd = np.nanstd(M[:ntr], 0); sd[sd == 0] = 1
    return mu, sd


def padr(M):
    mu, sd = stat(M); M = (np.asarray(M, float) - mu) / sd
    return np.where(np.isnan(M), 0.0, M)


Xraw_st = X_s.to_numpy(); sd_st = stat(Xraw_st)[1]
Xraw_lag = X_s.shift(1).to_numpy(); sd_lag = stat(Xraw_lag)[1]
Xst = padr(Xraw_st)
Xdy = padr(np.column_stack([hist, cal]))
Xds = np.column_stack([Xdy, padr(Xraw_lag)])
ok = np.arange(n) >= 30
GRADE = np.linspace(0.05, 90, 900)
rE = 0.015 / np.sqrt(3)                       # medidor de energia, cenário de referência

# ---------------------------------------------------------------- incertezas-padrão das entradas (cenário conservador)
# rel: fração do valor; abs: unidade da variável. Fontes e justificativa no artigo (Tabela tab:balanco).
U = {"Average Inflow": ("rel", 0.10), "Average Outflow": ("rel", 0.10),
     "Ammonia": ("rel", 0.10), "Biological Oxygen Demand": ("rel", 0.154), "Chemical Oxygen Demand": ("rel", 0.10),
     "Total Nitrogen": ("rel", 0.10),
     "Average Temperature": ("abs", 0.5), "Maximum temperature": ("abs", 0.5), "Minimum temperature": ("abs", 0.5),
     "Average humidity": ("abs", 5.0), "Average wind speed": ("abs", 1.8)}


def u_ent(Xraw, fator, lam_min=None):
    """Matriz n x 11 de incertezas-padrão das entradas na unidade original.
    lam_min: se dado, reduz u_i para que a confiabilidade no treino seja >= lam_min (o erro de medição não pode
    exceder a variância observada da própria série)."""
    M = np.column_stack([(fator * v * np.abs(Xraw[:, j]) if k == "rel" else np.full(n, fator * v))
                         for j, (k, v) in enumerate(U[c] for c in S)])
    if lam_min is not None:
        vx = np.nanvar(Xraw[:ntr], 0); mu2 = np.nanmean(M[:ntr] ** 2, 0)
        M = M * np.minimum(1, np.sqrt((1 - lam_min) * vx / mu2))
    return M


def post_beta(X, yc, dvar, s2=100.0 ** 2):
    W = 1 / dvar; P = X.T @ (X * W[:, None]) + np.eye(X.shape[1]) / s2; b = X.T @ (W * yc)
    L = np.linalg.cholesky(P); m = np.linalg.solve(P, b)
    logml = -0.5 * (np.sum(np.log(dvar)) + X.shape[1] * np.log(s2) + 2 * np.sum(np.log(np.diag(L)))
                    + np.sum(W * yc ** 2) - b @ m)
    return m, P, logml


def tau_post(Xt, yt, dknown):
    lp = np.array([post_beta(Xt, yt, dknown + t ** 2)[2] for t in GRADE]) + stats.halfcauchy.logpdf(GRADE, scale=10)
    w = np.exp(lp - lp.max()); w /= w.sum(); cdf = np.cumsum(w)
    return [GRADE[np.searchsorted(cdf, p)] for p in (0.025, 0.5, 0.975)]


linhas, contrib = [], []
for nome, X, Xraw, sd, cols in [("Estático (11 sensores do dia)", Xst, Xraw_st, sd_st, slice(1, 12)),
                                ("Dinâmico + 11 sensores", Xds, Xraw_lag, sd_lag, slice(1 + Xdy.shape[1], None))]:
    tr = np.ones(ntr, bool) if X is Xst else ok[:ntr]
    Xt = np.column_stack([np.ones(tr.sum()), X[:ntr][tr]]); yt = y[:ntr][tr]
    uE2 = (rE * yt) ** 2
    q0 = tau_post(Xt, yt, uE2)
    for fator, lmin, rot in [(1.0, None, "conservador"), (1.0, 0.5, "conservador, λ ≥ 0,5"),
                             (2.0, 0.5, "2 × conservador, λ ≥ 0,5")]:
        uX = u_ent(Xraw, fator, lmin)[:ntr][tr]
        uX = np.where(np.isnan(uX), 0, uX)
        # iteração: beta depende de tau e da variância das entradas; 3 passos bastam (variação < 0,01)
        uent2 = np.zeros(len(yt)); t = q0[1]
        for _ in range(3):
            m, _, _ = post_beta(Xt, yt, uE2 + uent2 + t ** 2)
            beta_orig = m[cols] / sd                            # coeficientes na unidade original
            uent2 = (uX ** 2) @ beta_orig ** 2
            q = tau_post(Xt, yt, uE2 + uent2); t = q[1]
        if fator == 1.0 and lmin is None:
            for j, c in enumerate(S):
                v = (uX[:, j] ** 2) * beta_orig[j] ** 2
                xv = Xraw[:ntr][tr][:, j]
                lam = 1 - np.nanmean(uX[:, j] ** 2) / np.nanvar(xv)
                contrib.append(dict(modelo=nome, variavel=c, tipo=U[c][0], u=U[c][1], beta=beta_orig[j],
                                    u_contrib=np.sqrt(np.mean(v)), var_contrib=np.mean(v), confiabilidade=lam))
        linhas.append(dict(modelo=nome, cenario=rot, tau_sem_entradas=q0[1], tau_lo_sem=q0[0], tau_hi_sem=q0[2],
                           u_energia_rms=np.sqrt(np.mean(uE2)), u_entradas_rms=np.sqrt(np.mean(uent2)),
                           tau_com_entradas=q[1], tau_lo=q[0], tau_hi=q[2],
                           I=q[1] ** 2 / (q[1] ** 2 + np.mean(uE2) + np.mean(uent2)),
                           frac_var_entradas=np.mean(uent2) / (q[1] ** 2 + np.mean(uE2) + np.mean(uent2))))

TB = pd.DataFrame(linhas); TB.to_csv(SAIDA / "balanco_entradas.csv", index=False)
TC = pd.DataFrame(contrib); TC.to_csv(SAIDA / "contribuicao_entradas.csv", index=False)
pd.set_option("display.width", 220)
print(TB.round(3).to_string(index=False)); print(TC.round(4).to_string(index=False))
