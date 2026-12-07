"""Incerteza escura e teto informacional do R² (Seção 4.13 do artigo).

Modelo aditivo (Thompson e Ellison, 2011; Merkatas et al., 2019; JCGM GUM-6:2020, C.2.3.1):
    y_t = x_t' beta + delta_t + eps_t,  eps_t ~ N(0, u_t^2) (medição),  delta_t ~ N(0, tau^2) (incerteza escura).
beta ~ N(0, 100^2 I) é integrado analiticamente; a posteriori de tau é obtida em grade, com priori meia-Cauchy(10).
u_t vem do erro máximo admitido para medidores de faturamento tipo 3 na NEM (±1,5%; NER, Tabela S7.4.3.1).

Saídas: resultados/incerteza_escura/*.csv e figuras/incerteza_escura.png, figuras/r2_teto_informacao.png.
Uso: python incerteza_escura.py   (a partir de artigo/resultados)
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.structural import UnobservedComponents

warnings.filterwarnings("ignore")
AQUI = Path(__file__).resolve().parent
BASE = next(p for p in [AQUI.parent.parent / "disciplina/dados/Data-Melbourne_F_fixed.csv", AQUI / "Data-Melbourne_F_fixed.csv"] if p.exists())
SAIDA = AQUI / "incerteza_escura"; SAIDA.mkdir(exist_ok=True)
FIG = AQUI.parent / "figuras"
rng = np.random.default_rng(2026)

# ------------------------------------------------------------------ dados e atributos
D = pd.read_csv(BASE)
D.index = pd.to_datetime(D[["Year", "Month", "Day"]]); D = D.sort_index()
y = (D["Energy Consumption"] / 1000).to_numpy(); n = len(y); ntr = 1016
S = ["Average Inflow", "Average Outflow", "Ammonia", "Biological Oxygen Demand", "Chemical Oxygen Demand", "Total Nitrogen",
     "Average Temperature", "Maximum temperature", "Minimum temperature", "Average humidity", "Average wind speed"]
MET = ["Average Temperature", "Maximum temperature", "Minimum temperature", "Average humidity", "Average wind speed",
       "Maximum wind speed", "Average visibility"]
X_s = D[S].copy()
X_s.loc[D[MET].eq(0).all(axis=1), [c for c in S if c in MET]] = np.nan       # falha meteorológica -> ausente
X_s = X_s.fillna(X_s.iloc[:ntr].median())
ys = pd.Series(y, index=D.index)
gap = D.index.to_series().diff().dt.days.fillna(1).to_numpy()
doy = D.index.dayofyear.to_numpy(); dow = D.index.dayofweek.to_numpy()
cal = np.column_stack([f(2 * np.pi * k * doy / 365.25) for k in (1, 2) for f in (np.sin, np.cos)]
                      + [(dow == d).astype(float) for d in range(1, 7)])
hist = np.column_stack([ys.shift(k).to_numpy() for k in (1, 2, 3, 7)]
                       + [ys.shift(1).rolling(7).mean().to_numpy(), ys.shift(1).rolling(30).mean().to_numpy(), gap])


def padr(M):
    M = np.asarray(M, float); mu = np.nanmean(M[:ntr], 0); sd = np.nanstd(M[:ntr], 0); sd[sd == 0] = 1
    M = (M - mu) / sd
    return np.where(np.isnan(M), 0.0, M)


Xst = padr(X_s.to_numpy())
Xdy = padr(np.column_stack([hist, cal]))
Xds = np.column_stack([Xdy, padr(X_s.shift(1).to_numpy())])
ok = np.arange(n) >= 30          # modelos dinâmicos: 30 registros de histórico
MOD = {"Estático (11 sensores do dia)": Xst, "Dinâmico (histórico + calendário)": Xdy, "Dinâmico + 11 sensores": Xds}
GRADE = np.linspace(0.05, 90, 900)


# ------------------------------------------------------------------ regressão bayesiana com u conhecido e tau livre
def post_beta(X, yc, dvar, s2=100.0 ** 2):
    """Posteriori de beta e log da verossimilhança marginal para y ~ N(X beta, diag(dvar)), beta ~ N(0, s2 I)."""
    W = 1 / dvar; P = X.T @ (X * W[:, None]) + np.eye(X.shape[1]) / s2; b = X.T @ (W * yc)
    L = np.linalg.cholesky(P); m = np.linalg.solve(P, b)
    logml = -0.5 * (np.sum(np.log(dvar)) + X.shape[1] * np.log(s2) + 2 * np.sum(np.log(np.diag(L)))
                    + np.sum(W * yc ** 2) - b @ m)
    return m, P, logml


def ajusta(X, r, escala=10.0):
    tr = ok[:ntr] if X is not Xst else np.ones(ntr, bool)
    Xt, yt = np.column_stack([np.ones(tr.sum()), X[:ntr][tr]]), y[:ntr][tr]; u2 = (r * yt) ** 2
    lp = np.array([post_beta(Xt, yt, u2 + t ** 2)[2] for t in GRADE]) + stats.halfcauchy.logpdf(GRADE, scale=escala)
    w = np.exp(lp - lp.max()); w /= w.sum(); cdf = np.cumsum(w)
    q = [GRADE[np.searchsorted(cdf, p)] for p in (0.025, 0.5, 0.975)]
    Xe = np.column_stack([np.ones(n - ntr), X[ntr:]]); ue2 = (r * y[ntr:]) ** 2; sims = []
    for t in rng.choice(GRADE, 400, p=w):
        m, P, _ = post_beta(Xt, yt, u2 + t ** 2)
        sims.append(Xe @ rng.multivariate_normal(m, np.linalg.inv(P)) + rng.normal(0, np.sqrt(ue2 + t ** 2)))
    sims = np.array(sims); lo, hi = np.percentile(sims, [2.5, 97.5], 0)
    m0, P0, _ = post_beta(Xt, yt, u2)
    pm0 = Xe @ m0; sd0 = np.sqrt(np.einsum("ij,jk,ik->i", Xe, np.linalg.inv(P0), Xe) + ue2)
    return dict(tau_med=q[1], tau_lo=q[0], tau_hi=q[2], u_med=np.median(r * yt), I=q[1] ** 2 / (q[1] ** 2 + np.mean(u2)),
                rmse_teste=np.sqrt(np.mean((sims.mean(0) - y[ntr:]) ** 2)),
                cobertura95=np.mean((y[ntr:] >= lo) & (y[ntr:] <= hi)),
                cobertura95_sem_tau=np.mean(np.abs(y[ntr:] - pm0) <= 1.96 * sd0)), (GRADE, w)


CEN = [("0,5%", 0.005), ("1%", 0.01), ("2%", 0.02),
       ("NER ±1,5% retangular", 0.015 / np.sqrt(3)), ("NER ±1,5% como incerteza-padrão", 0.015),
       ("1,5 × NER (2,25%)", 0.0225)]
linhas, POST = [], {}
for rot, r in CEN:
    for nome, X in MOD.items():
        o, post = ajusta(X, r); POST[(nome, rot)] = post
        linhas.append(dict(cenario_u=rot, u_rel=r, modelo=nome, **o))
TB = pd.DataFrame(linhas); TB.to_csv(SAIDA / "tau_bayes.csv", index=False)

# ------------------------------------------------------------------ duas tonalidades (mistura; Merkatas et al., 2019)
r = 0.015 / np.sqrt(3); tr = ok[:ntr]
Xt = np.column_stack([np.ones(tr.sum()), Xdy[:ntr][tr]]); yt = y[:ntr][tr]; u2 = (r * yt) ** 2; nt = len(yt)
tau = np.array([20.0, 50.0]); pi1 = 0.7; z = np.zeros(nt, int); guarda = []
lpt = lambda t: stats.halfcauchy.logpdf(t, scale=10.0)
for it in range(4000):
    m, P, _ = post_beta(Xt, yt, u2 + tau[z] ** 2); bet = rng.multivariate_normal(m, np.linalg.inv(P)); res = yt - Xt @ bet
    l1 = np.log(pi1) + stats.norm.logpdf(res, 0, np.sqrt(u2 + tau[0] ** 2))
    l2 = np.log(1 - pi1) + stats.norm.logpdf(res, 0, np.sqrt(u2 + tau[1] ** 2))
    p2 = 1 / (1 + np.exp(l1 - l2)); z = (rng.random(nt) < p2).astype(int)
    pi1 = rng.beta(1 + np.sum(z == 0), 1 + np.sum(z == 1))
    for k in (0, 1):
        prop = tau.copy(); prop[k] = tau[k] * np.exp(rng.normal(0, 0.15))
        if prop[0] < prop[1]:
            s = z == k
            a = (np.sum(stats.norm.logpdf(res[s], 0, np.sqrt(u2[s] + prop[k] ** 2))) + lpt(prop[k]) + np.log(prop[k])
                 - np.sum(stats.norm.logpdf(res[s], 0, np.sqrt(u2[s] + tau[k] ** 2))) - lpt(tau[k]) - np.log(tau[k]))
            if np.log(rng.random()) < a:
                tau = prop
    if it >= 1000 and it % 5 == 0:
        guarda.append((tau[0], tau[1], pi1, bet.copy(), p2.copy()))
T1, T2, PI = (np.array([g[i] for g in guarda]) for i in range(3)); P2 = np.mean([g[4] for g in guarda], 0)
Xe = np.column_stack([np.ones(n - ntr), Xdy[ntr:]]); ue2 = (r * y[ntr:]) ** 2; sims = []
for t1, t2, p, bet, _ in guarda[::2]:
    c = rng.random(n - ntr) < (1 - p)
    sims.append(Xe @ bet + rng.normal(0, np.where(c, np.sqrt(ue2 + t2 ** 2), np.sqrt(ue2 + t1 ** 2))))
lo, hi = np.percentile(np.array(sims), [2.5, 97.5], 0)
TON = pd.DataFrame([dict(tau1_med=np.median(T1), tau1_lo=np.percentile(T1, 2.5), tau1_hi=np.percentile(T1, 97.5),
                         tau2_med=np.median(T2), tau2_lo=np.percentile(T2, 2.5), tau2_hi=np.percentile(T2, 97.5),
                         pi1_med=np.median(PI), dias_tom_escuro=int((P2 > 0.5).sum()), n_treino=nt,
                         cobertura95_teste=np.mean((y[ntr:] >= lo) & (y[ntr:] <= hi)), largura95_media=np.mean(hi - lo))])
TON.to_csv(SAIDA / "tonalidades.csv", index=False)

# ------------------------------------------------------------------ tau preditivo dos 12 modelos (momentos, como DerSimonian–Laird)
PV = pd.read_csv(AQUI / "etp_previsoes_comparaveis.csv")
out = []
for (mod, parte), g in PV.assign(parte=np.where(PV.part == "test", "teste", "validação")).groupby(["model", "parte"]):
    e = (g.real - g.pred).to_numpy(); uu = np.mean((r * g.real.to_numpy()) ** 2); t2 = max(np.mean(e ** 2) - uu, 0)
    bl = 14; nb = int(np.ceil(len(e) / bl))
    boot = [np.sqrt(max(np.mean(np.concatenate([e[s:s + bl] for s in rng.integers(0, len(e) - bl, nb)])[:len(e)] ** 2) - uu, 0))
            for _ in range(1000)]
    out.append(dict(modelo=mod, parte=parte, n=len(e), tau=np.sqrt(t2), tau_lo=np.percentile(boot, 2.5),
                    tau_hi=np.percentile(boot, 97.5), I=t2 / (t2 + uu)))
TP = pd.DataFrame(out).sort_values(["parte", "tau"]); TP.to_csv(SAIDA / "tau_preditivo_12_modelos.csv", index=False)

# ------------------------------------------------------------------ tetos do R² (nível local; Durbin e Koopman, 2012)
yte = y[ntr:]; vte = yte.var()
ll = UnobservedComponents(y[:ntr], "llevel").fit(disp=False); se, sn = np.sqrt(ll.params)
Pss = (sn ** 2 + np.sqrt(sn ** 4 + 4 * sn ** 2 * se ** 2)) / 2
ut = r * yte
TETO = dict(sigma_eps=se, sigma_eta=sn, P_estacionario=Pss, var_teste=vte,
            teto_medicao=1 - np.mean(ut ** 2) / vte, teto_nivel_conhecido=1 - se ** 2 / vte,
            teto_nivel_estimado=1 - (Pss + se ** 2) / vte)
M = pd.read_csv(AQUI / "etp_metricas_comparaveis.csv")
rr = M.set_index("model").loc["Ridge historico"]; mse = rr.test_RMSE ** 2
TETO.update(ridge_frac_medicao=np.mean(ut ** 2) / vte, ridge_frac_escura=(mse - np.mean(ut ** 2)) / vte,
            ridge_frac_explicada=1 - mse / vte)
pd.Series(TETO).to_csv(SAIDA / "tetos_r2.csv", header=["valor"])

# ------------------------------------------------------------------ figuras
AZ, VM, CZ = "#0B4EA2", "#D7141A", "#8c96a3"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
virg = lambda v, c=2: f"{v:.{c}f}".replace(".", ",")
NOM = {"Ensemble completo": "Ensemble compl.", "Ensemble historico": "Ensemble hist.", "Ridge completo": "Ridge compl.",
       "Ridge historico": "Ridge hist.", "SARIMAX(2,0,1) Fourier+DOW": "SARIMAX F+DS", "SARIMAX(2,0,1) completo": "SARIMAX compl.",
       "ARMAX(1,2) calendario": "ARMAX cal.", "ARMAX(1,2) completo": "ARMAX compl.", "SARIMAX(2,0,1) Fourier": "SARIMAX F",
       "ARMA(1,2)": "ARMA(1,2)", "Media exponencial": "Média exp.", "Media historica": "Média hist."}

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25, 1]), layout="constrained")
for (nome, c, rot) in [("Estático (11 sensores do dia)", VM, "Estático"), ("Dinâmico (histórico + calendário)", AZ, "Dinâmico"),
                       ("Dinâmico + 11 sensores", CZ, "Din.+sens.")]:
    g, w = POST[(nome, "NER ±1,5% retangular")]; ax[0].plot(g, w / np.trapezoid(w, g), color=c, lw=1.3, label=rot)
umed = TB.u_med[TB.cenario_u == "NER ±1,5% retangular"].iloc[0]
ax[0].axvline(umed, color="k", ls="--", lw=0.8); ax[0].text(umed + 0.8, 0.62, f"u ≈ {virg(umed, 1)}", fontsize=7, va="top")
ax[0].set_xlim(0, 50); ax[0].set_ylim(0, 0.65); ax[0].set_xlabel("τ (MWh/dia)"); ax[0].set_ylabel("Densidade a posteriori")
ax[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.06, 0.82), frameon=False); ax[0].set_title("(a) Incerteza escura τ", fontsize=8, loc="left")
tt = TP[TP.parte == "teste"].sort_values("tau"); yy = np.arange(len(tt))
ax[1].errorbar(tt.tau, yy, xerr=[tt.tau - tt.tau_lo, tt.tau_hi - tt.tau], fmt="o", ms=3, color=AZ, ecolor=CZ, elinewidth=1, capsize=0)
ax[1].set_yticks(yy, [NOM[m] for m in tt.modelo], fontsize=7); ax[1].set_xlim(30, 48)
ax[1].set_xlabel("τ preditivo no teste (MWh/dia)"); ax[1].set_title("(b) 12 modelos", fontsize=8, loc="left")
b = TB[(TB.modelo == "Dinâmico (histórico + calendário)") & TB.cenario_u.str.startswith(("NER", "1,5"))]; xx = np.arange(len(b))
ax[2].bar(xx - 0.18, b.cobertura95_sem_tau * 100, 0.34, color=CZ, label="só u")
ax[2].bar(xx + 0.18, b.cobertura95 * 100, 0.34, color=AZ, label="u + τ")
ax[2].axhline(95, color="k", ls="--", lw=0.8); ax[2].set_xticks(xx, ["0,87%", "1,5%", "2,25%"]); ax[2].set_xlabel("u relativa")
ax[2].set_ylabel("Cobertura no teste (%)"); ax[2].set_ylim(0, 125); ax[2].set_yticks([0, 20, 40, 60, 80, 100])
ax[2].legend(fontsize=7, loc="upper left", ncol=2, frameon=False); ax[2].set_title("(c) Intervalos de 95%", fontsize=8, loc="left")
fig.savefig(FIG / "incerteza_escura.png", dpi=300); plt.close(fig)

Ms = M.sort_values("test_R2"); yy = np.arange(len(Ms))
cor = lambda m: VM if "completo" in m else (CZ if m.startswith("Media") else AZ)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[2.1, 1]), layout="constrained")
ax[0].axvspan(TETO["teto_nivel_estimado"], TETO["teto_nivel_conhecido"], color="#e7f1fb", lw=0)
for x, t, ls, ha, dx in [(TETO["teto_nivel_estimado"], f"nível estimado\npelo passado ({virg(TETO['teto_nivel_estimado'])})", "--", "right", -0.01),
                         (TETO["teto_nivel_conhecido"], f"nível conhecido\n({virg(TETO['teto_nivel_conhecido'])})", ":", "left", 0.01),
                         (TETO["teto_medicao"], f"só medição\n({virg(TETO['teto_medicao'])})", "-", "right", -0.01)]:
    ax[0].axvline(x, color="k", lw=0.8, ls=ls); ax[0].text(x + dx, len(Ms) + 0.6, t, fontsize=6.5, va="top", ha=ha)
ax[0].scatter(Ms.test_R2, yy, s=18, c=[cor(m) for m in Ms.model], zorder=3)
ax[0].set_yticks(yy, [NOM[m] for m in Ms.model], fontsize=7); ax[0].set_xlim(-0.1, 1.05); ax[0].set_ylim(-0.6, len(Ms) + 0.9)
ax[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: virg(v, 1)))
ax[0].set_xlabel("R² no teste (vermelho: com sensores)"); ax[0].set_title("(a) R² dos 12 modelos e tetos", fontsize=8, loc="left")
base = 0
for k, c, t, ypos in [("ridge_frac_explicada", AZ, "explicada pelo modelo", None), ("ridge_frac_escura", "#3a3a3a", "incerteza escura", None),
                      ("ridge_frac_medicao", VM, "medição (±1,5%)", 93)]:
    ax[1].bar(0, TETO[k] * 100, bottom=base, color=c, width=0.5)
    ax[1].text(0.32, ypos if ypos else base + TETO[k] * 50, f"{t}\n{virg(TETO[k] * 100, 1)}%", va="center", fontsize=7); base += TETO[k] * 100
ax[1].set_xlim(-0.4, 1.4); ax[1].set_xticks([]); ax[1].set_ylim(0, 100); ax[1].set_ylabel("Variância do consumo no teste (%)")
ax[1].set_title("(b) Ridge: origem da variância", fontsize=8, loc="left", pad=10); ax[1].spines["bottom"].set_visible(False)
fig.savefig(FIG / "r2_teto_informacao.png", dpi=300); plt.close(fig)

pd.set_option("display.width", 200)
print(TB.round(3).to_string(index=False)); print(TON.round(3).to_string(index=False))
print(TP.round(3).to_string(index=False)); print(pd.Series(TETO).round(4).to_string())
