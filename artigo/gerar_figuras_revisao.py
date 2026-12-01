"""Figuras da versão revisada do artigo (largura de coluna 3,25 in; largura total 6,8 in).

Lê os arquivos de resultados/ e grava PNGs em figuras/ (ou na pasta passada a gerar()).
Uso: python gerar_figuras_revisao.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
RES = BASE / "resultados"


def base_dados(nome):
    """Bases de entrada: em resultados/ (projeto Overleaf) ou em disciplina/dados (repositório)."""
    for p in (RES / nome, BASE.parent / "disciplina" / "dados" / nome):
        if p.exists():
            return p
    raise FileNotFoundError(nome)
COL, LARG = 3.25, 6.8
AZ, AZC, VM, VMC, CZ, CZC, TI, T2 = "#0B4EA2", "#8fb0de", "#D7141A", "#f2a1a4", "#8f9aab", "#d5dae2", "#191919", "#4f5966"
TAM = (8, 7.5, 7)  # rótulos de eixo e títulos; legendas e anotações; marcas dos eixos


def estilo():
    plt.rcParams.update({
        "font.family": ["TeX Gyre Heros", "DejaVu Sans"], "font.size": TAM[0],
        "axes.labelsize": TAM[0], "axes.titlesize": TAM[0], "legend.fontsize": TAM[1],
        "xtick.labelsize": TAM[2], "ytick.labelsize": TAM[2], "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa3ae", "axes.linewidth": 0.7,
        "axes.labelcolor": TI, "xtick.color": T2, "ytick.color": T2, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "legend.handlelength": 1.4, "axes.grid": False, "grid.color": "#e6e9ee", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.2, "savefig.dpi": 400, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    })


def br(x, c=2):
    return f"{x:.{c}f}".replace(".", ",").replace("-", "−")


VIRG1 = FuncFormatter(lambda v, _: br(v, 1))
VIRG2 = FuncFormatter(lambda v, _: br(v, 2).rstrip("0").rstrip(",") if abs(v) > 1e-12 else "0")

M = None
DM = None
NOME = {"ARMAX(1,2) calendario": "ARMAX(1,2) + calendário", "Ridge historico": "Ridge + histórico/calendário",
        "SARIMAX(2,0,1) Fourier+DOW": "SARIMAX + Fourier/semana", "ARMA(1,2)": "ARMA(1,2)",
        "SARIMAX(2,0,1) Fourier": "SARIMAX + Fourier", "Ensemble historico": "Ensemble + histórico/calendário",
        "Ridge completo": "Ridge completo", "Ensemble completo": "Ensemble completo",
        "ARMAX(1,2) completo": "ARMAX(1,2) completo", "SARIMAX(2,0,1) completo": "SARIMAX completo",
        "Media exponencial": "Média exponencial", "Media historica": "Média histórica"}
SENS = {"Ridge completo", "Ensemble completo", "ARMAX(1,2) completo", "SARIMAX(2,0,1) completo"}
REF = {"Media exponencial", "Media historica"}


def cor(m):
    return T2 if m in REF else (VM if m in SENS else AZ)


def carregar():
    global M, DM
    M = pd.read_csv(RES / "etp_metricas_comparaveis.csv").set_index("model")
    DM = pd.read_csv(RES / "etp_diebold_mariano.csv")


def par(a, b):
    r = DM[((DM.A == a) & (DM.B == b)) | ((DM.A == b) & (DM.B == a))].iloc[0]
    return float(r.p_HAC7), float(r.p_Holm_all)


# ---------------------------------------------------------------- correlações treino × teste
def fig_correlacoes():
    c = pd.read_csv(RES / "correlacao_energia_por_periodo.csv", index_col=0)
    c = c.iloc[::-1]
    fig, ax = plt.subplots(figsize=(COL, 3.0), layout="constrained")
    y = np.arange(len(c))
    ax.barh(y + 0.19, c["Treino"], height=0.36, color=AZ, label="Treino (2014–2017)")
    ax.barh(y - 0.19, c["Teste"], height=0.36, color=VM, label="Teste (2018–2019)")
    ax.axvline(0, color=T2, lw=0.7)
    ax.set_yticks(y, c.index)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(VIRG2)
    ax.set_xlim(-0.4, 0.27)
    ax.set_xlabel("Correlação de Pearson com a energia")
    ax.grid(axis="x", visible=True)
    fig.legend(loc="outside upper center", ncol=2)
    return fig


# ---------------------------------------------------------------- chuva nas mesmas datas
def fig_chuva():
    a = pd.read_csv(RES / "chuva_comparacao_anual.csv")
    rot = [str(v) if v != 2019 else "2019*" for v in a.year]
    x = np.arange(len(a))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(LARG, 2.15), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
    ax1.bar(x - 0.2, a.M_orig_paired_sum, 0.38, color=CZ, label="Original (base da ETP)")
    ax1.bar(x + 0.2, a.M_paired_sum, 0.38, color=AZ, label="Moorabbin (BoM)")
    for xi, o, m in zip(x, a.M_orig_paired_sum, a.M_paired_sum):
        ax1.annotate(f"{br(100 * o / m, 1)}%", (xi - 0.2, o), xytext=(0, 2), textcoords="offset points",
                     ha="center", va="bottom", fontsize=TAM[1], color=VM)
    ax1.set_xticks(x, rot)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylabel("Chuva somada (mm)")
    ax1.set_ylim(0, 640)
    ax1.set_title("(a) Chuva nas datas comuns; em vermelho, original em % do BoM")
    ax1.legend(loc="upper center", ncol=2)
    ax1.grid(axis="y", visible=True)
    for col, n, lab, c, mk, ls in [("M_paired_pos", "M_paired_n", "Moorabbin", AZ, "o", "-"),
                                   ("B_paired_pos", "B_paired_n", "Bonbeach/Carrum", AZC, "s", "-"),
                                   ("original_pos", "n", "Original", CZ, "D", "--")]:
        ax2.plot(x, 100 * a[col] / a[n], color=c, marker=mk, ms=3.5, ls=ls, label=lab)
    ax2.set_xticks(x, rot)
    ax2.set_ylabel("Dias com chuva > 0 (%)")
    ax2.set_ylim(0, 64)
    ax2.set_title("(b) Frequência de dias com chuva")
    ax2.legend(loc="upper center", ncol=3, columnspacing=0.9)
    ax2.grid(axis="y", visible=True)
    return fig


# ---------------------------------------------------------------- diluição
def fig_diluicao():
    d = pd.read_csv(RES / "chuva_concentracao_carga.csv", index_col=0)
    var = [("Ammonia", "Amônia"), ("Biological Oxygen Demand", "DBO"), ("Chemical Oxygen Demand", "DQO"), ("Total Nitrogen", "N total")]
    fig, ax = plt.subplots(figsize=(COL, 2.15), layout="constrained")
    x = np.arange(len(var))
    larg = 0.19
    series = [("conc", "Treino", AZ, "Concentração, treino"), ("conc", "Teste", AZC, "Concentração, teste"),
              ("load", "Treino", VM, "Vazão × conc., treino"), ("load", "Teste", VMC, "Vazão × conc., teste")]
    for k, (tipo, per, c, lab) in enumerate(series):
        v = [d.loc[n if tipo == "conc" else n + "_load", per] for n, _ in var]
        ax.bar(x + (k - 1.5) * larg, v, larg * 0.95, color=c, label=lab)
    ax.axhline(0, color=T2, lw=0.7)
    ax.set_xticks(x, [r for _, r in var])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(VIRG2)
    ax.set_ylim(-0.33, 0.0)
    ax.set_ylabel("Correlação com a chuva (Moorabbin)")
    ax.grid(axis="y", visible=True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, borderaxespad=0)
    return fig


# ---------------------------------------------------------------- ACF e PACF
def _acf(z, k):
    z = np.asarray(z, float) - np.mean(z)
    d = np.sum(z * z)
    return np.array([np.sum(z[j:] * z[:len(z) - j]) / d for j in range(k + 1)])


def _pacf(r, k):
    # Durbin–Levinson a partir das autocorrelações
    phi = np.zeros((k + 1, k + 1)); out = [1.0]
    phi[1, 1] = r[1]; out.append(r[1])
    for n in range(2, k + 1):
        num = r[n] - np.sum(phi[n - 1, 1:n] * r[n - 1:0:-1])
        den = 1 - np.sum(phi[n - 1, 1:n] * r[1:n])
        phi[n, n] = num / den
        phi[n, 1:n] = phi[n - 1, 1:n] - phi[n, n] * phi[n - 1, n - 1:0:-1]
        out.append(phi[n, n])
    return np.array(out)


def fig_acf():
    D = pd.read_csv(base_dados("Data-Melbourne_F_fixed.csv"))
    D.index = pd.to_datetime(D[["Year", "Month", "Day"]])
    y = (D.sort_index()["Energy Consumption"] / 1000).to_numpy()[:1016]
    k = 30
    r = _acf(y, k); p = _pacf(r, k)
    banda = 1.96 / np.sqrt(len(y))
    fig, axs = plt.subplots(1, 2, figsize=(LARG, 1.75), layout="constrained", sharey=True)
    for ax, v, tit in [(axs[0], r, "(a) ACF do consumo"), (axs[1], p, "(b) PACF do consumo")]:
        lags = np.arange(1, k + 1)
        ax.axhspan(-banda, banda, color=CZC, lw=0)
        ax.vlines(lags, 0, v[1:], color=AZ, lw=1.1)
        ax.plot(lags, v[1:], "o", color=AZ, ms=2.6)
        ax.axhline(0, color=T2, lw=0.6)
        ax.set_title(tit)
        ax.set_xlabel("Defasagem (registros)")
        ax.set_xlim(0, k + 1)
        ax.yaxis.set_major_formatter(VIRG2)
    axs[0].set_ylim(-0.12, 0.72)
    axs[0].annotate(br(r[1], 2), (1, r[1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=TAM[1], color=AZ)
    axs[1].annotate(br(p[1], 2), (1, p[1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=TAM[1], color=AZ)
    axs[1].text(k, banda + 0.02, "faixa de 95% do ruído branco", ha="right", va="bottom", fontsize=TAM[1], color=T2)
    return fig


# ---------------------------------------------------------------- oito cenários de chuva
def fig_cenarios():
    t = pd.read_csv(RES / "chuva_resultados_modelos.csv")
    t = t[(t.target == "energy") & (t.model == "Ensemble")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(COL, 2.3), layout="constrained")
    y = np.arange(len(t))[::-1]
    for yi, (_, r) in zip(y, t.iterrows()):
        sel = r.scenario.startswith("D ")
        ax.plot([r.test_rmse, r.val_rmse], [yi, yi], color=CZC, lw=1.2, zorder=1)
        ax.plot(r.val_rmse, yi, "o", color=AZ if sel else CZ, ms=5, zorder=3)
        ax.plot(r.test_rmse, yi, "D", mfc="white", mec=AZ if sel else CZ, mew=1.2, ms=4.5, zorder=3)
    ax.set_yticks(y, [s.replace("hibrida", "híbrida") for s in t.scenario])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(35.95, 37.35)
    ax.xaxis.set_major_formatter(VIRG1)
    ax.set_xlabel("RMSE do Ensemble (MWh/dia)")
    ax.grid(axis="x", visible=True)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CZ, ms=5, label="Validação (média dos 4 blocos)"),
                       Line2D([], [], marker="D", ls="", mfc="white", mec=CZ, mew=1.2, ms=4.5, label="Teste (ajuste fixo)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
    return fig


# ---------------------------------------------------------------- ranking dos 12 modelos
def fig_ranking():
    ordem = [m for m in M.sort_values("val_RMSE").index if m != "Media historica"]
    fig, ax = plt.subplots(figsize=(6.1, 2.8), layout="constrained")
    y = np.arange(len(ordem))[::-1]
    for yi, m in zip(y, ordem):
        v, t = M.loc[m, "val_RMSE"], M.loc[m, "test_RMSE"]
        ax.plot([t, v], [yi, yi], color=CZC, lw=1.2, zorder=1)
        ax.plot(v, yi, "o", color=cor(m), ms=5, zorder=3)
        ax.plot(t, yi, "D", mfc="white", mec=cor(m), mew=1.2, ms=4.5, zorder=3)
    ax.set_yticks(y, [NOME[m] for m in ordem])
    for lab, m in zip(ax.get_yticklabels(), ordem):
        lab.set_color(cor(m))
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(35.2, 38.2)
    ax.set_ylim(-0.6, len(ordem) - 0.1)
    ax.xaxis.set_major_formatter(VIRG1)
    ax.set_xlabel("RMSE (MWh/dia)")
    ax.grid(axis="x", visible=True)
    cols = [("val_R2", "R² val.", 3), ("test_R2", "R² teste", 3), ("test_MAE", "MAE", 2), ("test_MAPE", "MAPE (%)", 2)]
    tr = ax.get_yaxis_transform()
    for j, (c, tit, nd) in enumerate(cols):
        xj = 1.08 + 0.15 * j
        for yi, m in zip(y, ordem):
            ax.text(xj, yi, br(M.loc[m, c], nd), transform=tr, ha="center", va="center", fontsize=TAM[1], color=TI)
        ax.text(xj, len(ordem) - 0.35, tit, transform=tr, ha="center", va="bottom", fontsize=TAM[1], fontweight="bold", color=TI)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=T2, ms=5, label="Validação (média dos 4 blocos)"),
                        Line2D([], [], marker="D", ls="", mfc="white", mec=T2, mew=1.2, ms=4.5, label="Teste (reajuste mensal)"),
                        Patch(color=AZ, label="sem sensores"), Patch(color=VM, label="com os 11 sensores")],
               loc="outside upper center", ncol=4, columnspacing=1.2)
    return fig


# ---------------------------------------------------------------- ablação dos sensores por família
def fig_familias():
    fams = [("ARMAX(1,2)", "ARMAX(1,2) calendario", "ARMAX(1,2) completo"), ("Ridge", "Ridge historico", "Ridge completo"),
            ("SARIMAX", "SARIMAX(2,0,1) Fourier+DOW", "SARIMAX(2,0,1) completo"), ("Ensemble", "Ensemble historico", "Ensemble completo")]
    fig, ax = plt.subplots(figsize=(COL, 1.75), layout="constrained")
    y = np.arange(len(fams))[::-1]
    for yi, (rot, a, b) in zip(y, fams):
        va, vb = M.loc[a, "val_RMSE"], M.loc[b, "val_RMSE"]
        ax.annotate("", xy=(vb, yi), xytext=(va, yi), arrowprops=dict(arrowstyle="-|>", color=T2, lw=0.9, shrinkA=3, shrinkB=4, mutation_scale=7))
        ax.plot(va, yi, "o", color=AZ, ms=5, zorder=3)
        ax.plot(vb, yi, "o", color=VM, ms=5, zorder=3)
        pb, _ = par(a, b)
        ax.text(37.42, yi, f"+{br(100 * (vb / va - 1), 2)}%", ha="left", va="center", fontsize=TAM[1], color=VM)
        ax.text(37.75, yi, br(pb, 2), ha="left", va="center", fontsize=TAM[1], color=TI)
    ax.text(37.42, len(fams) - 0.45, "variação", ha="left", va="bottom", fontsize=TAM[1], fontweight="bold")
    ax.text(37.75, len(fams) - 0.45, "p (DM)", ha="left", va="bottom", fontsize=TAM[1], fontweight="bold")
    ax.set_yticks(y, [f[0] for f in fams])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(36.25, 37.35)
    ax.set_ylim(-0.6, len(fams) - 0.05)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_formatter(VIRG1)
    ax.set_xlabel("RMSE médio de validação (MWh/dia)")
    ax.grid(axis="x", visible=True)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=AZ, ms=5, label="histórico + calendário"),
                        Line2D([], [], marker="o", ls="", color=VM, ms=5, label="+ 11 sensores")],
               loc="outside upper center", ncol=2)
    return fig


# ---------------------------------------------------------------- Diebold–Mariano: pares selecionados
def fig_dm():
    grupos = [
        ("Acrescentar o calendário", [
            ("ARMA(1,2)", "ARMAX(1,2) calendario", "ARMA → ARMAX + calendário"),
            ("SARIMAX(2,0,1) Fourier", "SARIMAX(2,0,1) Fourier+DOW", "SARIMAX Fourier → + dia da semana"),
            ("ARMA(1,2)", "ARMAX(1,2) completo", "ARMA → ARMAX completo")]),
        ("Acrescentar os 11 sensores (sem × com)", [
            ("ARMAX(1,2) calendario", "ARMAX(1,2) completo", "ARMAX(1,2)"),
            ("Ridge historico", "Ridge completo", "Ridge"),
            ("Ensemble historico", "Ensemble completo", "Ensemble"),
            ("SARIMAX(2,0,1) Fourier+DOW", "SARIMAX(2,0,1) completo", "SARIMAX(2,0,1)")]),
        ("Entre os candidatos", [
            ("ARMAX(1,2) calendario", "Ridge historico", "ARMAX + calendário × Ridge"),
            ("ARMAX(1,2) calendario", "SARIMAX(2,0,1) Fourier+DOW", "ARMAX + calendário × SARIMAX + semana"),
            ("ARMAX(1,2) calendario", "Ensemble completo", "ARMAX + calendário × Ensemble completo"),
            ("Ridge historico", "Ensemble completo", "Ridge × Ensemble completo"),
            ("Ridge historico", "SARIMAX(2,0,1) Fourier+DOW", "Ridge × SARIMAX + semana")]),
    ]
    fig, ax = plt.subplots(figsize=(LARG, 2.9), layout="constrained")
    y, yt, ylab, cab = 0.0, [], [], []
    for g, linhas in grupos:
        cab.append((y, g)); y += 0.85
        for a, b, rot in linhas:
            pr, ph = par(a, b)
            sig = ph < 0.05
            ax.plot([pr, ph], [y, y], color=CZC, lw=1.2, zorder=1)
            ax.plot(pr, y, "o", mfc="white", mec=T2, mew=1.1, ms=4.5, zorder=3)
            ax.plot(ph, y, "o", color=AZ if sig else CZ, ms=5, zorder=4)
            if sig:
                ax.annotate(br(ph, 4 if ph < 0.01 else 3), (ph, y), xytext=(9, 0), textcoords="offset points",
                            va="center", fontsize=TAM[1], color=AZ, fontweight="bold")
            yt.append(y); ylab.append(rot); y += 1
        y += 0.3
    ax.axvline(0.05, color=VM, lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(2e-5, 1.7)
    ax.set_ylim(y - 0.3, -0.6)
    ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e-4: "0,0001", 1e-3: "0,001", 1e-2: "0,01", 1e-1: "0,1", 1: "1"}.get(v, "")))
    ax.set_yticks(yt, ylab)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("p-valor de Diebold–Mariano (escala logarítmica)")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=T2, mew=1.1, label="p bruto"),
                        Line2D([], [], marker="o", ls="", ms=5, color=CZ, label="p ajustado por Holm (66 pares)"),
                        Line2D([], [], marker="o", ls="", ms=5, color=AZ, label="significativo após Holm"),
                        Line2D([], [], color=VM, lw=0.9, ls=(0, (4, 3)), label="α = 0,05")],
               loc="outside upper center", ncol=4, columnspacing=1.2)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    x0 = min(t.get_window_extent(r).x0 for t in ax.get_yticklabels() if t.get_text())
    xa = ax.transAxes.inverted().transform((x0, 0))[0]
    for yc, g in cab:
        t = ax.text(xa, yc, g, transform=ax.get_yaxis_transform(), ha="left", va="center", fontweight="bold", color=TI, fontsize=TAM[1])
        t.set_in_layout(False)
    fig.set_layout_engine("none")
    return fig


# ---------------------------------------------------------------- custo × RMSE
def fig_custo():
    curto = {"Ridge historico": "Ridge", "Ridge completo": "Ridge compl.", "ARMA(1,2)": "ARMA",
             "Ensemble historico": "Ensemble", "Ensemble completo": "Ensemble compl.", "SARIMAX(2,0,1) Fourier": "SARIMAX F",
             "SARIMAX(2,0,1) Fourier+DOW": "SARIMAX F+S", "ARMAX(1,2) calendario": "ARMAX cal.",
             "SARIMAX(2,0,1) completo": "SARIMAX compl.", "ARMAX(1,2) completo": "ARMAX compl."}
    desl = {"Ridge historico": (6, -7, "left"), "Ridge completo": (5, 5, "left"), "ARMA(1,2)": (-5, 5, "right"),
            "Ensemble historico": (-5, -6, "right"), "Ensemble completo": (0, 8, "center"), "SARIMAX(2,0,1) Fourier": (-5, 5, "right"),
            "SARIMAX(2,0,1) Fourier+DOW": (-6, 3, "right"), "ARMAX(1,2) calendario": (6, -7, "left"),
            "SARIMAX(2,0,1) completo": (-6, 2, "right"), "ARMAX(1,2) completo": (5, -6, "left")}
    fig, ax = plt.subplots(figsize=(COL, 2.45), layout="constrained")
    for m in curto:
        s, v = M.loc[m, "seconds_test"], M.loc[m, "val_RMSE"]
        grande = m in ("Ridge historico", "ARMAX(1,2) calendario", "Ensemble completo")
        ax.plot(s, v, "o", color=cor(m), ms=6 if grande else 4, mec=TI if grande else "white", mew=0.8, zorder=3)
        dx, dy, ha = desl[m]
        ax.annotate(curto[m], (s, v), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=TAM[2], color=cor(m), fontweight="bold" if grande else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.035, 500)
    ax.set_ylim(36.25, 37.38)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {0.1: "0,1", 1: "1", 10: "10", 100: "100"}.get(v, "")))
    ax.yaxis.set_major_formatter(VIRG1)
    ax.grid(visible=True)
    ax.set_xlabel("Tempo acumulado no teste (s, escala log.)")
    ax.set_ylabel("RMSE médio de validação (MWh/dia)")
    return fig


# ---------------------------------------------------------------- filtros causais (Ridge)
def fig_filtros():
    f = pd.read_csv(RES / "filtros_ridge_metricas.csv")
    d = pd.read_csv(RES / "filtros_diretos_reestimados.csv").set_index("janela")
    jan = [2, 3, 5, 7, 30]
    x = np.arange(len(jan))
    fig, ax = plt.subplots(figsize=(COL, 2.2), layout="constrained")
    series = [("historico_previsao", "Histórico + previsão Ridge", AZ, "o", "-"),
              ("persistencia", "Histórico + persistência", CZ, "s", "-"),
              ("pos_filtro", "Pós-filtro das previsões Ridge", VM, "^", "-")]
    for met, lab, c, mk, ls in series:
        v = [f[(f.janela == j) & (f.metodo == met)].R2.iloc[0] for j in jan]
        ax.plot(x, v, color=c, marker=mk, ms=3.8, ls=ls, label=lab)
    ax.plot(x, [d.loc[j, "R2"] for j in jan], color=T2, marker="D", ms=3.2, ls="--", lw=1.0, label="Média modelada diretamente")
    ax.set_xticks(x, [str(j) for j in jan])
    ax.set_xlabel("Janela da média móvel causal (dias corridos)")
    ax.set_ylabel("R² no teste")
    ax.set_ylim(0.35, 1.02)
    ax.yaxis.set_major_formatter(VIRG1)
    ax.grid(axis="y", visible=True)
    fig.legend(loc="outside lower center", ncol=2, columnspacing=0.8, handlelength=1.8)
    return fig



# ---------------------------------------------------------------- painel dos dados: energia e principais X
def fig_dados():
    D = pd.read_csv(base_dados("Data-Melbourne_F_fixed.csv"))
    D.index = pd.to_datetime(D[["Year", "Month", "Day"]]); D = D.sort_index()
    D["Energia"] = D["Energy Consumption"] / 1000
    vars_ = [("Energia", "Energia\n(MWh/dia)", AZ), ("Average Outflow", "Vazão de\nsaída", T2),
             ("Chemical Oxygen Demand", "DQO\n(mg/L)", T2), ("Total Nitrogen", "N total\n(mg/L)", T2),
             ("Average Temperature", "Temperatura\nmédia (°C)", T2)]
    fig, axs = plt.subplots(len(vars_), 1, figsize=(LARG, 3.3), sharex=True, layout="constrained")
    corte = pd.Timestamp("2018-01-01")
    for ax, (c, rot, cor_) in zip(axs, vars_):
        z = D[c]
        ax.plot(z.index, z.values, ".", ms=1.6, color=CZ if c != "Energia" else AZC, alpha=0.8, zorder=1)
        m = z.rolling("7D").mean()
        m[z.index.to_series().diff().dt.days > 7] = np.nan
        ax.plot(m.index, m.values, color=cor_ if c != "Energia" else AZ, lw=1.0, zorder=2)
        ax.axvline(corte, color=VM, lw=0.8, ls=(0, (3, 2)))
        ax.set_ylabel(rot, rotation=0, ha="right", va="center", labelpad=4)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 0)))
        ax.grid(axis="y", visible=True)
    axs[0].text(corte + pd.Timedelta(days=25), 1.0, "teste", transform=axs[0].get_xaxis_transform(), color=VM, fontsize=TAM[1], va="bottom")
    axs[0].text(pd.Timestamp("2014-01-15"), 1.0, "treino", transform=axs[0].get_xaxis_transform(), color=T2, fontsize=TAM[1], va="bottom")
    return fig


# ---------------------------------------------------------------- média móvel modelada diretamente (7 e 30 dias)
def fig_direto(janelas=(7, 30), largura=LARG, altura=2.5):
    t = pd.read_csv(RES / "filtros_diretos_previsoes.csv", parse_dates=["date"])
    r2 = pd.read_csv(RES / "filtros_diretos_reestimados.csv").set_index("janela")
    corte = pd.Timestamp("2018-01-01")
    fig, axs = plt.subplots(len(janelas), 1, figsize=(largura, altura), sharex=True, layout="constrained")
    for ax, w in zip(np.atleast_1d(axs), janelas):
        z = t[t.janela == w].set_index("date").sort_index()
        z = z[z.index >= z.index[0] + pd.Timedelta(days=w)]
        tr, te = z[z.index < corte], z[z.index >= corte]
        ax.plot(z.index, z.observado, color=TI, lw=0.6, label="Média observada")
        ax.plot(tr.index, tr.previsto, color=AZ, lw=0.9, alpha=0.85, label="Ajuste no treino")
        ax.plot(te.index, te.previsto, color=VM, lw=0.9, alpha=0.85, label="Previsão um passo à frente (teste)")
        ax.axvline(corte, color=T2, lw=0.7, ls=(0, (3, 2)))
        ax.set_ylabel(f"Média de {w} dias\n(MWh/dia)")
        ax.text(1.0, 1.0, f"R² no teste = {br(r2.loc[w, 'R2'], 3)}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=TAM[1], color=VM)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.grid(axis="y", visible=True)
    fig.legend(*np.atleast_1d(axs)[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    return fig


# ---------------------------------------------------------------- energia da rede e geração própria (dados oficiais)
def fig_energia():
    e = pd.read_csv(base_dados("energia_diaria_integrada.csv"))
    e["data"] = pd.to_datetime(e.date_match_utc)
    e = e.set_index("data").sort_index().loc["2014-01-01":"2019-06-27"]
    corte = pd.Timestamp("2018-01-01")
    fig, axs = plt.subplots(2, 1, figsize=(LARG, 2.5), sharex=True, layout="constrained")
    for ax, col, c, cc, tit in [(axs[0], "grid_mwh", AZ, AZC, "Energia comprada da rede (alvo do modelo)"),
                                (axs[1], "generation_mwh", VM, VMC, "Geração própria por biogás")]:
        ax.plot(e.index, e[col], color=cc, lw=0.4, alpha=0.8)
        ax.plot(e.index, e[col].rolling("7D").mean(), color=c, lw=1.0)
        ax.axvline(corte, color=T2, lw=0.7, ls=(0, (3, 2)))
        ax.set_title(tit)
        ax.set_ylabel("MWh/dia")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.grid(axis="y", visible=True)
    return fig

FIGURAS = {"balanco_energia_original.png": fig_energia, "media_direta.png": fig_direto, "dados_series.png": fig_dados, "correlacoes_periodos.png": fig_correlacoes, "chuva_datas_comuns.png": fig_chuva, "diluicao.png": fig_diluicao,
           "acf_pacf.png": fig_acf, "cenarios_chuva.png": fig_cenarios, "ranking_modelos.png": fig_ranking,
           "ablacao.png": fig_familias, "diebold_mariano.png": fig_dm, "custo.png": fig_custo, "filtros_resumo.png": fig_filtros}


def gerar(saida=None, so=None):
    saida = Path(saida) if saida else BASE / "figuras"
    saida.mkdir(parents=True, exist_ok=True)
    estilo(); carregar()
    feitas = {}
    for nome, fn in FIGURAS.items():
        if so and nome not in so:
            continue
        fig = fn()
        fig.savefig(saida / nome)
        feitas[nome] = fig
    return feitas


if __name__ == "__main__":
    for fig in gerar().values():
        plt.close(fig)
