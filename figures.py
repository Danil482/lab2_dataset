from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from models import NAMES

INK, RED, MUTED, LINE = "#1e2228", "#cf4023", "#5a626b", "#d4d5d7"


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=INK, pad=6)
    ax.set_axisbelow(True)


def prevalence(counts):
    fig, ax = plt.subplots(figsize=(8, 2.45), layout="constrained")
    y = np.arange(len(counts))
    ax.barh(y, counts.reply_pct, height=.42, color=INK)
    for i, (_, r) in enumerate(counts.iterrows()):
        ax.text(r.reply_pct+.06,i, f"{r.reply_pct:.2f}%   ·   {r.replies:,.0f} replies", va="center")
    ax.set(yticks=y, yticklabels=["Train", "Validation", "Test"], xlim=(0,4))
    ax.invert_yaxis()
    clean(ax)
    ax.set_title("Replies within 60 days", loc="left", fontsize=14, pad=10)
    ax.set_xlabel("Share of contacted pairs (%)")
    return fig


def ranking_plot(results, best):
    data = results.sort_values("val_auc", ascending=False)
    fig, ax = plt.subplots(figsize=(9,5.25), layout="constrained")
    for j,(name,r) in enumerate(data.iterrows()):
        c = RED if name==best else INK
        ax.hlines(j,r.lo,r.hi,color=c,lw=1,alpha=.72)
        ax.plot(r.val_auc,j,"o",color=c,ms=6.5)
        ax.text(1.015,j,f"{r.val_auc:.4f}",color=c,transform=ax.get_yaxis_transform(),
                va="center",weight="bold")
    ax.axvline(data.at["baseline","val_auc"], color=MUTED, ls="--", lw=.85)
    ax.set(yticks=range(len(data)),yticklabels=[NAMES[n] for n in data.index],ylim=(len(data)-.45,-.65))
    ax.set_xlim(min(.5,data.lo.min()-.02),data.hi.max()+.025)
    ax.set_title("Validation AUC by method", loc="left", pad=15, fontsize=15)
    ax.set_xlabel("95% campaign bootstrap intervals   ·   dashed line = course baseline", labelpad=10)
    ax.grid(axis="x",lw=.4,color=LINE)
    clean(ax)
    return fig


def campaign_plot(by_campaign):
    fig, ax = plt.subplots(figsize=(9,3.8), layout="constrained")
    v = by_campaign.change.to_numpy()
    idx = np.arange(len(v))+1
    ax.bar(idx,v,width=.8,color=np.where(v>0,RED,INK))
    ax.scatter(idx[v==0],v[v==0],color=MUTED,s=12,marker="o")
    ax.axhline(0,color=INK,lw=.7)
    ax.grid(axis="y",color=LINE,lw=.5)
    ax.set_xticks([])
    ax.set_xlabel("One bar per eligible test campaign, sorted by change", labelpad=10)
    ax.set_ylabel("Comparison points gained or lost")
    ax.set_title("How the selected model differed from the baseline",loc="left",fontsize=14,pad=12)
    clean(ax)
    return fig
