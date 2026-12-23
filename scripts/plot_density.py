"""Generate the website illustration from actual package evaluations."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bege_current import bege_logpdf

u = np.linspace(-4, 4, 501)
fig, ax = plt.subplots(figsize=(9.4, 3.0), layout="constrained")
for p,n,label,color,style in [
    (3.,3.,"Symmetric","#123e43","-"),
    (4.,1.,"Positive skew","#b77525","--"),
    (1.,4.,"Negative skew","#418b88",":"),
]:
    scale = 1 / np.sqrt(p+n)
    density = np.exp(bege_logpdf(u,p,n,scale,scale))
    ax.plot(u,density,label=label,color=color,linestyle=style,lw=2.3)
ax.set(xlim=(-4,4),ylim=(0,.53),xlabel="Innovation · units of conditional standard deviation",ylabel="Density")
ax.spines[["top","right"]].set_visible(False)
ax.spines[["left","bottom"]].set_color("#c9d5d1")
ax.grid(axis="y",alpha=.15)
ax.legend(frameon=False,fontsize=9)
ax.tick_params(labelsize=9,colors="#4c6564")
fig.savefig(Path(__file__).resolve().parents[1]/"docs/_static/densities.svg")
