"""Draw the README's diagram of one LAERC block (no data, just the equations as boxes).

    python scripts/draw_block_diagram.py docs/media/laerc_block.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

out = sys.argv[1] if len(sys.argv) > 1 else "laerc_block.png"
fig, ax = plt.subplots(figsize=(9.5, 3.4), dpi=120)
ax.set_xlim(0, 19.6)
ax.set_ylim(0, 6.6)
ax.axis("off")

FROZEN, LEARNED, OP = "#dbe9f6", "#fde2c8", "#eeeeee"


def box(x, y, w, h, text, color, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.25",
                                fc=color, ec="0.35", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    return (x, y, w, h)


def arrow(p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.1, color="0.25",
                                 shrinkA=2, shrinkB=2, **kw))


ax.text(0.3, 3.0, "$x_t$", fontsize=14, va="center")
box(1.4, 4.2, 3.6, 1.4, "frozen random\nreservoir  $h_t$\n(spectral radius $\\rho$)", FROZEN, 9)
ax.annotate("", xy=(4.6, 5.75), xytext=(1.8, 5.75),
            arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.6", color="0.4", lw=1))
ax.text(3.2, 6.35, "$h_{t-1}$", ha="center", fontsize=9, color="0.3")
box(6.0, 4.2, 3.0, 1.4, "learned readout\n$r_t = e^{s}\\,\\mathrm{MLP}(h_t)$", LEARNED, 9)
box(6.0, 1.4, 3.0, 1.4, "content gate\n$g_t = \\sigma(\\mathrm{MLP}[x_t, r_t])$", LEARNED, 9)
box(10.0, 2.8, 3.9, 1.4, "mix\n$m_t = g_t r_t + (1-g_t)\\,x_t$", OP, 9)
box(14.6, 2.8, 3.6, 1.4, "feed-forward\n$y_t = m_t + \\alpha\\,\\mathrm{FFN}(m_t)$", LEARNED, 9)
ax.text(18.85, 3.5, "$y_t$", fontsize=14, va="center")

arrow((0.9, 3.2), (1.4, 4.6))
arrow((5.0, 4.9), (6.0, 4.9))
arrow((0.9, 2.8), (6.0, 2.1))
arrow((7.5, 4.2), (7.5, 2.8))
arrow((9.0, 4.9), (10.5, 4.2))
arrow((9.0, 2.1), (10.5, 2.8))
arrow((0.9, 3.0), (10.0, 3.5))
arrow((13.9, 3.5), (14.6, 3.5))
arrow((18.2, 3.5), (18.8, 3.5))

ax.add_patch(FancyBboxPatch((0.3, 0.15), 0.5, 0.35, boxstyle="round,pad=0.03", fc=FROZEN, ec="0.35"))
ax.text(1.0, 0.32, "random, frozen (no gradients)", va="center", fontsize=8.5)
ax.add_patch(FancyBboxPatch((5.6, 0.15), 0.5, 0.35, boxstyle="round,pad=0.03", fc=LEARNED, ec="0.35"))
ax.text(6.3, 0.32, "trained", va="center", fontsize=8.5)
ax.text(8.2, 0.32, "one of L blocks; no self-attention: the readout picks what to use from the reservoir's fading memory",
        va="center", fontsize=8.5, color="0.3")
fig.tight_layout()
fig.savefig(out, dpi=120)
