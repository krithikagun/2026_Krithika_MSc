from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"

cube = np.load(DATA_DIR / "cube.npy")
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")
B, S, P = cube.shape

# annenhver ping og beam, hver fjerde sample
pinger  = np.arange(0, P, 2)
beams   = np.arange(0, B, 2)
samples = np.arange(0, S, 4)

utvalg = cube[::4, ::8, :]
norm = Normalize(np.percentile(utvalg[np.isfinite(utvalg)], 2), np.percentile(utvalg[np.isfinite(utvalg)], 99))

BB, SS = np.meshgrid(beams, samples, indexing="ij")
X_sub  = X[np.ix_(beams, samples)]
Z_sub  = Z[np.ix_(beams, samples)]

for navn, A, C, akser, tittel, elev, azim in [
        ("kube_3d_final.png",  BB,    SS,    ("Beam", "Ping", "Range"),             "3D representation of sonar cube", 25, -50),
        ("wedge_3d_final.png", X_sub, Z_sub, ("Across-track (m)", "Ping", "Height (m)"), "3D wedge representation",     20, -60)]:
    fig = plt.figure(figsize=(12, 9))
    ax  = fig.add_subplot(111, projection="3d")
    for p in pinger:
        W = cube[np.ix_(beams, samples, [p])][:, :, 0]
        farger = cm.viridis(norm(np.where(np.isfinite(W), W, norm.vmin)))
        farger[..., 3] = np.where(np.isfinite(W), 0.6, 0.0)   # NaN usynlig
        ax.plot_surface(A, np.full(A.shape, p + 200.0), C, facecolors=farger,
                        linewidth=0, antialiased=False, shade=False)
    ax.set_xlabel(akser[0], fontsize=11, labelpad=8)
    ax.set_ylabel(akser[1], fontsize=11, labelpad=8)
    ax.set_zlabel(akser[2], fontsize=11, labelpad=8)
    ax.set_title(tittel, fontsize=13)
    ax.view_init(elev=elev, azim=azim)
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, shrink=0.5, pad=0.08, label="Echo strength (dB)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / navn, dpi=150)
    plt.close()
