"""Mapas de calor y gráficas de convergencia (se guardan como PNG)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, PowerNorm
from scipy.interpolate import CubicSpline
from .splines import interpolar_campos

UMBRAL_CERO = 1e-12      # |vy| por debajo de esto se considera redondeo y se grafica como 0
GAMMA_VX = 0.25          # <1 realza los valores pequeños de vx (se nota la caída lejos de la entrada); 1 = escala lineal
CMAP_VX = "viridis"      # colores de los mapas de vx (morado = 0, amarillo = V0); cambiar aquí


def norma_vx(canal):
    """Escala de color de vx y de la rapidez: de 0 a V0, con exponente GAMMA_VX."""
    return PowerNorm(GAMMA_VX, vmin=0, vmax=canal.V0, clip=True)


def _guardar(fig, ruta, dpi=150):
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(ruta, dpi=dpi)
    plt.close(fig)
    return ruta


def mapa(ax, campo, titulo, cmap=CMAP_VX, norm=None, etiqueta="m/s", vmin=None, vmax=None):
    im = ax.imshow(campo.T, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                   vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(titulo, fontsize=10, loc="left")
    ax.set_ylabel("y (índice j)")
    plt.colorbar(im, ax=ax, label=etiqueta, pad=0.01)
    return im


def mapa_vy(ax, vy, titulo, escala=None):
    """Mapa de vy. Con `escala` usa ±escala (para comparar varios mapas); si no, se ajusta a su máximo."""
    m = np.max(np.abs(vy))
    if escala is None and m < UMBRAL_CERO:
        mapa(ax, np.zeros_like(vy), titulo + rf" — prácticamente nula (máx |vy| = {m:.0e})",
             cmap="RdBu_r", vmin=-1, vmax=1)
    else:
        l = escala if escala else m
        mapa(ax, vy, titulo + f"  (máx |vy| = {m:.1e})", cmap="RdBu_r", norm=TwoSlopeNorm(0, -l, l))


def mapa_divergente(ax, campo, titulo, etiqueta="m/s"):
    l = max(np.max(np.abs(campo)), 1e-30)
    mapa(ax, campo, titulo, cmap="RdBu_r", norm=TwoSlopeNorm(0, -l, l), etiqueta=etiqueta)


def divergencia(vx, vy, h=1.0):
    """Divergencia discreta dvx/dx + dvy/dy (diagnóstico: el modelo no impone continuidad)."""
    return np.gradient(vx, h, axis=0) + np.gradient(vy, h, axis=1)


# ------------------------------------------------------------------
def campos(canal, v, ruta):
    """vx, vy, rapidez y divergencia de la solución."""
    vx, vy = canal.malla.separar(v)
    fig, axs = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    mapa(axs[0], vx, r"Componente $V^x_{i,j}$", norm=norma_vx(canal))
    mapa_vy(axs[1], vy, r"Componente $V^y_{i,j}$")
    mapa(axs[2], np.sqrt(vx**2 + vy**2), r"Rapidez $\sqrt{(V^x)^2+(V^y)^2}$", norm=norma_vx(canal))
    mapa_divergente(axs[3], divergencia(vx, vy, canal.h), r"Divergencia discreta $\nabla_h\cdot V$ (diagnóstico)", "1/s")
    axs[3].set_xlabel("x (índice i)")
    return _guardar(fig, ruta)


def iteraciones(canal, resultado, ruta):
    """vx y vy en cada paso de Newton."""
    n = len(resultado.pasos)
    # misma escala de color para vy en todos los pasos: así se ve cuánto baja de un paso a otro
    esc = max(np.max(np.abs(canal.malla.separar(p.v)[1])) for p in resultado.pasos)
    esc = esc if esc >= UMBRAL_CERO else None
    fig, axs = plt.subplots(n, 2, figsize=(12, 1.8 * n), sharex=True, squeeze=False)
    for r, p in enumerate(resultado.pasos):
        vx, vy = canal.malla.separar(p.v)
        mapa(axs[r, 0], vx, f"vx, paso {p.k}  (‖F‖∞ = {p.norma_inf:.1e})", norm=norma_vx(canal))
        mapa_vy(axs[r, 1], vy, f"vy, paso {p.k}", esc)
    axs[-1, 0].set_xlabel("x (índice i)"); axs[-1, 1].set_xlabel("x (índice i)")
    return _guardar(fig, ruta, dpi=130)


def entrada(canal, v, v0, ruta):
    """Zoom a la entrada: solución, valor inicial y su diferencia."""
    vx, _ = canal.malla.separar(v)
    vx0, _ = canal.malla.separar(v0)
    corte = min(canal.Nx, 5 * canal.Ny) + 1
    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    mapa(axs[0], vx[:corte], rf"Solución $V^x$ (zoom 0 ≤ i ≤ {corte - 1})", vmin=0, vmax=canal.V0)
    mapa(axs[1], vx0[:corte], r"Valor inicial $V^x_{(0)}$", vmin=0, vmax=canal.V0)
    mapa_divergente(axs[2], (vx - vx0)[:corte], r"Diferencia $V^x - V^x_{(0)}$")
    axs[2].set_xlabel("x (índice i)")
    return _guardar(fig, ruta)


def log_vx(canal, v, ruta):
    vx, _ = canal.malla.separar(v)
    fig, ax = plt.subplots(figsize=(10, 2.6))
    with np.errstate(divide="ignore", invalid="ignore"):
        lv = np.log10(np.where(vx > 0, vx, np.nan))
    mapa(ax, lv, r"$\log_{10} V^x$ — decaimiento a lo largo del canal", etiqueta=r"log$_{10}$(m/s)")
    ax.set_xlabel("x (índice i)")
    return _guardar(fig, ruta)


def convergencia_newton(resultados, ruta, tol=1e-10):
    """‖F‖∞ por paso de Newton. `resultados` = un ResultadoNewton o una lista."""
    if not isinstance(resultados, (list, tuple)):
        resultados = [resultados]
    from .newton import nombre_metodo
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in resultados:
        ax.semilogy([p.k for p in r.pasos], [max(p.norma_inf, 1e-300) for p in r.pasos], "o-",
                    label=nombre_metodo(r.metodo))
    ax.axhline(tol, ls="--", color="gray", label=f"tolerancia {tol:.0e}")
    ax.set_xlabel("paso de Newton k"); ax.set_ylabel(r"$\|F(v_k)\|_\infty$")
    ax.set_title("Convergencia de Newton–Raphson"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _guardar(fig, ruta)


def convergencia_lineal(historiales, ruta, tol=1e-12, titulo="Residuo del sistema lineal"):
    """historiales = {nombre: (lista de ||b - J h||inf, convergió)}."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xmax = 10
    for nombre, (hist, ok) in historiales.items():
        ax.semilogy(np.arange(len(hist)), hist, lw=1.6,
                    label=f"{nombre} ({len(hist) - 1} it.)" if ok else f"{nombre} (no converge)")
        if ok: xmax = max(xmax, len(hist))
    ax.axhline(tol, color="gray", lw=0.8, ls="--")
    ax.set_ylim(tol / 100, 1e4); ax.set_xlim(0, 1.1 * xmax)
    ax.set_xlabel("iteración del método lineal (m)"); ax.set_ylabel("‖b − J·h‖∞")
    ax.set_title(titulo); ax.legend(fontsize=8.5, loc="upper right"); ax.grid(alpha=0.3)
    return _guardar(fig, ruta)


def splines_perfiles(canal, v, ruta, componente="vx", columnas=None, puntos=400):
    """Perfil de vx o vy contra y en varias columnas i: nodos, spline cúbico natural y lineal."""
    vx, vy = canal.malla.separar(v)
    campo = vx if componente == "vx" else vy
    if columnas is None:   # entrada cercana, tres columnas intermedias y la salida (400 en 400x40)
        columnas = (5, canal.Nx // 4, canal.Nx // 2, 3 * canal.Nx // 4, canal.Nx)
    columnas = [i for i in columnas if 0 <= i <= canal.Nx]
    y = np.arange(campo.shape[1])                                      # h = 1
    yf = np.linspace(y[0], y[-1], puntos)
    fig, axs = plt.subplots(1, len(columnas), figsize=(4.2 * len(columnas), 4), squeeze=False)
    for ax, i in zip(axs[0], columnas):
        cs = CubicSpline(y, campo[i, :], bc_type="natural")
        ax.plot(y, campo[i, :], "ro", ms=4, label="nodos (Newton)")
        ax.plot(yf, cs(yf), "b-", label="spline cúbico")
        ax.plot(yf, np.interp(yf, y, campo[i, :]), "g--", lw=1, label="lineal")
        ax.set_title(f"{componente}, columna i={i}", fontsize=10)
        ax.set_xlabel("y"); ax.set_ylabel(componente)
    axs[0, 0].legend(fontsize=8)
    return _guardar(fig, ruta)


def splines_mapa(canal, v, ruta, componente="vx", fx=5, fy=5, escala_vy=None):
    """Mapa de calor de vx o vy en los nodos y del campo interpolado con CubicSpline (x, luego y).

    Con fx = fy = 5, la malla 80x8 pasa a la oficial 400x40 (401 x 41 nodos). Después de
    interpolar se vuelven a imponer las fronteras (splines.interpolar_campos).
    Para vy la escala de color se ajusta a su máximo (por eso el título lo indica). Si se pasa
    `escala_vy` (por ejemplo 1.0, la escala de vx), se usa ±escala_vy y vy se ve casi blanco.
    """
    vx, vy = canal.malla.separar(v)
    campo = vx if componente == "vx" else vy
    vxf, vyf, xf, yf = interpolar_campos(canal, v, fx, fy)
    vf = vxf if componente == "vx" else vyf
    if componente == "vx":
        kw = dict(cmap=CMAP_VX, norm=norma_vx(canal))
    else:                                  # vy cambia de signo: escala simétrica centrada en 0
        mx = max(np.max(np.abs(campo)), np.max(np.abs(vf)), 1e-30)
        m = escala_vy if escala_vy else mx
        kw = dict(cmap="RdBu_r", norm=TwoSlopeNorm(0, -m, m))
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.6))
    im0 = axs[0].imshow(campo.T, origin="lower", aspect="auto", interpolation="nearest",
                        extent=[-0.5, canal.Nx + 0.5, -0.5, canal.Ny + 0.5], **kw)
    im1 = axs[1].imshow(vf.T, origin="lower", aspect="auto", interpolation="nearest",
                        extent=[-0.5, len(xf) - 0.5, -0.5, len(yf) - 0.5], **kw)
    extra = ""
    if componente == "vy":
        extra = f"  —  máx |vy| = {mx:.1e}" + (f", escala fija ±{m:g}" if escala_vy else " (escala ajustada a ese máximo)")
    axs[0].set_title(f"{componente}: solución de Newton en la malla {canal.Nx}x{canal.Ny} "
                     f"({canal.nx} x {canal.ny} nodos){extra}", fontsize=10)
    axs[1].set_title(f"{componente}: spline cúbico natural a la malla {len(xf) - 1}x{len(yf) - 1} "
                     f"({len(xf)} x {len(yf)} nodos)", fontsize=10)
    axs[0].set_xlabel(f"i (índice de la malla {canal.Nx}x{canal.Ny})")
    axs[1].set_xlabel(f"i (índice de la malla {len(xf) - 1}x{len(yf) - 1})")
    for ax, im in zip(axs, (im0, im1)):
        ax.set_ylabel("j")
        plt.colorbar(im, ax=ax, label="m/s", pad=0.01)
    return _guardar(fig, ruta)


def todas(canal, resultado, v0, carpeta, prefijo, fx=5, fy=5):
    """Genera todas las figuras de una corrida y devuelve las rutas.

    fx, fy: factor de refinamiento de la interpolación (5 lleva 80x8 a 400x40).
    """
    base = os.path.join(carpeta, prefijo)
    figuras = [campos(canal, resultado.v, f"{base}_campos.png"),
            iteraciones(canal, resultado, f"{base}_iteraciones.png"),
            entrada(canal, resultado.v, v0, f"{base}_entrada.png"),
            log_vx(canal, resultado.v, f"{base}_log.png"),
            convergencia_newton(resultado, f"{base}_convergencia.png"),
            splines_perfiles(canal, resultado.v, f"{base}_splines_perfiles_vx.png", "vx"),
            splines_perfiles(canal, resultado.v, f"{base}_splines_perfiles_vy.png", "vy")]
    if fx > 1 or fy > 1:     # con factor 1 no hay nada que interpolar
        figuras += [splines_mapa(canal, resultado.v, f"{base}_splines_mapa_vx.png", "vx", fx, fy),
                    splines_mapa(canal, resultado.v, f"{base}_splines_mapa_vy.png", "vy", fx, fy)]
    return figuras
