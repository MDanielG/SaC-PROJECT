"""Avance final: interpolación de 80x8 a 400x40 con spline cúbico natural y su validación.

1. Resuelve el canal en la malla 80x8 (h = 1) con Newton + Jacobi.
2. Lo interpola a 401 x 41 nodos (malla 400x40) con CubicSpline natural en x y en y.
3. Resuelve EL MISMO canal directamente en la malla fina (400x40 con h = 0,2) como referencia.
4. Mide el error por zonas:
     - total:        interpolado(80x8)          frente a la referencia
     - solo spline:  spline de la referencia muestreada en los nodos de 80x8, frente a la referencia
     - solo lineal:  lo mismo con interpolación lineal (para comparar)
5. Guarda las figuras y resultados/final_interpolacion.json.

Uso (desde la carpeta del proyecto):  python -m experimentos.final_interpolacion
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.interpolate import RegularGridInterpolator
import canal as cn
from canal import fronteras

ZONAS = {"x >= 1": 1.0, "x >= 2": 2.0, "x >= 5": 5.0}


def errores(canal, campo, ref, xs):
    """Error máximo de vx por zonas (x en unidades físicas de la malla gruesa)."""
    d = np.abs(campo - ref)
    res = {z: float(d[xs >= x0].max()) for z, x0 in ZONAS.items()}
    res["x = 0,2 (junto a la entrada)"] = float(d[np.isclose(xs, 0.2 * canal.h)].max())
    res["todo el canal"] = float(d.max())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=int, default=5)
    ap.add_argument("--carpeta", default="resultados")
    a = ap.parse_args()
    f = a.factor
    os.makedirs(a.carpeta, exist_ok=True)

    gruesa = cn.Canal(80, 8)
    fina = cn.Canal(80 * f, 8 * f, h=gruesa.h / f)          # el mismo canal, paso h/f
    print(gruesa, "\n", fina, sep="")

    rg = cn.newton(gruesa, cn.condicion_inicial(gruesa), "jacobi")
    rf = cn.newton(fina, cn.condicion_inicial(fina), "directo")
    print(f"80x8: {rg.iteraciones} pasos de Newton · referencia fina: {rf.iteraciones} pasos")

    vx_g, _ = gruesa.malla.separar(rg.v)
    vx_ref, _ = fina.malla.separar(rf.v)
    vx_int, _, xf, yf = cn.interpolar_campos(gruesa, rg.v, f, f)
    xs = (xf * gruesa.h)[:, None] * np.ones((1, len(yf)))   # posición física de cada nodo fino

    # solo el spline: la referencia muestreada en los nodos gruesos, interpolada de vuelta
    muestra = vx_ref[::f, ::f]
    v_muestra = gruesa.malla.unir(muestra, np.zeros_like(muestra))
    vx_spl, _, _, _ = cn.interpolar_campos(gruesa, v_muestra, f, f)
    lin = RegularGridInterpolator((np.arange(gruesa.nx), np.arange(gruesa.ny)), muestra)
    X, Y = np.meshgrid(xf, yf, indexing="ij")
    vx_lin = lin(np.stack([X.ravel(), Y.ravel()], axis=1)).reshape(X.shape)
    vx_lin, _ = fronteras.aplicar(gruesa, vx_lin, np.zeros_like(vx_lin))

    tabla = {"total (80x8 + spline)": errores(gruesa, vx_int, vx_ref, xs),
             "solo spline natural": errores(gruesa, vx_spl, vx_ref, xs),
             "solo interpolación lineal": errores(gruesa, vx_lin, vx_ref, xs)}
    print("\nError máximo de vx frente al mismo canal resuelto en la malla fina:")
    for caso, e in tabla.items():
        print(f"  {caso:28s} " + "  ".join(f"{z}: {v:.1e}" for z, v in e.items()))

    datos = {"pasos_newton_80x8": rg.iteraciones, "pasos_newton_referencia": rf.iteraciones,
             "nodos_interpolados": [len(xf), len(yf)],
             "pasa_por_los_nodos": float(np.abs(vx_int[::f, ::f] - vx_g).max()),
             "errores": tabla}
    ruta = os.path.join(a.carpeta, "final_interpolacion.json")
    json.dump(datos, open(ruta, "w"), indent=1, ensure_ascii=False)
    print("  datos:", ruta)

    # Figura 1: antes y después (ejes en índices de cada malla)
    norm = PowerNorm(0.25, vmin=0, vmax=gruesa.V0)
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw={"hspace": 0.55})
    im = axs[0].imshow(vx_g.T, origin="lower", aspect="auto", cmap="viridis", norm=norm,
                       extent=[-0.5, gruesa.Nx + 0.5, -0.5, gruesa.Ny + 0.5], interpolation="nearest")
    axs[0].set_title(f"Antes: solución de Newton en la malla 80×8  ({gruesa.nx} × {gruesa.ny} = {gruesa.N} valores)")
    axs[0].set_xlabel("i (índice de la malla 80×8)"); axs[0].set_ylabel("j")
    axs[1].imshow(vx_int.T, origin="lower", aspect="auto", cmap="viridis", norm=norm,
                  extent=[-0.5, len(xf) - 0.5, -0.5, len(yf) - 0.5])
    axs[1].set_title(f"Después del spline cúbico natural: malla {len(xf) - 1}×{len(yf) - 1}  "
                     f"({len(xf)} × {len(yf)} = {len(xf) * len(yf)} valores)")
    axs[1].set_xlabel(f"i (índice de la malla {len(xf) - 1}×{len(yf) - 1})"); axs[1].set_ylabel("j")
    fig.colorbar(im, ax=axs, label="vx (m/s)", pad=0.01)
    ruta = os.path.join(a.carpeta, "final_interpolacion_80x8_a_400x40.png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("  figura:", ruta)

    # Figura 2: dónde está el error total
    fig, ax = plt.subplots(figsize=(11, 2.8))
    with np.errstate(divide="ignore"):
        le = np.log10(np.maximum(np.abs(vx_int - vx_ref), 1e-16))
    im = ax.imshow(le.T, origin="lower", aspect="auto", cmap="magma", vmin=-8, vmax=0,
                   extent=[0, gruesa.Nx * gruesa.h, 0, gruesa.Ny * gruesa.h])
    ax.set_title("log₁₀ |vx interpolado − vx de referencia|: el error se concentra en la entrada")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label="log₁₀ error", pad=0.01)
    ruta = os.path.join(a.carpeta, "final_interpolacion_error.png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("  figura:", ruta)


if __name__ == "__main__":
    main()
