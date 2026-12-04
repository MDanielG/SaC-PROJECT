"""Punto de entrada: corre una simulación completa.

Ejemplos:
  python main.py                                  # 80x8, Jacobi, valores por defecto + interpolación a 400x40
  python main.py --malla 400x40                   # resolver directo la malla oficial (h = 1)
  python main.py --malla 400x40 --h 0.2           # el mismo canal de 80x8, resuelto en malla fina
  python main.py --metodo inversa --diagnostico   # método del Avance 2 + pruebas de convergencia
  python main.py --listar                         # muestra los métodos disponibles
"""
import argparse
import sys
import numpy as np
import canal as cn
from canal import Parametros, lineales
from canal.newton import METODOS_DIRECTOS
from canal.inicializacion import PERFILES


def leer_malla(texto):
    try:
        Nx, Ny = (int(x) for x in texto.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"malla '{texto}': use el formato NxxNy, por ejemplo 80x8")
    if Nx < 2 or Ny < 2:
        raise argparse.ArgumentTypeError("la malla necesita al menos 2 intervalos en cada dirección")
    return Nx, Ny


def leer_argumentos(argv=None):
    p = Parametros()
    ap = argparse.ArgumentParser(description="Flujo en un canal 2D con Newton-Raphson")
    ap.add_argument("--malla", type=leer_malla, default=(p.Nx, p.Ny),
                    help=f"Nx x Ny, por ejemplo 80x8 o 400x40 (por defecto {p.Nx}x{p.Ny})")
    ap.add_argument("--h", type=float, default=p.h, help="paso de la malla (por defecto 1)")
    ap.add_argument("--nu", type=float, default=p.nu, help="viscosidad (por defecto 1)")
    ap.add_argument("--v0", type=float, default=p.V0, help="velocidad de entrada")
    ap.add_argument("--salida", default=p.salida, choices=["cero", "neumann"])
    ap.add_argument("--inicial", default=p.perfil_inicial, choices=PERFILES)
    ap.add_argument("--vy0", type=float, default=p.vy0, help="tamaño de vy inicial (× V0)")
    ap.add_argument("--metodo", default=p.metodo,
                    choices=list(METODOS_DIRECTOS) + list(lineales.METODOS))
    ap.add_argument("--tol", type=float, default=p.tol_newton, help="tolerancia de Newton")
    ap.add_argument("--tol-lineal", type=float, default=p.tol_lineal, help="tolerancia del sistema lineal")
    ap.add_argument("--max-newton", type=int, default=p.max_newton)
    ap.add_argument("--max-lineal", type=int, default=p.max_lineal)
    ap.add_argument("--factor", type=int, default=None,
                    help=f"refinamiento de la interpolación; por defecto llega a {p.Nx_oficial} intervalos "
                         f"(5 para 80x8, 1 = sin interpolar)")
    ap.add_argument("--diagnostico", action="store_true", help="pruebas de convergencia antes de iterar")
    ap.add_argument("--sin-graficas", action="store_true")
    ap.add_argument("--carpeta", default="resultados", help="dónde guardar las figuras")
    ap.add_argument("--listar", action="store_true", help="mostrar los métodos disponibles y salir")
    a = ap.parse_args(argv)
    a.Nx, a.Ny = a.malla
    return a


def main(argv=None):
    a = leer_argumentos(argv)
    if a.listar:
        for k, v in METODOS_DIRECTOS.items(): print(f"  {k:28s} {v}")
        for k, (_, v) in lineales.METODOS.items(): print(f"  {k:28s} {v}")
        return 0

    canal = cn.Canal(a.Nx, a.Ny, a.v0, a.salida, h=a.h, nu=a.nu)
    if a.factor is None:
        a.factor = cn.splines.factor_hasta(canal, Parametros().Nx_oficial)
    print(canal)
    v0 = cn.condicion_inicial(canal, a.inicial, vy0=a.vy0)

    if a.diagnostico:
        print("\nPruebas de convergencia con los valores iniciales:")
        cn.convergencia.imprimir(cn.convergencia.diagnostico(canal, v0, densa=canal.n <= 3000))

    print(f"\nNewton-Raphson con {cn.nombre_metodo(a.metodo)}:")
    res = cn.newton(canal, v0, a.metodo, tol=a.tol, max_iter=a.max_newton,
                    tol_lineal=a.tol_lineal, max_lineal=a.max_lineal, verbose=True)
    estado = "convergió" if res.convergio else f"NO convergió ({res.motivo})"
    print(f"\n{estado} en {res.iteraciones} pasos de Newton, "
          f"{res.iter_lineales_total} iteraciones lineales, {res.tiempo:.2f} s")

    vx, vy = canal.malla.separar(res.v)
    jc = canal.Ny // 2
    print(f"vx en el centro (j = {jc}):",
          ", ".join(f"i={i}: {vx[i, jc]:.4g}" for i in (1, 5, 10, 20, canal.Nx // 2) if i <= canal.Nx))
    print(f"máx |vy| = {np.max(np.abs(vy)):.1e}")

    if res.convergio and a.factor > 1:
        vxf, _, xf, yf = cn.interpolar_campos(canal, res.v, a.factor, a.factor)
        print(f"\nInterpolación con spline cúbico natural: {canal.nx} x {canal.ny} -> "
              f"{len(xf)} x {len(yf)} nodos (malla {len(xf) - 1}x{len(yf) - 1}), "
              f"máx vx interpolado = {vxf.max():.4f}")

    if not a.sin_graficas and res.convergio:
        paso = "" if a.h == 1 else f"_h{a.h:g}"
        prefijo = f"canal_{a.Nx}x{a.Ny}{paso}_{a.metodo}"
        for ruta in cn.graficas.todas(canal, res, v0, a.carpeta, prefijo, a.factor, a.factor):
            print("  figura:", ruta)
    return 0 if res.convergio else 1


if __name__ == "__main__":
    sys.exit(main())
