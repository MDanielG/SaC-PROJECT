"""Interpolación con splines cúbicos naturales en dos variables (CubicSpline de SciPy).

Se trabaja en índices de nodo (0..Nx, 0..Ny): como la malla es uniforme, el spline es el
mismo que en coordenadas físicas x = i*h. Producto tensorial: un spline en x por cada fila y
luego uno en y por cada columna. No agrega información nueva y solo es válido dentro del dominio.
Las figuras que lo usan están en graficas.py; la validación, en experimentos/final_interpolacion.py.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from . import fronteras


def interpolar_2d(campo, xf, yf, bc_type="natural"):
    """Evalúa un campo (nx, ny) en las posiciones xf (m,) e yf (p,) con dos pasadas de CubicSpline.

    Paso 1: spline en x para cada fila j (valores a lo largo del canal), evaluado en xf -> (m, ny)
    Paso 2: spline en y para cada columna de ese resultado, evaluado en yf             -> (m, p)
    bc_type="natural": segunda derivada nula en los dos extremos de cada spline.
    """
    x = np.arange(campo.shape[0]); y = np.arange(campo.shape[1])
    tmp = CubicSpline(x, campo, axis=0, bc_type=bc_type)(xf)
    return CubicSpline(y, tmp, axis=1, bc_type=bc_type)(yf)


def factor_hasta(canal, Nx_oficial=400):
    """Factor de refinamiento que lleva la malla a Nx_oficial intervalos (5 para 80x8, 1 si ya llega)."""
    return max(1, round(Nx_oficial / canal.Nx))


def malla_fina(canal, fx=5, fy=5):
    """Posiciones de la malla fina sobre el mismo canal: cada celda se parte en fx × fy.

    Con 80x8 y fx = fy = 5 se obtiene la malla oficial: 401 x 41 nodos (400 x 40 intervalos).
    """
    if fx < 1 or fy < 1:
        raise ValueError("los factores de refinamiento deben ser >= 1")
    xf = np.linspace(0, canal.Nx, fx * canal.Nx + 1)
    yf = np.linspace(0, canal.Ny, fy * canal.Ny + 1)
    return xf, yf


def interpolar_campos(canal, v, fx=5, fy=5):
    """Interpola vx y vy a la malla fina y vuelve a imponer las condiciones de frontera.

    El spline pasa por todos los nodos, pero entre los nodos de la entrada se pasa de V0
    (llega a ~1,08 con V0 = 1) porque vx salta de V0 a 0 en las esquinas. Por eso, después de
    interpolar, se fijan otra vez los valores de frontera con fronteras.aplicar, que trabaja
    por posición (primera/última fila y columna) y sirve igual en la malla fina.

    xf, yf están en índices de la malla gruesa (paso 1/fx y 1/fy); la malla fina tiene paso h/fx.
    Devuelve (vx_fino, vy_fino, xf, yf).
    """
    vx, vy = canal.malla.separar(v)
    xf, yf = malla_fina(canal, fx, fy)
    vxf = interpolar_2d(vx, xf, yf)
    vyf = interpolar_2d(vy, xf, yf)
    vxf, vyf = fronteras.aplicar(canal, vxf, vyf)
    return vxf, vyf, xf, yf
