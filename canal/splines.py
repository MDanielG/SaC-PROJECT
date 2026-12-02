"""Interpolación con splines cúbicos (solo CubicSpline de SciPy).

Los nodos de la solución son enteros (h = 1). Un spline cúbico por coordenada da una
función continua sobre ellos. No agrega información nueva y solo es válido dentro del dominio.
Las figuras que lo usan están en graficas.py.
"""
import numpy as np
from scipy.interpolate import CubicSpline


def interpolar_2d(campo, xf, yf, bc_type="natural"):
    """Evalúa un campo (nx, ny) en las posiciones xf (m,) e yf (p,) con dos pasadas de CubicSpline.

    Paso 1: spline en x para cada columna j, evaluado en xf  -> (m, ny)
    Paso 2: spline en y para cada fila de ese resultado, evaluado en yf -> (m, p)
    """
    x = np.arange(campo.shape[0]); y = np.arange(campo.shape[1])
    tmp = CubicSpline(x, campo, axis=0, bc_type=bc_type)(xf)
    return CubicSpline(y, tmp, axis=1, bc_type=bc_type)(yf)
