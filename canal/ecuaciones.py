"""Sistema no lineal F(v) = 0 (ecuaciones 4.60 y 4.61 discretizadas, presión constante).

Con diferencias centradas y paso h, multiplicando por h^2 / nu, cada nodo interior queda:
  F^x = 4 vx - (vxE + vxW + vxN + vxS) + c vx (vxE - vxW) + c vy (vxN - vxS)
  F^y = 4 vy - (vyE + vyW + vyN + vyS) + c vx (vyE - vyW) + c vy (vyN - vyS)
con c = h / (2 nu). Con h = nu = 1, c = 1/2 (las ecuaciones de los avances).
Nodos de frontera: ver fronteras.py
"""
import numpy as np
from . import fronteras

# vistas del nodo central y sus vecinos sobre los nodos interiores
_C = (slice(1, -1), slice(1, -1))
_E = (slice(2, None), slice(1, -1))
_W = (slice(None, -2), slice(1, -1))
_N = (slice(1, -1), slice(2, None))
_S = (slice(1, -1), slice(None, -2))


def residuo(canal, v):
    """Vector F(v) con las 2N ecuaciones."""
    vx, vy = canal.malla.separar(v)
    c = canal.c_conv
    Fx = np.zeros_like(vx)
    Fy = np.zeros_like(vy)
    for F, f in ((Fx, vx), (Fy, vy)):
        F[_C] = (4 * f[_C] - (f[_E] + f[_W] + f[_N] + f[_S])
                 + c * vx[_C] * (f[_E] - f[_W])
                 + c * vy[_C] * (f[_N] - f[_S]))
    fronteras.residuo(canal, vx, vy, Fx, Fy)
    return canal.malla.unir(Fx, Fy)
