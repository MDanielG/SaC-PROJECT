"""Valores iniciales de las matrices vx y vy (se asignan directamente, sin resolver ningún sistema).

Perfiles de vx:
  "constante"    vx = V0/2 en el interior (promedio entre la pared y la entrada). Es el de la presentación final.
  "exponencial"  vx = V0 exp(-pi i / Ny): cerca de V0 a la entrada y de 0 a la salida (criterio de la profesora).
  "difusion"     solución de Laplace(vx) = 0 con las mismas fronteras (sí resuelve un sistema lineal).
vy (flujo casi horizontal):
  "constante"    vy = vy0 * V0 en el interior.
  los demás      vy = vy0 * V0 sen(pi i / Nx) sen(pi j / Ny): una campana con máximo vy0 * V0 en el centro.
En todos los casos se imponen después las condiciones de frontera.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from . import fronteras

PERFILES = ("constante", "exponencial", "difusion")


def condicion_inicial(canal, perfil="constante", vy0=0.01):
    """Vector v0 con las fronteras ya impuestas."""
    m = canal.malla
    I, Jj = np.meshgrid(np.arange(m.nx), np.arange(m.ny), indexing="ij")
    if perfil == "constante":
        vx = np.full((m.nx, m.ny), 0.5 * canal.V0)
        vy = np.full((m.nx, m.ny), vy0 * canal.V0)
    elif perfil in ("exponencial", "difusion"):
        vx = canal.V0 * np.exp(-np.pi * I / m.Ny) if perfil == "exponencial" else solucion_difusion(canal)
        vy = vy0 * canal.V0 * np.sin(np.pi * I / m.Nx) * np.sin(np.pi * Jj / m.Ny)
    else:
        raise ValueError(f"perfil desconocido: {perfil}. Opciones: {PERFILES}")
    vx, vy = fronteras.aplicar(canal, vx, vy)
    return m.unir(vx, vy)


def solucion_difusion(canal):
    """Laplace(vx) = 0 con las mismas fronteras (problema de solo difusión)."""
    m = canal.malla
    A = sp.lil_matrix((m.N, m.N)); b = np.zeros(m.N)
    for i in range(m.nx):
        for j in range(m.ny):
            k = m.kx(i, j); t = m.tipo(i, j)
            A[k, k] = 1.0
            if t == "inlet":
                b[k] = canal.V0
            elif t == "outlet" and canal.salida == "neumann":
                A[k, m.kx(i - 1, j)] = -1.0
            elif t == "interior":
                A[k, k] = 4.0
                for a, c in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    A[k, m.kx(a, c)] = -1.0
    return spsolve(A.tocsc(), b).reshape(m.nx, m.ny)
