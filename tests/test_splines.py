"""Pruebas de la interpolación a la malla fina.  Correr con:  python -m pytest"""
import numpy as np
import pytest
import canal as cn
from canal.splines import interpolar_campos, interpolar_2d, malla_fina


@pytest.fixture(scope="module")
def solucion():
    c = cn.Canal(80, 8)
    res = cn.newton(c, cn.condicion_inicial(c, "constante"), "directo")
    return c, res.v


def test_tamano_malla_oficial(solucion):
    c, v = solucion
    vxf, vyf, xf, yf = interpolar_campos(c, v)
    assert vxf.shape == (401, 41) and vyf.shape == (401, 41)


def test_pasa_por_los_nodos(solucion):
    c, v = solucion
    vx, _ = c.malla.separar(v)
    vxf, _, _, _ = interpolar_campos(c, v)
    assert np.max(np.abs(vxf[::5, ::5] - vx)) < 1e-12


def test_sin_reimponer_el_spline_se_pasa_de_V0(solucion):
    c, v = solucion
    vx, _ = c.malla.separar(v)
    xf, yf = malla_fina(c)
    assert interpolar_2d(vx, xf, yf).max() > 1.05 * c.V0


def test_fronteras_reimpuestas(solucion):
    c, v = solucion
    vxf, vyf, _, _ = interpolar_campos(c, v)
    assert np.all(vxf[0, 1:-1] == c.V0)                     # entrada
    assert np.all(vxf[:, 0] == 0) and np.all(vxf[:, -1] == 0)  # paredes y esquinas
    assert np.all(vxf[-1, :] == 0)                          # salida (cero)
    assert np.all(vyf[[0, -1], :] == 0) and np.all(vyf[:, [0, -1]] == 0)


def test_sobrepaso_interior_pequeno(solucion):
    """Lejos del borde el spline puede pasarse un poco de V0 junto a la entrada (~0,3 %)."""
    c, v = solucion
    vxf, _, _, _ = interpolar_campos(c, v)
    assert vxf.max() < 1.01 * c.V0
