"""Pruebas del modelo: fronteras, residuo y Jacobiano.  Correr con:  python -m pytest"""
import numpy as np
import pytest
import canal as cn


@pytest.mark.parametrize("salida,h,nu", [("cero", 1, 1), ("neumann", 1, 1), ("cero", 0.4, 2.0)])
def test_jacobiano_analitico_igual_al_numerico(salida, h, nu):
    c = cn.Canal(12, 4, salida=salida, h=h, nu=nu)
    v = cn.condicion_inicial(c, "exponencial")
    v = v + 0.01 * np.random.default_rng(0).standard_normal(v.size)
    dif = np.max(np.abs(cn.jacobiano(c, v).toarray() - cn.jacobiano_numerico(c, v)))
    assert dif < 1e-8


def test_conteo_de_nodos_80x8():
    c = cn.Canal(80, 8)
    assert c.N == 729 and c.n == 1458
    assert c.malla.mascara_interior().sum() == 553


def test_elementos_no_cero_jacobiano():
    c = cn.Canal(80, 8)
    assert cn.jacobiano(c, cn.condicion_inicial(c)).nnz == 553 * 12 + 352


def test_condicion_inicial_cumple_fronteras():
    c = cn.Canal(20, 6)
    v0 = cn.condicion_inicial(c)
    vx, vy = c.malla.separar(v0)
    assert np.all(vx[0, 1:-1] == c.V0)
    assert np.all(vx[:, 0] == 0) and np.all(vx[:, -1] == 0) and np.all(vx[-1, :] == 0)
    assert np.all(vy[0, :] == 0) and np.all(vy[:, 0] == 0)
    F = cn.residuo(c, v0)
    Fx, Fy = c.malla.separar(F)
    assert np.all(Fx[0, :] == 0) and np.all(Fx[:, 0] == 0) and np.all(Fy[:, -1] == 0)


def test_parametros_fisicos():
    c = cn.Canal(80, 8)
    assert c.c_conv == 0.5 and c.reynolds == 8           # ecuaciones de los avances
    f = cn.Canal(400, 40, h=0.2)
    assert f.c_conv == pytest.approx(0.1) and f.reynolds == pytest.approx(8)   # el mismo canal, más fino
    assert cn.Canal(400, 40).reynolds == 40               # la malla oficial con h = 1 es otro canal


@pytest.mark.parametrize("perfil", ["constante", "exponencial", "difusion"])
def test_vy0_se_respeta(perfil):
    c = cn.Canal(20, 6)
    _, vy = c.malla.separar(cn.condicion_inicial(c, perfil, vy0=0.05))
    assert np.max(np.abs(vy)) == pytest.approx(0.05, rel=0.05)
    assert np.all(vy[0, :] == 0) and np.all(vy[:, 0] == 0)


def test_perfil_desconocido():
    with pytest.raises(ValueError):
        cn.condicion_inicial(cn.Canal(10, 4), "otro")
