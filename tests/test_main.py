"""Prueba de humo del punto de entrada (sin figuras)."""
import pytest
import main


def test_main_80x8_converge(capsys):
    assert main.main(["--sin-graficas"]) == 0
    salida = capsys.readouterr().out
    assert "convergió en 4 pasos" in salida
    assert "401 x 41 nodos" in salida


def test_malla_invalida():
    with pytest.raises(SystemExit):
        main.leer_argumentos(["--malla", "80por8"])
