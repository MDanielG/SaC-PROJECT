"""Parámetros de la simulación. Cambiar aquí los valores por defecto."""
from dataclasses import dataclass


@dataclass
class Parametros:
    # Dominio (número de intervalos; los puntos son Nx+1 por Ny+1)
    Nx: int = 80
    Ny: int = 8
    h: float = 1.0                  # paso de la malla (1 como en el libro)
    nu: float = 1.0                 # viscosidad
    # Velocidad de entrada
    V0: float = 1.0
    # Condición de salida: "cero" (vx = 0) o "neumann" (vx(Nx) = vx(Nx-1))
    salida: str = "cero"
    # Valores iniciales: "constante", "exponencial" o "difusion"; vy0 = tamaño de vy inicial (× V0)
    perfil_inicial: str = "constante"
    vy0: float = 0.01
    # Newton-Raphson
    metodo: str = "jacobi"          # inversa, directo, richardson, jacobi, gauss-seidel, ...
    tol_newton: float = 1e-10       # ||F||inf < tol_newton
    max_newton: int = 30
    # Sistema lineal J h = -F (métodos iterativos)
    tol_lineal: float = 1e-12       # ||b - J h||inf < tol_lineal
    max_lineal: int = 200_000
    # Interpolación con spline cúbico natural hasta la malla oficial (400 intervalos a lo largo):
    # cada celda se parte en factor × factor, con factor = Nx_oficial / Nx (5 para 80x8)
    Nx_oficial: int = 400
