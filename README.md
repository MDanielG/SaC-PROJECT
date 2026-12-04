# Simulación de flujo en un canal 2D (Navier–Stokes)

**Grupo 12 · Simulación y computación numérica (750016C) · 2026-II**
Paula Mariana Murillo · María José González · Sergio Ernesto Patiño · Daniel Andrés Micolta

Flujo incompresible y estacionario en un canal sin obstáculos. Las ecuaciones 4.60 y 4.61 del libro *Computational Problems for Physics* (ejercicio «Flow over Submerged Beam», sin la viga) se discretizan con diferencias finitas, el sistema no lineal se resuelve con **Newton–Raphson**, cada paso de Newton con un **método iterativo** (Jacobi por defecto), y la solución de la malla reducida 80×8 se lleva a la malla oficial 400×40 con un **spline cúbico natural en dos variables**.

Versión: **4.0 (final)**. El historial de cada avance está en [`CAMBIOS.md`](CAMBIOS.md).

## Inicio rápido

```
pip install -r requirements.txt
python main.py                    # 80x8 con Jacobi + interpolación a 400x40 + figuras en resultados/
python -m pytest                  # 27 pruebas
```

Salida esperada de `python main.py`:

```
k= 0  ||F||inf = 8.775e-01   iteraciones lineales = 615
k= 1  ||F||inf = 1.685e-01   iteraciones lineales = 574
k= 2  ||F||inf = 2.994e-03   iteraciones lineales = 422
k= 3  ||F||inf = 1.390e-06   iteraciones lineales = 245
k= 4  ||F||inf = 1.363e-12
convergió en 4 pasos de Newton, 1856 iteraciones lineales
Interpolación con spline cúbico natural: 81 x 9 -> 401 x 41 nodos (malla 400x40)
```

## El modelo

**Ecuaciones (presión constante, por eso desaparece su término):**

```
ν (∂²vx/∂x² + ∂²vx/∂y²) = vx ∂vx/∂x + vy ∂vx/∂y        (4.60)
ν (∂²vy/∂x² + ∂²vy/∂y²) = vx ∂vy/∂x + vy ∂vy/∂y        (4.61)
```

**Discretización.** Diferencias centradas de orden h² en una malla de Nx×Ny intervalos (nodos i = 0…Nx, j = 0…Ny). Multiplicando por h²/ν, cada nodo interior da:

```
Fx = 4vx − (vxE + vxW + vxN + vxS) + c·vx·(vxE − vxW) + c·vy·(vxN − vxS) = 0
Fy = 4vy − (vyE + vyW + vyN + vyS) + c·vx·(vyE − vyW) + c·vy·(vyN − vyS) = 0
```

con c = h/(2ν) (c = ½ con h = ν = 1, los valores del proyecto). El sistema es **no lineal** (productos de incógnitas) y **acoplado** (Fx contiene a vy).

**Fronteras:**

| Frontera | Nodos | Condición |
|---|---|---|
| Entrada | i = 0, 1 ≤ j ≤ Ny−1 | vx = V0, vy = 0 |
| Pared inferior y superior | j = 0 y j = Ny | vx = vy = 0 |
| Salida | i = Nx, 1 ≤ j ≤ Ny−1 | vx = vy = 0 (opción `--salida neumann`: vx(Nx) = vx(Nx−1)) |
| Esquinas | las 4 | vx = vy = 0 (gana la pared) |

**Tamaño.** 80×8 → 81×9 = 729 nodos → **1458 incógnitas**. La malla oficial 400×40 tiene 32 882.

## Los métodos

1. **Newton–Raphson:** J(vₖ)·hₖ = −F(vₖ), vₖ₊₁ = vₖ + hₖ, hasta ‖F‖∞ < 10⁻¹⁰. El Jacobiano J (1458×1458, 0,33 % de elementos no nulos) se calcula analíticamente como matriz dispersa y se verifica contra el Jacobiano numérico.
2. **Sistema lineal J·h = −F** con métodos de la forma x⁽ᵏ⁾ = (I − Q⁻¹A)·x⁽ᵏ⁻¹⁾ + Q⁻¹b, hasta ‖b − J·h‖∞ < 10⁻¹²:

   | Método | Q | Radio espectral (80×8) | Resultado |
   |---|---|---|---|
   | Richardson | I | 6,85 | diverge |
   | **Jacobi** (por defecto) | D | 0,962 | converge; el más rápido en tiempo |
   | Gauss–Seidel | D + L | 0,925 | converge con la mitad de iteraciones, pero es secuencial |

   También están la inversa (Avance 2), el método directo LU, gradiente descendente y gradiente conjugado. J **no** es diagonalmente dominante (‖G‖∞ ≈ 1,16 con los valores iniciales), pero Jacobi converge porque ρ < 1.
3. **Spline cúbico natural en 2D** (`scipy.interpolate.CubicSpline(..., bc_type="natural")`): primero en x para cada fila (81 → 401 puntos) y luego en y para cada columna (9 → 41). Pasa exactamente por los 729 nodos; después se reimponen las fronteras, porque junto a la entrada el spline se pasa de V0.

## Resultados de referencia

| Corrida | Comando | Newton | Iteraciones lineales | Tiempo |
|---|---|---|---|---|
| 80×8, valor inicial constante | `python main.py` | 4 pasos | 1856 | 0,02 s |
| 80×8, valor inicial exponencial | `python main.py --inicial exponencial` | 4 pasos | 1646 (Gauss–Seidel: 821) | 0,03 s |
| 400×40 directo, h = 1 | `python main.py --malla 400x40` | 5 pasos | 41 325 | ≈ 11 s |
| Mismo canal de 80×8 en malla fina | `python main.py --malla 400x40 --h 0.2` | 4 pasos | 38 623 | ≈ 11 s |

**Validación de la interpolación** (`python -m experimentos.final_interpolacion`), error máximo de vx frente al mismo canal resuelto en la malla fina:

| Caso | x ≥ 2 | x ≥ 5 | Junto a la entrada (x = 0,2) |
|---|---|---|---|
| Total: 80×8 + spline | 1,2·10⁻² | 6,6·10⁻³ | 0,30 |
| Solo el spline natural | 7,6·10⁻⁴ | 1,1·10⁻⁴ | 0,30 |
| Solo interpolación lineal | 1,9·10⁻² | 8,4·10⁻³ | 0,37 |

El spline casi no agrega error; el error total viene de calcular en una malla gruesa y se concentra en la entrada, donde vx salta de V0 a 0 en las esquinas.

## Cómo se usa

```
python main.py                                    # 80x8, Jacobi, interpolación a 400x40, figuras
python main.py --malla 400x40                     # la malla oficial resuelta directo (h = 1, Re = 40)
python main.py --malla 400x40 --h 0.2             # el mismo canal de 80x8 en malla fina (Re = 8)
python main.py --metodo gauss-seidel              # otro método lineal (ver --listar)
python main.py --metodo inversa --diagnostico     # método del Avance 2 + pruebas de convergencia
python main.py --inicial exponencial --vy0 0.01   # otro valor inicial
python main.py --sin-graficas                     # solo números
python main.py --help                             # todas las opciones

python -m experimentos.final_interpolacion        # validación de la interpolación + figuras
python -m experimentos.avance3_comparacion --mallas 80x8 100x10 200x20 400x40
python -m experimentos.avance3_figuras
python -m pytest
```

## Figuras que genera `main.py`

En `resultados/`, con el prefijo `canal_<malla>_<método>_`:

| Archivo | Qué muestra |
|---|---|
| `campos.png` | vx, vy, rapidez y divergencia de la solución |
| `iteraciones.png` | vx y vy en cada paso de Newton |
| `entrada.png` | Zoom a la entrada: solución, valor inicial y diferencia |
| `log.png` | log₁₀ vx: el decaimiento a lo largo del canal |
| `convergencia.png` | ‖F‖∞ por paso de Newton |
| `splines_perfiles_vx.png`, `_vy.png` | Perfiles verticales: nodos, spline natural y lineal |
| `splines_mapa_vx.png`, `_vy.png` | Malla calculada arriba y malla interpolada a 400×40 abajo |

## Estructura del código

```
SaC-PROJECT-Sergio/
├── main.py                  Punto de entrada: una simulación completa
├── canal/                   El paquete
│   ├── config.py            Valores por defecto (malla, h, ν, V0, tolerancias, método)
│   ├── malla.py             Numeración de nodos e incógnitas, vector <-> matrices
│   ├── modelo.py            El canal: malla + V0 + ν + salida; c = h/(2ν) y Reynolds
│   ├── fronteras.py         Condiciones de frontera (valores, filas de F y de J)
│   ├── ecuaciones.py        Sistema no lineal F(v) = 0
│   ├── jacobiano.py         Jacobiano analítico (disperso) y numérico
│   ├── inicializacion.py    Valores iniciales de vx y vy
│   ├── lineales.py          Richardson, Jacobi, Gauss–Seidel y gradientes
│   ├── newton.py            Newton–Raphson
│   ├── convergencia.py      Dominancia diagonal, ‖G‖∞ y radio espectral
│   ├── splines.py           Spline cúbico natural en 2D y reimposición de fronteras
│   └── graficas.py          Mapas de calor y gráficas
├── experimentos/            Scripts que producen los resultados de cada avance
├── tests/                   Pruebas automáticas (pytest)
├── CAMBIOS.md               Qué cambió en cada avance
└── requirements.txt
```

| Quiero cambiar… | Archivo |
|---|---|
| Valores por defecto | `canal/config.py` |
| Una condición de frontera | `canal/fronteras.py` (valores, residuo y filas del Jacobiano, los tres juntos) |
| Las ecuaciones interiores | `canal/ecuaciones.py` **y** `canal/jacobiano.py` (luego `python -m pytest`: la prueba del Jacobiano numérico detecta si quedaron distintos) |
| Los valores iniciales | `canal/inicializacion.py` |
| Agregar un método lineal | `canal/lineales.py`: la función y su entrada en `METODOS` |
| La interpolación | `canal/splines.py` |
| Cómo se ven las figuras | `canal/graficas.py` (`CMAP_VX`, `GAMMA_VX`) |
