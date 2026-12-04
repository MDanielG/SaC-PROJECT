# Registro de cambios

## Versión final 4.0 (diciembre de 2026, después de la sustentación)

**Errores corregidos**
- **Valor inicial de vy.** `condicion_inicial` ponía vy = 0,01 constante con cualquier perfil e ignoraba el argumento `vy0`. El perfil exponencial (y el de difusión) debía usar la campana vy = vy0·V0·sen(πi/Nx)·sen(πj/Ny), como dice el Avance 3. Por eso fallaban 3 pruebas: las cifras de referencia (1646 y 821 iteraciones, ρ = 0,962) se volvieron a obtener exactamente. El perfil "constante" (0,5 y 0,01, el de la presentación) no cambia.
- **`vy0`, `max_newton` y `max_lineal` de `config.py` no se usaban.** Ahora `main.py` los pasa (`--vy0`, `--max-newton`, `--max-lineal`).
- **Conteo de dominancia diagonal.** Se contaban solo las filas con |J_ii| < Σ|J_ij|; la dominancia diagonal estricta exige |J_ii| > Σ|J_ij|, así que las filas con igualdad tampoco la cumplen. Con los valores iniciales exponenciales son 887 filas (antes 886). La conclusión no cambia: J no es diagonalmente dominante.
- **`--malla` mal escrita** (por ejemplo `80por8`) producía un error de Python; ahora da un mensaje claro.
- **Interpolación de una malla que ya es 400×40:** el factor 5 fijo la llevaba a 2000×200. Ahora el factor se calcula para llegar a 400 intervalos (5 para 80×8, 1 para 400×40, sin mapas de interpolación).
- Gradiente conjugado con ecuaciones normales: faltaba la detección de divergencia que tienen los demás métodos. Jacobi avisa si la diagonal tiene ceros.

**Mejoras**
- **Paso h y viscosidad ν como parámetros** (`Canal(..., h=1, nu=1)`, `--h`, `--nu`). La ecuación discreta usa c = h/(2ν) donde antes había ½; con h = ν = 1 todo da exactamente igual que en los avances. Permite resolver el mismo canal de 80×8 en una malla fina (`--malla 400x40 --h 0.2`) y muestra el número de Reynolds (8 para 80×8, 40 para 400×40 con h = 1).
- **Nuevo experimento `experimentos/final_interpolacion.py`:** interpola 80×8 → 400×40, resuelve el mismo canal en la malla fina como referencia y mide el error por zonas. Reproduce las cifras de la presentación: error total 1,2·10⁻² (x ≥ 2) y 0,30 en la entrada; solo el spline 7,6·10⁻⁴, solo la interpolación lineal 1,9·10⁻².
- Mapas de interpolación con títulos y ejes en índices de cada malla (80×8 arriba, 400×40 abajo).
- `main.py` informa la interpolación (81×9 → 401×41) y devuelve un código de salida (0 si converge).
- Pruebas nuevas: Jacobiano con h y ν distintos de 1, parámetros físicos, `vy0`, perfil desconocido, cifras de la presentación final y prueba de humo de `main.py`. En total, 27 pruebas.

## Avance final · interpolación a 400 × 40 (diciembre de 2026)

- `canal/splines.py`: nuevas funciones `malla_fina` e `interpolar_campos`. Esta última interpola vx y vy con `CubicSpline(..., bc_type="natural")` en x y luego en y, y **vuelve a imponer las condiciones de frontera** con `fronteras.aplicar`. Sin ese paso, el spline llega a vx ≈ 1,08 entre los nodos de la entrada, porque vx salta de V0 a 0 en las esquinas.
- `splines_mapa` (en `canal/graficas.py`) usa ahora `interpolar_campos` y su valor por defecto pasó de `fx=4, fy=8` (321 × 65 nodos) a `fx=5, fy=5`: 401 × 41 nodos, la malla oficial de 400 × 40.
- Nuevas pruebas en `tests/test_splines.py`: tamaño 401 × 41, paso exacto por los 729 nodos, sobrepaso sin reimponer y fronteras reimpuestas.

## Avance 3 · versión 3.0 (noviembre de 2026)

**Modelo**
- **Fronteras corregidas** según la profesora:
  - El borde superior pasó a ser una pared (vx = vy = 0). Antes tenía vx = V0.
  - En la salida, vx = 0. Antes era vx(Nx) = vx(Nx−1), que queda como opción `salida="neumann"`.
  - Las cuatro esquinas son pared.
- **Valor inicial por defecto:** vx = V0·e^(−π·i/Ny), vy = 0,01·sen(πi/Nx)·sen(πj/Ny).

**Métodos**
- Newton ya no usa la inversa: resuelve J·h = −F con métodos iterativos. Están disponibles Richardson, Jacobi, Gauss–Seidel, gradiente descendente, gradiente conjugado y gradiente conjugado sobre las ecuaciones normales.
- La inversa (`--metodo inversa`) y el método directo LU (`--metodo directo`) se conservan para comparar.
- Gauss–Seidel usa una sustitución hacia adelante por bandas (LAPACK `dtbtrs`).
- Se agregaron pruebas de convergencia antes de iterar: dominancia diagonal, ‖I − Q⁻¹J‖∞ y radio espectral.
- El Jacobiano se arma como matriz dispersa. Por eso ya se puede usar la malla oficial de 400 × 40.

**Código**
- El código se reorganizó en el paquete modular `canal/`, con `main.py` como punto de entrada.
- Se agregaron pruebas automáticas en `tests/`.
- Los mapas de calor de vx usan la escala de colores viridis, como en los avances anteriores. Se cambia en `CMAP_VX`, dentro de `canal/graficas.py`.
- Este proyecto reemplaza a los archivos sueltos anteriores:
  - `navier_stokes_avance2.py`
  - `navier_stokes_avance2_valores_constantes.py`
  - `navier_stokes_avance3.py`
  - `Navier_Stockes.py`

**Resultados de referencia en 80 × 8** (verificados en `tests/test_newton.py`):
- 4 pasos de Newton.
- Iteraciones lineales totales: 1646 con Jacobi y 821 con Gauss–Seidel.
- Radio espectral: 0,962 para Jacobi, 0,925 para Gauss–Seidel y 6,85 para Richardson, que diverge.

## Avance 2

- Sistema no lineal F(v) = 0 con 1458 ecuaciones (malla de 80 × 8).
- Jacobiano analítico verificado contra el numérico.
- Newton–Raphson con la inversa explícita del Jacobiano. Convergencia cuadrática en 4 iteraciones.
- Fronteras de entonces (luego corregidas): borde superior con vx = V0 y salida con derivada cero.

**No se trajo a esta versión**, porque eran pruebas puntuales del Avance 2:
- Newton alternado (bloque vx y luego bloque vy).
- El método de punto fijo.
- Los experimentos con Jacobianos mal derivados.

## Avance 1

- Malla de 80 × 8 (proporción 10:1 de la oficial de 400 × 40) con 729 nodos y 1458 incógnitas.
- Discretización con diferencias centradas y tipos de ecuación según la posición del nodo.
