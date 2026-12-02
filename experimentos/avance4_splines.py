import canal as cn
from canal import graficas

c = cn.Canal(400, 40)
v0 = cn.condicion_inicial(c, "exponencial")
res = cn.newton(c, v0, "jacobi")

graficas.splines_perfiles(c, res.v, "resultados/splines_perfiles.png")
graficas.splines_perfiles(c, res.v, "resultados/splines_entrada.png", columnas=(2, 5, 10))
graficas.splines_mapa(c, res.v, "resultados/splines_mapa.png")