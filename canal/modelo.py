"""El problema físico: la malla más los datos del canal (V0, viscosidad y condición de salida)."""
from .malla import Malla


class Canal:
    """Canal 2D de largo Nx*h y ancho Ny*h.

    h   paso de la malla (por defecto 1, como en el libro)
    nu  viscosidad cinemática (por defecto 1)
    Con h = nu = 1 se recuperan exactamente las ecuaciones de los avances 1 a 3.
    """

    def __init__(self, Nx=80, Ny=8, V0=1.0, salida="cero", h=1.0, nu=1.0):
        if salida not in ("cero", "neumann"):
            raise ValueError("salida debe ser 'cero' o 'neumann'")
        if nu <= 0:
            raise ValueError("la viscosidad nu debe ser positiva")
        self.malla = Malla(Nx, Ny, h)
        self.V0 = float(V0)
        self.salida = salida
        self.nu = float(nu)

    @classmethod
    def desde_parametros(cls, p):
        return cls(p.Nx, p.Ny, p.V0, p.salida, p.h, p.nu)

    @property
    def c_conv(self):
        """Coeficiente de la convección en la ecuación discreta: h / (2 nu). Vale 1/2 con h = nu = 1."""
        return self.malla.h / (2.0 * self.nu)

    @property
    def reynolds(self):
        """Número de Reynolds con el ancho del canal: Re = V0 * (Ny*h) / nu."""
        return self.V0 * self.malla.Ny * self.malla.h / self.nu

    # atajos a la malla
    def __getattr__(self, nombre):
        if nombre == "malla":
            raise AttributeError(nombre)
        return getattr(self.malla, nombre)

    def __repr__(self):
        extra = "" if self.nu == 1 else f", nu={self.nu:g}"
        return f"Canal({self.malla}, V0={self.V0:g}{extra}, salida='{self.salida}', Re={self.reynolds:g})"
