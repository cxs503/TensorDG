"""Independent continuous targets for smooth periodic power-law transport."""
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def reference(goal, power, final):
    """Two quadratures in different coordinates. Never used in mesh selection."""
    if power not in (1, 2, 3) or not 0 < final <= .18 or (power-1)*1.6*math.pi*final >= 1:
        raise ValueError("require smooth solution")

    def u(a):
        return .2+.8*math.sin(2*math.pi*a)

    def x(a):
        return a+final*u(a)**(power-1)

    def inverse(y):
        return brentq(lambda a: x(a)-y, y-2*final, y+2*final, xtol=1.e-15)

    def integrand(y, v):
        g = math.exp(-.5*((y-goal.center)/goal.width)**2)/(goal.width*math.sqrt(2*math.pi))
        return g*(.5*v*v if goal.energy else v)

    def material(a):
        jac = 1.
        if power != 1:
            jac += final*(power-1)*u(a)**(power-2)*1.6*math.pi*math.cos(2*math.pi*a)
        return jac*integrand(x(a), u(a))

    a0 = inverse(0.)
    val, err = quad(material, a0, a0+1, epsabs=1e-13, epsrel=1e-13, limit=200,
                    points=[inverse(goal.center)] if 0 < goal.center < 1 else None)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    euler = math.fsum(w*integrand(y, u(inverse(y)))/64
                      for j in range(32)
                      for y,w in zip((nodes+1+2*j)/64, weights))
    if not (abs(val-euler) < 2.e-12 and err < 2.e-12):
        raise ArithmeticError("reference checks disagree")
    return dict(material=val, eulerian=euler, quadrature_estimate=err)
