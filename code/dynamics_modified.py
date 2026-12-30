#
# OPTCON-RL 2026/2027
# Dynamics of the system: pendulum
# Discrete-time nonlinear dynamics (Forward Euler) and its gradients
#
# This is the only file that defines the system. To work on another system,
# change the dimensions, the parameters and the function dynamics.
#

import numpy as np
import sympy as sp

ns = 6  # number of states (2 for the pendulum)
ni = 2    # number of inputs (1 for the pendulum)
dt = 1e-2 # discretization stepsize - (Forward Euler for the pendulum, Runge-Kutta 4th order for the cart-pole)

# Dynamics parameters (set 2 parameters)
"""Mc = 2
m1, m2 = 1, 0.5 
l1, l2 = 0.8, 0.6
lc1, lc2 = 0.4, 0.3
I1, I2 = 0.05, 0.015
kk = 2
f0, f1, f2 = 0.5, 0.1, 0.1"""

mm = 0.4
ll = 0.2
bb = 1


def dynamics(xx, uu, jac=True):
"""
    Discrete-time nonlinear dynamics of a pendulum

      x_{t+1} = f(x_t, u_t),   x = [theta, theta_dot],   u = torque

    Args
      - xx \\in \\R^ns state at time t
      - uu \\in \\R^ni input at time t
      - jac: if False, the gradients are not computed

    Return
      - next state xx_{t+1}                        shape (ns,)
      - gradient of f wrt x, at xx,uu   (dfx)      shape (ns, ns)
      - gradient of f wrt u, at xx,uu   (dfu)      shape (ni, ns)
        (dfx and dfu are None if jac is False)

    Note: dfx and dfu are gradients, i.e., the linearization is
      A = dfx.T,   B = dfu.T

    Example
      xxp, dfx, dfu = dyn.dynamics(xx[:,tt], uu[:,tt])
      At, Bt = dfx.T, dfu.T
      xxp = dyn.dynamics(xx[:,tt], uu[:,tt], jac=False)[0]"""
  

  xx = np.asarray(xx, dtype=float)
  uu = np.asarray(uu, dtype=float)

  xxp = np.zeros((ns,)) # x_{t+1} = (x_{1, t+1}, ..., x_{ns, t+1})^T

  xxp[0] = xx[0] + dt * xx[1] # x_{1, t+1} = ...
  xxp[1] = xx[1] + dt * (- (gg / ll) * np.sin(xx[0]) - (bb / (mm * ll)) * xx[1] + (1 / (mm * (ll ** 2))) * uu[0]) # x_{2, t+1} = ...

  if not jac:
    return xxp, None, None

  # Gradient

  dfx = np.zeros((ns, ns))
  dfu = np.zeros((ni, ns))

  #df1
  dfx[0,0] = 1
  dfx[1,0] = dt

  dfu[0,0] = 0

  #df2
  dfx[0,1] = - dt * gg / ll * np.cos(xx[0])
  dfx[1,1] = 1 + dt * (- bb / (mm * ll))

  dfu[0,1] = dt / (mm * (ll ** 2))


  ##########
  ##########CODE
  ##########
    # definition of the symbolic values (lab 3)
  """pp, th1, th2, dpp, dth1, dth2, FF, tau = sp.symbols('p th1 th2 dpp dth1 dth2 FF tau')
  xx_sym = sp.Matrix([pp, th1, th2, dpp, dth1, dth2])
  uu_sym = sp.Matrix([FF, tau])

  # definition of the continuous-time dynamics
  aa = m1*lc1 + m2*l1
  bb = m2*lc2
  c1 = sp.cos(th1)
  s1 = sp.sin(th1)
  c12 = sp.cos(th1 + th2)
  s12 = sp.sin(th1 + th2)

  M22 = I1 + I2 + (lc1**2)*m1 + m2*(l1**2 + 2*l1*lc2*sp.cos(th2) + lc2**2)
  M23 = I2 + lc2*m2*(l1*sp.cos(th2) + lc2)
  MM = sp.Matrix([[(Mc + m1 + m2), (aa*c1 + bb*c12), bb*c12], 
                [(aa*c1 + bb*c12), M22, M23], 
                [(bb*c12), M23, (I2 + (lc2**2)*m2)]])
  CC = sp.Matrix([[0, (-aa*dth1*s1 - bb*(dth1 + dth2)*s12), (-bb*(dth1 + dth2)*s12)], 
                [0, (-l1*lc2*m2*dth2*sp.sin(th2)), (-l1*lc2*m2*(dth1 + dth2)*sp.sin(th2))], 
                [0, (l1*lc2*m2*dth1*sp.sin(th2)), 0]])
  KK = sp.Matrix([[0], [0], [kk*th2]])
  Fv = sp.Matrix([[f0, 0, 0], [0, f1, 0], [0, 0, f2]])

  dq = sp.Matrix([dpp, dth1, dth2]) #robotic vector for dynamics
  Gamma = sp.Matrix([FF, tau, 0])

  # M.LUsolve(b) solves the equation Mx=b for x
  ddq = MM.LUsolve(Gamma - CC*dq - Fv*dq + KK)

  # dynamics equation of our system (symbolic equation)
  ff = sp.Matrix.vstack(dq, ddq) 


  # see if there is an easier way  
  # Runge Kutta 4th order method for integration of the dynamics
  k1 = ff
  k2 = ff.subs(dict(zip(xx_sym, xx_sym + dt/2*k1)), simultaneous=True) #instead of using xx, use xx+dt/2*k1: zip associates the corresponding elements of the two vector and dict creates a dictionar with those pairs, subs substitutes the key with the value simultaneously
  k3 = ff.subs(dict(zip(xx_sym, xx_sym + dt/2*k2)), simultaneous=True)
  k4 = ff.subs(dict(zip(xx_sym, xx_sym + dt*k3)),   simultaneous=True)

  xxp_sym = xx_sym + dt/6*(k1 + 2*k2 + 2*k3 + k4)

  dfx_sym = ff.jacobian(xx_sym)
  dfu_sym = ff.jacobian(uu_sym)

  dfx=sp.lambdify((pp, th1, th2, dpp, dth1, dth2), dfx_sym, modules='numpy')
  dfu=sp.lambdify((FF, tau), dfu_sym, modules='numpy')

  xxp = sp.lambdify((pp, th1, th2,dpp, dth1, dth2, FF, tau), xxp_sym, modules='numpy')
  print("xxp:", xxp)"""
  
  return xxp, dfx, dfu 


