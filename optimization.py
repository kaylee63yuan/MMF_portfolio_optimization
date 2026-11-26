import cvxpy as cp
import numpy as np


def MVO(mu, Q, x0=None, kappa=0.0):
    mu = np.asarray(mu).flatten()
    Q  = np.asarray(Q)
    Q  = (Q + Q.T) / 2

    n         = len(mu)
    targetRet = np.mean(mu)
    lb        = np.zeros(n)
    A         = -1 * mu.T
    b         = -1 * targetRet
    Aeq       = np.ones([1, n])
    beq       = 1

    x   = cp.Variable(n)
    obj = (1 / 2) * cp.quad_form(x, Q)
    if x0 is not None and kappa > 0:
        obj = obj + kappa * cp.norm(x - np.asarray(x0).flatten(), 1)

    prob = cp.Problem(cp.Minimize(obj),
                      [A @ x <= b,
                       Aeq @ x == beq,
                       x >= lb])
    prob.solve(verbose=False)
    return x.value


def Robust_MVO(mu, Q, T, eps, lam, x0=None, kappa=0.0):
    mu = np.asarray(mu).flatten()
    Q  = np.asarray(Q)
    Q  = (Q + Q.T) / 2

    n     = len(mu)
    lb    = np.zeros(n)
    Aeq   = np.ones([1, n])
    beq   = 1

    theta = Q / T
    theta = (theta + theta.T) / 2 + 1e-10 * np.eye(n)
    L     = np.linalg.cholesky(theta)

    x   = cp.Variable(n)
    obj = lam * cp.quad_form(x, Q) - mu @ x + eps * cp.norm(L.T @ x, 2)
    if x0 is not None and kappa > 0:
        obj = obj + kappa * cp.norm(x - np.asarray(x0).flatten(), 1)

    prob = cp.Problem(cp.Minimize(obj),
                      [Aeq @ x == beq,
                       x >= lb])
    prob.solve(verbose=False)
    return x.value


def CVaR_min(scenarios, mu, beta, target, x0=None, kappa=0.0):
    mu = np.asarray(mu).flatten()
    R  = np.asarray(scenarios, dtype=float)
    S, n = R.shape

    lb  = np.zeros(n)
    A   = -1 * mu.T
    b   = -1 * target
    Aeq = np.ones([1, n])
    beq = 1

    x     = cp.Variable(n)
    z     = cp.Variable(S)
    gamma = cp.Variable()

    obj = gamma + (1.0 / ((1 - beta) * S)) * cp.sum(z)
    if x0 is not None and kappa > 0:
        obj = obj + kappa * cp.norm(x - np.asarray(x0).flatten(), 1)

    cons = [z >= -R @ x - gamma,
            z >= 0,
            A @ x <= b,
            Aeq @ x == beq,
            x >= lb]

    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(verbose=False)
    return x.value


def risk_parity(Q, x0=None, kappa=0.0):
    Q = np.asarray(Q, dtype=float)
    Q = (Q + Q.T) / 2
    n = Q.shape[0]

    lb  = 1e-4 * np.ones(n)
    x   = cp.Variable(n)
    obj = 0.5 * cp.quad_form(x, Q) - (1.0 / n) * cp.sum(cp.log(x))

    prob = cp.Problem(cp.Minimize(obj), [x >= lb])
    prob.solve(verbose=False)

    w = x.value / x.value.sum()

    if x0 is not None and kappa > 0:
        phi = float(np.clip(kappa, 0.0, 1.0))
        w   = (1 - phi) * w + phi * np.asarray(x0).flatten()
        w   = w / w.sum()

    return w