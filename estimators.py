import numpy as np
from itertools import combinations
from sklearn.ensemble import RandomForestRegressor




def shrink_mu(mu, mu_shrinkage):
    mu_mean = np.mean(mu)
    return (1 - mu_shrinkage) * mu + mu_shrinkage * mu_mean


def shrink_cov(Q, cov_shrinkage):
    Q_diag = np.diag(np.diag(Q))
    Q_new = (1 - cov_shrinkage) * Q + cov_shrinkage * Q_diag
    return (Q_new + Q_new.T) / 2


def apply_shrinkage(mu, Q, mu_shrinkage=None, cov_shrinkage=None):
    if mu_shrinkage is not None:
        mu = shrink_mu(mu, mu_shrinkage)

    if cov_shrinkage is not None:
        Q = shrink_cov(Q, cov_shrinkage)

    return mu, Q


def estimate_mu_Q_from_B(B, returns, factRet,
                         mu_shrinkage=None,
                         cov_shrinkage=None):

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    a = B[0, :]
    V = B[1:, :]

    ep = returns - X @ B
    sigma_ep = 1 / (T - p - 1) * np.sum(ep.pow(2), axis=0)
    D = np.diag(sigma_ep)

    f_bar = np.expand_dims(factRet.mean(axis=0).values, 1)
    F = factRet.cov().values

    mu = np.expand_dims(a, axis=1) + V.T @ f_bar
    Q = V.T @ F @ V + D
    Q = (Q + Q.T) / 2

    return apply_shrinkage(mu, Q, mu_shrinkage, cov_shrinkage)


#  OLS
def OLS(returns, factRet,
        mu_shrinkage=None,
        cov_shrinkage=None):

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    B = np.linalg.pinv(X) @ returns.values

    return estimate_mu_Q_from_B(
        B, returns, factRet,
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )


#  Fama-French models

def FF3(returns, factRet,
        mu_shrinkage=None,
        cov_shrinkage=None):

    factors = ["Mkt_RF", "SMB", "HML"]

    return OLS(
        returns,
        factRet[factors],
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )


def FF5(returns, factRet,
        mu_shrinkage=None,
        cov_shrinkage=None):

    factors = ["Mkt_RF", "SMB", "HML", "RMW", "CMA"]

    return OLS(
        returns,
        factRet[factors],
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )


#  Best Subset Selection

def tune_BSS_K(returns, factRet, K_list):

    best_K = None
    best_adjR2 = -np.inf

    T = len(returns)

    for K in K_list:

        numFactors = K - 1

        total_adjR2 = 0

        for asset in range(returns.shape[1]):

            bestSSE = np.inf

            for subset in combinations(
                    range(factRet.shape[1]),
                    numFactors):

                X_subset = np.concatenate(
                    [
                        np.ones((T,1)),
                        factRet.iloc[:,list(subset)].values
                    ],
                    axis=1
                )

                coef = np.linalg.pinv(X_subset) @ \
                       returns.iloc[:,asset]

                residuals = \
                    returns.iloc[:,asset] - X_subset @ coef

                SSE = np.sum(residuals**2)

                if SSE < bestSSE:
                    bestSSE = SSE

            SST = np.sum(
                (
                    returns.iloc[:,asset]
                    -
                    returns.iloc[:,asset].mean()
                )**2
            )

            R2 = 1 - bestSSE/SST

            adjR2 = (
                1
                -
                (1-R2)
                * (T-1)
                / (T-K-1)
            )

            total_adjR2 += adjR2

        avg_adjR2 = (
            total_adjR2
            /
            returns.shape[1]
        )

        if avg_adjR2 > best_adjR2:
            best_adjR2 = avg_adjR2
            best_K = K

    return best_K

def BSS(returns,
        factRet,
        K=None,
        mu_shrinkage=None,
        cov_shrinkage=None):

    # If K is not provided, tune K first
    if K is None:
        K = tune_BSS_K(
            returns,
            factRet,
            K_list=[2, 3, 4, 5, 6]
        )

    # Number of observations and factors
    T, p = factRet.shape

    # Number of assets
    n = returns.shape[1]

    # K includes intercept, so selected factors = K - 1
    numFactors = K - 1

    # Store coefficients for all assets
    B = np.zeros([p + 1, n])

    for asset in range(n):

        bestSSE = np.inf
        bestCoef = None
        bestSubset = None

        # Try every subset with numFactors factors
        for subset in combinations(range(p), numFactors):

            X_subset = np.concatenate(
                [
                    np.ones([T, 1]),
                    factRet.iloc[:, list(subset)].values
                ],
                axis=1
            )

            coef = np.linalg.pinv(X_subset) @ returns.iloc[:, asset]

            residuals = returns.iloc[:, asset] - X_subset @ coef
            SSE = np.sum(residuals ** 2)

            if SSE < bestSSE:
                bestSSE = SSE
                bestCoef = coef
                bestSubset = subset

        # Store intercept
        B[0, asset] = bestCoef[0]

        # Store selected factor coefficients
        for j, factorIndex in enumerate(bestSubset):
            B[factorIndex + 1, asset] = bestCoef[j + 1]

    return estimate_mu_Q_from_B(
        B,
        returns,
        factRet,
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )

#  LASSO

def tune_LASSO_lambda(returns, factRet, lambda_list=None):

    if lambda_list is None:
        lambda_list = np.logspace(-4, 0, 20)

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    best_lambda = None
    best_mse = np.inf

    for lambd in lambda_list:

        N = returns.shape[1]
        B = np.zeros((p + 1, N))

        max_iter = 1000
        tol = 1e-6

        for i in range(N):

            y = returns.iloc[:, i].values

            for _ in range(max_iter):

                B_old = B[:, i].copy()

                for j in range(p + 1):

                    r = y - X @ B[:, i] + X[:, j] * B[j, i]
                    rho = X[:, j].T @ r
                    denom = X[:, j].T @ X[:, j]

                    if j == 0:
                        B[j, i] = rho / denom
                    else:
                        if rho < -lambd:
                            B[j, i] = (rho + lambd) / denom
                        elif rho > lambd:
                            B[j, i] = (rho - lambd) / denom
                        else:
                            B[j, i] = 0

                if np.linalg.norm(B[:, i] - B_old) < tol:
                    break

        residual = returns.values - X @ B
        mse = np.mean(residual ** 2)

        if mse < best_mse:
            best_mse = mse
            best_lambda = lambd

    return best_lambda


def LASSO(returns,
          factRet,
          lambd=None,
          lambda_list=None,
          mu_shrinkage=None,
          cov_shrinkage=None):

    if lambd is None:
        lambd = tune_LASSO_lambda(
            returns,
            factRet,
            lambda_list=lambda_list
        )

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    N = returns.shape[1]
    B = np.zeros((p + 1, N))

    max_iter = 1000
    tol = 1e-6

    for i in range(N):

        y = returns.iloc[:, i].values

        for _ in range(max_iter):

            B_old = B[:, i].copy()

            for j in range(p + 1):

                r = y - X @ B[:, i] + X[:, j] * B[j, i]
                rho = X[:, j].T @ r
                denom = X[:, j].T @ X[:, j]

                if j == 0:
                    B[j, i] = rho / denom
                else:
                    if rho < -lambd:
                        B[j, i] = (rho + lambd) / denom
                    elif rho > lambd:
                        B[j, i] = (rho - lambd) / denom
                    else:
                        B[j, i] = 0

            if np.linalg.norm(B[:, i] - B_old) < tol:
                break

    mu, Q = estimate_mu_Q_from_B(
        B,
        returns,
        factRet,
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )

    return mu, Q

#  Random Forest factor selection + OLS

def RF_select_factors(returns, factRet, K):

    importance = np.zeros(factRet.shape[1])
    N = returns.shape[1]

    for i in range(N):

        y = returns.iloc[:, i].values
        X = factRet.values

        rf = RandomForestRegressor(
            n_estimators=500,
            max_depth=3,
            random_state=1
        )

        rf.fit(X, y)
        importance += rf.feature_importances_

    importance = importance / N

    idx = np.argsort(importance)[::-1][:K]
    selected_factors = factRet.columns[idx]

    return factRet[selected_factors]


def tune_RF_K(returns, factRet, K_list=None):

    if K_list is None:
        K_list = range(1, factRet.shape[1] + 1)

    best_K = None
    best_adjR2 = -np.inf

    T = len(returns)

    for K in K_list:

        selected_factRet = RF_select_factors(
            returns,
            factRet,
            K=K
        )

        X = np.concatenate(
            [
                np.ones((T, 1)),
                selected_factRet.values
            ],
            axis=1
        )

        B = np.linalg.pinv(X) @ returns.values

        residual = returns.values - X @ B

        SSE = np.sum(residual ** 2)

        SST = np.sum(
            (returns.values - returns.values.mean(axis=0)) ** 2
        )

        R2 = 1 - SSE / SST

        adjR2 = 1 - (1 - R2) * (T - 1) / (T - K - 1)

        if adjR2 > best_adjR2:
            best_adjR2 = adjR2
            best_K = K

    return best_K


def RF_OLS(returns, factRet,
           K=None,
           mu_shrinkage=None,
           cov_shrinkage=None):

    if K is None:
        K = tune_RF_K(returns, factRet)

    selected_factRet = RF_select_factors(
        returns,
        factRet,
        K=K
    )

    return OLS(
        returns,
        selected_factRet,
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )

#  Ridge Regression

def tune_Ridge_lambda(returns, factRet, lambda_list=None):

    if lambda_list is None:
        # Wider range than LASSO since Ridge never zeroes coefficients
        lambda_list = np.logspace(-4, 2, 20)

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    # Penalty mask: do not penalize the intercept (index 0)
    penalty_mask = np.eye(p + 1)
    penalty_mask[0, 0] = 0

    best_lambda = None
    best_mse = np.inf

    for lambd in lambda_list:

        # Closed-form Ridge solution: B = (X'X + lambda*I)^{-1} X'y
        B = np.linalg.solve(
            X.T @ X + lambd * penalty_mask,
            X.T @ returns.values
        )

        residual = returns.values - X @ B
        mse = np.mean(residual ** 2)

        if mse < best_mse:
            best_mse = mse
            best_lambda = lambd

    return best_lambda


def Ridge(returns,
          factRet,
          lambd=None,
          lambda_list=None,
          mu_shrinkage=None,
          cov_shrinkage=None):

    if lambd is None:
        lambd = tune_Ridge_lambda(
            returns,
            factRet,
            lambda_list=lambda_list
        )

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    # Do not penalize intercept
    penalty_mask = np.eye(p + 1)
    penalty_mask[0, 0] = 0

    # Closed-form: B = (X'X + lambda*I)^{-1} X'y
    B = np.linalg.solve(
        X.T @ X + lambd * penalty_mask,
        X.T @ returns.values
    )

    return estimate_mu_Q_from_B(
        B,
        returns,
        factRet,
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )


#  Elastic Net

def _fit_elasticnet_asset(y, X, alpha, l1_ratio, max_iter=1000, tol=1e-6):

    p = X.shape[1]
    b = np.zeros(p)

    lasso_pen = alpha * l1_ratio  # L1 part
    ridge_pen = alpha * (1 - l1_ratio)  # L2 part

    for _ in range(max_iter):

        b_old = b.copy()

        for j in range(p):

            r = y - X @ b + X[:, j] * b[j]
            rho = X[:, j].T @ r
            denom = X[:, j].T @ X[:, j]

            if j == 0:
                # Intercept: no penalty
                b[j] = rho / denom
            else:
                # Elastic Net soft threshold with Ridge denominator
                denom_en = denom + ridge_pen

                if rho < -lasso_pen:
                    b[j] = (rho + lasso_pen) / denom_en
                elif rho > lasso_pen:
                    b[j] = (rho - lasso_pen) / denom_en
                else:
                    b[j] = 0

        if np.linalg.norm(b - b_old) < tol:
            break

    return b


def tune_ElasticNet_lambda(returns, factRet,
                           lambda_list=None,
                           l1_ratio=0.5):

    if lambda_list is None:
        # Reuse same scale as LASSO
        lambda_list = np.logspace(-4, 0, 20)

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    best_lambda = None
    best_mse = np.inf

    for alpha in lambda_list:

        N = returns.shape[1]
        B = np.zeros((p + 1, N))

        for i in range(N):
            y = returns.iloc[:, i].values
            B[:, i] = _fit_elasticnet_asset(y, X, alpha, l1_ratio)

        residual = returns.values - X @ B
        mse = np.mean(residual ** 2)

        if mse < best_mse:
            best_mse = mse
            best_lambda = alpha

    return best_lambda


def ElasticNet(returns,
               factRet,
               alpha=None,
               l1_ratio=0.5,
               lambda_list=None,
               mu_shrinkage=None,
               cov_shrinkage=None):

    if alpha is None:
        alpha = tune_ElasticNet_lambda(
            returns,
            factRet,
            lambda_list=lambda_list,
            l1_ratio=l1_ratio
        )

    T, p = factRet.shape
    X = np.concatenate([np.ones([T, 1]), factRet.values], axis=1)

    N = returns.shape[1]
    B = np.zeros((p + 1, N))

    for i in range(N):
        y = returns.iloc[:, i].values
        B[:, i] = _fit_elasticnet_asset(y, X, alpha, l1_ratio)

    return estimate_mu_Q_from_B(
        B,
        returns,
        factRet,
        mu_shrinkage=mu_shrinkage,
        cov_shrinkage=cov_shrinkage
    )


# Wrapper for one selected factor model

def FactorModel(returns,
                factRet,
                model,
                K=None,
                lambd=None,
                lambda_list=None,
                l1_ratio=0.5,
                mu_shrinkage=None,
                cov_shrinkage=None):

    if model == "OLS":

        return OLS(
            returns,
            factRet,
            mu_shrinkage=mu_shrinkage,
            cov_shrinkage=cov_shrinkage
        )

    elif model == "FF3":

        return FF3(
            returns,
            factRet,
            mu_shrinkage=mu_shrinkage,
            cov_shrinkage=cov_shrinkage
        )

    elif model == "FF5":

        return FF5(
            returns,
            factRet,
            mu_shrinkage=mu_shrinkage,
            cov_shrinkage=cov_shrinkage
        )

    elif model == "BSS":

        return BSS(
            returns,
            factRet,
            K=K,
            mu_shrinkage=mu_shrinkage,
            cov_shrinkage=cov_shrinkage
        )

    elif model == "LASSO":

        return LASSO(
            returns,
            factRet,
            lambd=lambd,
            lambda_list=lambda_list,
            mu_shrinkage=mu_shrinkage,
            cov_shrinkage=cov_shrinkage
        )

    elif model == "Ridge":

        return Ridge(
            returns,
            factRet,
            lambd=lambd,
            lambda_list=lambda_list,
            mu_shrinkage=mu_shrinkage,
            cov_shrinkage=cov_shrinkage
        )

    elif model == "ElasticNet":

        return ElasticNet(
            returns,
            factRet,
            alpha=lambd,  # reuse lambd arg for alpha
            l1_ratio=l1_ratio,
            lambda_list=lambda_list,
            mu_shrinkage=mu_shrinkage,
            cov_shrinkage=cov_shrinkage
        )

    else:

        raise ValueError("Unknown factor model.")