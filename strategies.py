import numpy as np
from services.estimators import *
from services.optimization import *


def equal_weight(periodReturns):
    T, n = periodReturns.shape
    return (1 / n) * np.ones([n])


class HistoricalMeanVarianceOptimization:

    def __init__(self, NumObs=36):
        self.NumObs = NumObs

    def execute_strategy(self, periodReturns, factorReturns=None):
        factorReturns = None
        returns = periodReturns.iloc[(-1) * self.NumObs:, :]
        mu = np.expand_dims(returns.mean(axis=0).values, axis=1)
        Q  = returns.cov().values
        return MVO(mu, Q)


class OLS_MVO:

    def __init__(self, NumObs=36):
        self.NumObs = NumObs

    def execute_strategy(self, periodReturns, factorReturns):
        returns = periodReturns.iloc[(-1) * self.NumObs:, :]
        factRet = factorReturns.iloc[(-1) * self.NumObs:, :]
        mu, Q   = OLS(returns, factRet)
        return MVO(mu, Q)


class MVO_Strategy:

    def __init__(self, NumObs=60, model='OLS',
                 kappa=None, kappa_grid=None,
                 mu_shrinkage=None, cov_shrinkage=None,
                 K=None, lambd=None):
        self.NumObs        = NumObs
        self.model         = model
        self.kappa         = kappa                          # None -> auto-tune
        self.kappa_grid    = kappa_grid or [0.0, 0.1, 0.2, 0.3, 0.5]
        self.mu_shrinkage  = mu_shrinkage
        self.cov_shrinkage = cov_shrinkage
        self.K             = K
        self.lambd         = lambd

    def _tune_kappa(self, ret, fac, x0_val):
        val_size  = max(6, int(len(ret) * 0.2))
        train_ret = ret.iloc[:-val_size]
        train_fac = fac.iloc[:-val_size]
        val_ret   = ret.iloc[-val_size:].values

        mu_tr, Q_tr = FactorModel(train_ret, train_fac,
                                  model=self.model, K=self.K,
                                  lambd=self.lambd,
                                  mu_shrinkage=self.mu_shrinkage,
                                  cov_shrinkage=self.cov_shrinkage)

        best_kappa, best_sr = self.kappa_grid[0], -np.inf
        for kappa in self.kappa_grid:
            try:
                w = MVO(mu_tr, Q_tr, x0=x0_val, kappa=kappa)
                if w is None:
                    continue
                port_ret = val_ret @ w
                sr = port_ret.mean() / (port_ret.std() + 1e-10)
                if sr > best_sr:
                    best_sr, best_kappa = sr, kappa
            except Exception:
                continue
        return best_kappa

    def execute_strategy(self, periodReturns, periodFactRet, x0=None):
        ret = periodReturns.iloc[-self.NumObs:]
        fac = periodFactRet.iloc[-self.NumObs:]
        fac = fac.copy(); fac.columns = fac.columns.str.strip()

        mu, Q = FactorModel(ret, fac,
                            model=self.model,
                            K=self.K,
                            lambd=self.lambd,
                            mu_shrinkage=self.mu_shrinkage,
                            cov_shrinkage=self.cov_shrinkage)
        kappa = self._tune_kappa(ret, fac, x0) if self.kappa is None else self.kappa
        return MVO(mu, Q, x0=x0, kappa=kappa)


class RobustMVO_Strategy:

    def __init__(self, NumObs=60, model='OLS',
                 eps=None, eps_grid=None,
                 lam=None, lam_grid=None,
                 kappa=None, kappa_grid=None,
                 mu_shrinkage=None, cov_shrinkage=None,
                 K=None, lambd=None):
        self.NumObs        = NumObs
        self.model         = model
        # None -> auto-tune from grid; a number -> use that value directly
        self.eps           = eps
        self.lam           = lam
        self.kappa         = kappa
        self.eps_grid      = eps_grid   or [0.1, 0.5, 1.0, 2.0, 5.0]
        self.lam_grid      = lam_grid   or [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
        self.kappa_grid    = kappa_grid or [0.0, 0.1, 0.2, 0.3, 0.5]
        self.mu_shrinkage  = mu_shrinkage
        self.cov_shrinkage = cov_shrinkage
        self.K             = K
        self.lambd         = lambd

    def _tune_params(self, ret, fac, x0_val):
        """
        Joint grid search over lam, eps, kappa using a train/val split.

        Split:  first 80% -> train the factor model
                last  20% -> evaluate Sharpe on held-out months

        x0_val : the current holdings at the START of the val window
                 (used to compute realistic turnover-penalised weights).
        Only parameters set to None are searched; fixed values are used as-is.
        """
        val_size  = max(6, int(len(ret) * 0.2))
        train_ret = ret.iloc[:-val_size]
        train_fac = fac.iloc[:-val_size]
        val_ret   = ret.iloc[-val_size:].values

        mu_tr, Q_tr = FactorModel(train_ret, train_fac,
                                  model=self.model,
                                  K=self.K,
                                  lambd=self.lambd,
                                  mu_shrinkage=self.mu_shrinkage,
                                  cov_shrinkage=self.cov_shrinkage)
        T_tr = len(train_ret)

        # grids -- only searched when the corresponding param is None
        lam_candidates   = self.lam_grid if self.lam   is None else [self.lam]
        eps_candidates   = self.eps_grid if self.eps   is None else [self.eps]
        kappa_candidates = self.kappa_grid if self.kappa is None else [self.kappa]

        best_sr     = -np.inf
        best_params = (lam_candidates[0], eps_candidates[0], kappa_candidates[0])

        for lam in lam_candidates:
            for eps in eps_candidates:
                for kappa in kappa_candidates:
                    try:
                        w = Robust_MVO(mu_tr, Q_tr, T_tr,
                                       eps=eps, lam=lam,
                                       x0=x0_val, kappa=kappa)
                        if w is None:
                            continue
                        port_ret = val_ret @ w
                        sr = port_ret.mean() / (port_ret.std() + 1e-10)
                        if sr > best_sr:
                            best_sr     = sr
                            best_params = (lam, eps, kappa)
                    except Exception:
                        continue
        return best_params

    def execute_strategy(self, periodReturns, periodFactRet, x0=None):
        ret = periodReturns.iloc[-self.NumObs:]
        fac = periodFactRet.iloc[-self.NumObs:]
        fac = fac.copy(); fac.columns = fac.columns.str.strip()

        mu, Q = FactorModel(ret, fac,
                            model=self.model,
                            K=self.K,
                            lambd=self.lambd,
                            mu_shrinkage=self.mu_shrinkage,
                            cov_shrinkage=self.cov_shrinkage)
        T = len(ret)

        # tune whichever params are set to None; use fixed values for the rest
        lam, eps, kappa = self._tune_params(ret, fac, x0)
        return Robust_MVO(mu, Q, T, eps=eps, lam=lam, x0=x0, kappa=kappa)


class CVaR_Strategy:

    def __init__(self, NumObs=60, model='OLS',
                 beta=None, beta_grid=None,
                 kappa=None, kappa_grid=None,
                 mu_shrinkage=None, cov_shrinkage=None,
                 K=None, lambd=None):
        self.NumObs        = NumObs
        self.model         = model
        self.beta          = beta                           # None -> auto-tune
        self.kappa         = kappa                          # None -> auto-tune
        self.beta_grid     = beta_grid  or [0.90, 0.95, 0.99]
        self.kappa_grid    = kappa_grid or [0.0, 0.1, 0.2, 0.3, 0.5]
        self.mu_shrinkage  = mu_shrinkage
        self.cov_shrinkage = cov_shrinkage
        self.K             = K
        self.lambd         = lambd

    def _tune_params(self, ret, fac, x0_val):
        val_size  = max(6, int(len(ret) * 0.2))
        train_ret = ret.iloc[:-val_size]
        train_fac = fac.iloc[:-val_size]
        val_ret   = ret.iloc[-val_size:].values

        mu_tr, Q_tr = FactorModel(train_ret, train_fac,
                                  model=self.model, K=self.K,
                                  lambd=self.lambd,
                                  mu_shrinkage=self.mu_shrinkage,
                                  cov_shrinkage=self.cov_shrinkage)
        scen_tr = train_ret.values
        target  = float(np.mean(mu_tr))

        beta_candidates  = self.beta_grid  if self.beta  is None else [self.beta]
        kappa_candidates = self.kappa_grid if self.kappa is None else [self.kappa]

        best_sr     = -np.inf
        best_params = (beta_candidates[0], kappa_candidates[0])

        for beta in beta_candidates:
            for kappa in kappa_candidates:
                try:
                    w = CVaR_min(scen_tr, mu_tr, beta, target,
                                 x0=x0_val, kappa=kappa)
                    if w is None:
                        continue
                    port_ret = val_ret @ w
                    sr = port_ret.mean() / (port_ret.std() + 1e-10)
                    if sr > best_sr:
                        best_sr, best_params = sr, (beta, kappa)
                except Exception:
                    continue
        return best_params

    def execute_strategy(self, periodReturns, periodFactRet, x0=None):
        ret = periodReturns.iloc[-self.NumObs:]
        fac = periodFactRet.iloc[-self.NumObs:]
        fac = fac.copy(); fac.columns = fac.columns.str.strip()

        mu, Q = FactorModel(ret, fac,
                            model=self.model,
                            K=self.K,
                            lambd=self.lambd,
                            mu_shrinkage=self.mu_shrinkage,
                            cov_shrinkage=self.cov_shrinkage)
        scenarios = ret.values
        target    = float(np.mean(mu))

        if self.beta is None or self.kappa is None:
            beta, kappa = self._tune_params(ret, fac, x0)
        else:
            beta, kappa = self.beta, self.kappa

        return CVaR_min(scenarios, mu, beta, target, x0=x0, kappa=kappa)


class RiskParity_Strategy:

    def __init__(self, NumObs=60,
                 kappa=None, kappa_grid=None,
                 cov_shrinkage=None):
        self.NumObs        = NumObs
        self.kappa         = kappa                          # None -> auto-tune
        self.kappa_grid    = kappa_grid or [0.0, 0.1, 0.2, 0.3, 0.5]
        self.cov_shrinkage = cov_shrinkage

    def _tune_kappa(self, Q, x0_val):
        # Risk parity has no factor model so val split is on the cov matrix only.
        # We evaluate each kappa candidate by how close the blended portfolio
        # is to equal risk contribution (lower risk concentration = better).
        best_kappa, best_score = self.kappa_grid[0], np.inf
        for kappa in self.kappa_grid:
            try:
                w = risk_parity(Q, x0=x0_val, kappa=kappa)
                if w is None:
                    continue
                # risk contributions: proportional to (Q @ w) * w
                rc = (Q @ w) * w
                rc = rc / rc.sum()
                # score = variance of risk contributions (lower = more equal)
                score = np.var(rc)
                if score < best_score:
                    best_score, best_kappa = score, kappa
            except Exception:
                continue
        return best_kappa

    def execute_strategy(self, periodReturns, periodFactRet=None, x0=None):
        ret = periodReturns.iloc[-self.NumObs:]
        Q   = ret.cov().values

        if self.cov_shrinkage is not None:
            Q = shrink_cov(Q, self.cov_shrinkage)

        kappa = self._tune_kappa(Q, x0) if self.kappa is None else self.kappa
        return risk_parity(Q, x0=x0, kappa=kappa)


class Ensemble_Strategy:

    def __init__(self, members=None, weights=None):
        #self.members = members or [RobustMVO_Strategy(), RiskParity_Strategy()]
        self.members = members or [MVO_Strategy(), RiskParity_Strategy()]
        
        self.weights = weights or [0.5, 0.5]

    def execute_strategy(self, periodReturns, periodFactRet, x0=None):
        xs = [m.execute_strategy(periodReturns, periodFactRet, x0)
              for m in self.members]
        x = np.zeros(len(xs[0]), dtype=float)
        for w, xi in zip(self.weights, xs):
            x += w * np.asarray(xi, dtype=float)
        return x / x.sum()