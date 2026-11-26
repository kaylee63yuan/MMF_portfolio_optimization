from services.strategies import *
import numpy as np

'''
def project_function(periodReturns, periodFactRet, x0):
    """
    Please feel free to modify this function as desired
    :param periodReturns:
    :param periodFactRet:
    :return: the allocation as a vector
    """
    Strategy = OLS_MVO()
    x = Strategy.execute_strategy(periodReturns, periodFactRet)
    return x

'''

def _current_weights(x0):
    """Extract current (drifted) holdings from the harness x0 matrix.

    The main loop passes the FULL (n, NoPeriods) x0 matrix and fills
    column t with the current weights just before calling project_function.
    We take the last non-zero column as the current holdings.
    Period 0 returns None -> turnover penalty is disabled (initial portfolio is free).
    """
    if x0 is None:
        return None
    x0 = np.asarray(x0)
    if x0.ndim == 1:
        return x0 if np.any(x0) else None
    filled = np.where(np.abs(x0).sum(axis=0) > 0)[0]
    if len(filled) == 0:
        return None
    return x0[:, filled[-1]]


'''        
        if optimization_function == 'RiskParity':
            x[:,t] = project_function_RP(periodReturns, periodFactRet, models)
        if optimization_function == 'MVO_Strategy':
            x[:,t] = project_function_MVO(periodReturns, periodFactRet, models)
        if optimization_function == 'CVaR_Strategy':
            x[:,t] = project_function_CVAR(periodReturns, periodFactRet, models)
        if optimization_function == 'RobustMVO_Strategy':
            x[:,t] = project_function_RobustMVO(periodReturns, periodFactRet, models)      
        if optimization_function == 'Ensemble_Strategy':
            x[:,t] = project_function_Ensemble(periodReturns, periodFactRet, models)    
''' 
KAPPA = 0.0

def project_function1(periodReturns, periodFactRet, models = ['FF5']):
    x_current = _current_weights(x0= None)
    weights_list = []
    for model in models:
        strategy = Ensemble_Strategy(
           members=[
               #RobustMVO_Strategy(model= model, kappa=KAPPA, mu_shrinkage=0.1, cov_shrinkage=0.1), 
           MVO_Strategy(model=model, kappa=KAPPA, mu_shrinkage=0.1, cov_shrinkage=0.1), 
           RiskParity_Strategy(cov_shrinkage=0.1, kappa=KAPPA)],
           weights=[0.5, 0.5]
        )
        
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()


def project_function(periodReturns, periodFactRet, models = ['OLS']):
    x_current = _current_weights(x0= None)
    weights_list = []
    for model in models:
        strategy = RiskParity_Strategy(kappa=KAPPA, cov_shrinkage=0.1) 
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()

    

def project_function_RP(periodReturns, periodFactRet, models = ['OLS']):
    x_current = _current_weights(x0= None)
    weights_list = []
    for model in models:
        strategy = RiskParity_Strategy(kappa=KAPPA, cov_shrinkage=0.1) 
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()

def project_function_MVO(periodReturns, periodFactRet, models):
    x_current = _current_weights(x0= None)
    weights_list = []
    for model in models:
        strategy = MVO_Strategy(model=model, kappa=KAPPA, mu_shrinkage=0.1, cov_shrinkage=0.1)
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()

def project_function_CVAR(periodReturns, periodFactRet, models):
    x_current = _current_weights(x0= None)
    weights_list = []
    for model in models:
        strategy = CVaR_Strategy(model=model, kappa=KAPPA, mu_shrinkage=0.1, cov_shrinkage=0.1) 
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()

def project_function_RobustMVO(periodReturns, periodFactRet, models):
    x_current = _current_weights(x0= None)
    weights_list = []
    for model in models:
        strategy =  RobustMVO_Strategy(model=model,kappa=KAPPA, mu_shrinkage=0.1, cov_shrinkage=0.1)
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()


def project_function_Ensemble(periodReturns, periodFactRet, models):
    x_current = _current_weights(x0= None)
    weights_list = []
    for model in models:
        strategy = Ensemble_Strategy(
           members=[
               #RobustMVO_Strategy(model= model, kappa=KAPPA, mu_shrinkage=0.1, cov_shrinkage=0.1), 
           MVO_Strategy(model=model, kappa=KAPPA, mu_shrinkage=0.1, cov_shrinkage=0.1), 
           RiskParity_Strategy(cov_shrinkage=0.1, kappa=KAPPA)],
           weights=[0.5, 0.5]
        )
        
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()



''' 
#def project_function(periodReturns, periodFactRet, x0=None):
def project_function(periodReturns, periodFactRet, models):
    
    """
    Called by the harness every rebalance period.
    periodReturns : all excess returns up to calEnd
    periodFactRet : all factor returns up to calEnd
    x0            : full (n, NoPeriods) weight matrix from the harness

    Swap the strategy below once validation results are in.
    """
    x_current = _current_weights(x0= None)

    # ----------------------------------------------------------------
    # Set your chosen strategy here.
    # Examples:
    #
    #   MVO_Strategy(NumObs=60, model='OLS')
    #   MVO_Strategy(NumObs=60, model='FF3')
    #   RobustMVO_Strategy(NumObs=60, model='OLS', eps=0.5, lam=1.0)
    #   CVaR_Strategy(NumObs=60, model='OLS', beta=0.95)
    #   RiskParity_Strategy(NumObs=60)
    #   Ensemble_Strategy(
    #       members=[RobustMVO_Strategy(model='OLS'), RiskParity_Strategy()],
    #       weights=[0.5, 0.5]
    #   )
    # ----------------------------------------------------------------
    
    
    #models = ['OLS', 'FF3', 'FF5', 'LASSO', 'Ridge','ElasticNet','RF_OLS']
 
    weights_list = []
    for model in models:
        # MVO_Strategy

        
        #strategy = RiskParity_Strategy() ###Passed
        #strategy = MVO_Strategy( model=model) ###Passed
        #strategy = CVaR_Strategy(model=model) ## OUTPUT SAME MU

        #strategy = RobustMVO_Strategy(model=model)

        strategy = Ensemble_Strategy(
           members=[RobustMVO_Strategy(model= model), RiskParity_Strategy()],
           weights=[0.5, 0.5]
        )
        
        try:
            w = strategy.execute_strategy(periodReturns, periodFactRet, x_current)
            if w is not None:
                weights_list.append(np.asarray(w, dtype=float))
        except Exception:
            pass    # skip a model if it fails to solve
 
    # Average weights across all models and renormalize
    x = np.mean(weights_list, axis=0)
    return x / x.sum()

'''
 