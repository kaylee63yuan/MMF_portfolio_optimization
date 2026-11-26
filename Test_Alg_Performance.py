import time
import math
from scipy.stats import gmean
import matplotlib.pyplot as plt
from services.project_function import *
import pandas as pd
import os

def test_performance(AssetPrices_filname, FactorReturns_filename, models, optimization_function):
    print(os.getcwd())
    print(AssetPrices_filname)
    adjClose = pd.read_csv(AssetPrices_filname, index_col=0)  #"MMF1921_AssetPrices_3.csv"
    factorRet = pd.read_csv(FactorReturns_filename, index_col=0)  #"MMF1921_FactorReturns_3.csv"
    
    
    adjClose.index = pd.to_datetime(adjClose.index)
    factorRet.index = pd.to_datetime(factorRet.index)
    
    # Initial budget to invest ($100,000)
    initialVal = 100000
    
    # Length of investment period (in months)
    investPeriod = 6
    
    factorRet = factorRet
    
    #rf and factor returns
    riskFree = factorRet['RF']
    factorRet = factorRet.loc[:,factorRet.columns != 'RF'];
    
    #Identify the tickers and the dates
    tickers = adjClose.columns
    dates   = factorRet.index
    
    # Calculate the stocks monthly excess returns
    # pct change and drop the first null observation
    returns = adjClose.pct_change(1).iloc[1:, :]
    returns = returns  - np.diag(riskFree.values) @ np.ones_like(returns.values)
    # Align the price table to the asset and factor returns tables by discarding the first observation.
    adjClose = adjClose.iloc[1:,:]
    
    assert adjClose.index[0] == returns.index[0]
    assert adjClose.index[0] == factorRet.index[0]
    
    
    ############################################### Run Your Program ###################################################
    # Start of out-of-sample test period
    testStart = returns.index[0] + pd.offsets.DateOffset(years=5)
    
    #End of the first investment period
    testEnd = testStart + pd.offsets.DateOffset(months=investPeriod) -  pd.offsets.DateOffset(days = 1)
    
    # End of calibration period
    calEnd = testStart -  pd.offsets.DateOffset(days = 1)
    
    # Total number of investment periods
    NoPeriods = math.ceil((returns.index[-1].to_period('M') - testStart.to_period('M')).n / investPeriod)
    
    # Number of assets
    n  = len(tickers)
    
    # Preallocate space for the portfolio weights (x0 will be used to calculate
    # the turnover rate)
    x  = np.zeros([n, NoPeriods])
    x0 = np.zeros([n, NoPeriods])
    
    # Preallocate space for the portfolio per period value and turnover
    currentVal = np.zeros([NoPeriods, 1])
    turnover   = np.zeros([NoPeriods, 1])
    
    #Initiate counter for the number of observations per investment period
    toDay = 0
    
    # Measure runtime: start the clock
    start_time = time.time()
    
    # Empty list to measure the value of the portfolio over the period
    portfValue = []
    
    for t in range(NoPeriods):
        # Subset the returns and factor returns corresponding to the current calibration period.
        periodReturns = returns[returns.index <= calEnd]
        periodFactRet = factorRet[factorRet.index <= calEnd]
    
        current_price_idx = (calEnd - pd.offsets.DateOffset(months=1) <= adjClose.index)&(adjClose.index <= calEnd)
        currentPrices = adjClose[current_price_idx]
    
        # Subset the prices corresponding to the current out-of-sample test period.
        periodPrices_idx = (testStart <= adjClose.index)&(adjClose.index <= testEnd)
        periodPrices = adjClose[periodPrices_idx]
    
        assert len(periodPrices) == investPeriod
        assert len(currentPrices) == 1
        # Set the initial value of the portfolio or update the portfolio value
        if t == 0:
            currentVal[0] = initialVal
        else:
            currentVal[t] = currentPrices @  NoShares.values.T
            #Store the current asset weights (before optimization takes place)
            x0[:,t] = currentPrices.values*NoShares.values/currentVal[t]
    
        #----------------------------------------------------------------------
        # Portfolio optimization
        # You must write code your own algorithmic trading function
        # The project function is in the services folder
        # Take in the period returns and period factor returns and produce
        # an allocation
        #----------------------------------------------------------------------  

        '''
        #strategy = RiskParity_Strategy() ###Passed
        #strategy = MVO_Strategy( model=model) ###Passed
        #strategy = CVaR_Strategy(model=model) ## OUTPUT SAME MU

        #strategy = RobustMVO_Strategy(model=model)

        strategy = Ensemble_Strategy(
           members=[RobustMVO_Strategy(model= model), RiskParity_Strategy()],
           weights=[0.5, 0.5]
        )
        '''
        # ['RiskParity', 'MVO_Strategy', 'CVaR_Strategy', 'RobustMVO_Strategy', 'Ensemble_Strategy']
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
    
        #Calculate the turnover rate
        if t > 0:
            turnover[t] = np.sum( np.abs( x[:,t] - x0[:,t] ) )
    
        # Number of shares your portfolio holds per stock
        NoShares = x[:,t]*currentVal[t]/currentPrices
    
        # Update counter for the number of observations per investment period
        fromDay = toDay
        toDay   = toDay + len(periodPrices)
    
        # Weekly portfolio value during the out-of-sample window
        portfValue.append(periodPrices@ NoShares.values.T)
    
        # Update your calibration and out-of-sample test periods
        testStart = testStart + pd.offsets.DateOffset(months=investPeriod)
        testEnd   = testStart + pd.offsets.DateOffset(months=investPeriod) - pd.offsets.DateOffset(days=1)
        calEnd    = testStart - pd.offsets.DateOffset(days=1)
    
    portfValue = pd.concat(portfValue, axis = 0)
    end_time = time.time()
    
    
    ############################################### Run Your Program ###################################################
    #--------------------------------------------------------------------------
    # 3.1 Calculate the portfolio average return, standard deviation, Sharpe ratio and average turnover.
    #-----------------------------------------------------------------------
    # Calculate the observed portfolio returns
    portfRets = portfValue.pct_change(1).iloc[1:,:]
    
    # Calculate the portfolio excess returns
    portfExRets = portfRets.subtract(riskFree[(riskFree.index >= portfRets.index[0])&(riskFree.index <= portfRets.index[-1])], axis = 0)
    
    # Calculate the portfolio Sharpe ratio
    SR = ((portfExRets + 1).apply(gmean, axis=0) - 1)/portfExRets.std()
    
    # Calculate the average turnover rate
    avgTurnover = np.mean(turnover[1:])
    
    #Print Sharpe ratio and Avg. turnover to the console
    print("Elasped time is "+ str(end_time - start_time) + ' seconds')
    print('Sharpe ratio: ', str(SR[0]))
    print('Avg. turnover: ', str(avgTurnover))

    
    return SR[0], avgTurnover





