#!/usr/bin/env python3
"""
QuantPair Python Analysis API
FastAPI wrapper around analysis.py and fetch_fo_stocks.py for deployment on Render
"""

import json
import os
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import yfinance as yf
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from scipy import stats
from datetime import datetime, timedelta
import requests
from io import StringIO


app = FastAPI(title="QuantPair Analysis API", version="1.0.0")

ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


INDEX_YAHOO_SYMBOLS = {
    'NIFTY': '^NSEI',
    'BANKNIFTY': '^NSEBANK',
    'FINNIFTY': 'NIFTY_FIN_SERVICE.NS',
    'MIDCPNIFTY': '^NSEMDCP50',
}


def get_yahoo_symbol(ticker):
    if ticker in INDEX_YAHOO_SYMBOLS:
        return INDEX_YAHOO_SYMBOLS[ticker]
    return f"{ticker}.NS" if not ticker.endswith('.NS') else ticker


def fetch_stock_data(ticker, days=200):
    try:
        symbol = get_yahoo_symbol(ticker)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days + 50)

        stock = yf.Ticker(symbol)
        df = stock.history(start=start_date, end=end_date)

        if df.empty:
            return None

        df = df.tail(days)

        return {
            'ticker': ticker,
            'prices': df['Close'].tolist(),
            'dates': [d.strftime('%Y-%m-%d') for d in df.index],
            'lastPrice': float(df['Close'].iloc[-1])
        }
    except Exception as e:
        print(f"Error fetching {ticker}: {str(e)}")
        return None


def run_regression(x_prices, y_prices):
    try:
        x = np.array(x_prices)
        y = np.array(y_prices)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        predicted_y = slope * x + intercept
        residuals = y - predicted_y
        sigma = np.std(residuals)
        error_ratio = np.mean(np.abs(residuals / y)) * 100

        return {
            'beta': float(slope),
            'intercept': float(intercept),
            'r_squared': float(r_value ** 2),
            'p_value': float(p_value),
            'standard_error': float(std_err),
            'sigma': float(sigma),
            'error_ratio': float(error_ratio),
            'residuals': residuals.tolist()
        }
    except Exception as e:
        print(f"Regression error: {str(e)}")
        return None


def adf_test(residuals):
    try:
        result = adfuller(residuals, autolag='AIC')
        adf_statistic = result[0]
        p_value = result[1]
        is_cointegrated = adf_statistic < -2.5

        return {
            'adf': float(adf_statistic),
            'p_value': float(p_value),
            'is_cointegrated': bool(is_cointegrated)
        }
    except Exception as e:
        print(f"ADF test error: {str(e)}")
        return None


def analyze_pair(stock_x_ticker, stock_y_ticker):
    stock_x = fetch_stock_data(stock_x_ticker)
    stock_y = fetch_stock_data(stock_y_ticker)

    if not stock_x or not stock_y:
        return {'error': 'Failed to fetch stock data'}

    min_len = min(len(stock_x['prices']), len(stock_y['prices']))
    x_prices = stock_x['prices'][-min_len:]
    y_prices = stock_y['prices'][-min_len:]
    x_dates = stock_x['dates'][-min_len:]

    if len(x_prices) < 50:
        return {'error': 'Insufficient data points'}

    regression = run_regression(x_prices, y_prices)
    if not regression:
        return {'error': 'Regression failed'}

    adf_result = adf_test(regression['residuals'])
    if not adf_result:
        return {'error': 'ADF test failed'}

    residuals = np.array(regression['residuals'])
    mean_residual = np.mean(residuals)
    std_residual = np.std(residuals)

    z_score_history = []
    current_z_score = 0
    if std_residual != 0:
        z_scores = (residuals - mean_residual) / std_residual
        current_z_score = float(z_scores[-1])
        for i, (date, z) in enumerate(zip(x_dates, z_scores)):
            z_score_history.append({
                'date': date,
                'zScore': float(z),
                'priceX': float(x_prices[i]),
                'priceY': float(y_prices[i])
            })

    if not adf_result['is_cointegrated']:
        trade_signal = "N/A"
    elif current_z_score > 2:
        trade_signal = "SHORT_X_LONG_Y"
    elif current_z_score < -2:
        trade_signal = "LONG_X_SHORT_Y"
    else:
        trade_signal = "WAIT"

    return {
        'stockX': stock_x,
        'stockY': stock_y,
        'beta': regression['beta'],
        'intercept': regression['intercept'],
        'adf': adf_result['adf'],
        'isCointegrated': adf_result['is_cointegrated'],
        'errorRatio': regression['error_ratio'],
        'sigma': regression['sigma'],
        'meanResidual': float(mean_residual),
        'standardError': regression['standard_error'],
        'currentZScore': float(current_z_score),
        'tradeSignal': trade_signal,
        'zScoreHistory': z_score_history
    }


def analyze_pair_cached(stock_x_data, stock_y_data):
    if not stock_x_data or not stock_y_data:
        return {'error': 'Missing stock data'}

    min_len = min(len(stock_x_data['prices']), len(stock_y_data['prices']))
    x_prices = stock_x_data['prices'][-min_len:]
    y_prices = stock_y_data['prices'][-min_len:]
    x_dates = stock_x_data['dates'][-min_len:]

    if len(x_prices) < 50:
        return {'error': 'Insufficient data points'}

    regression = run_regression(x_prices, y_prices)
    if not regression:
        return {'error': 'Regression failed'}

    adf_result = adf_test(regression['residuals'])
    if not adf_result:
        return {'error': 'ADF test failed'}

    residuals = np.array(regression['residuals'])
    mean_residual = np.mean(residuals)
    std_residual = np.std(residuals)

    z_score_history = []
    current_z_score = 0
    if std_residual != 0:
        z_scores = (residuals - mean_residual) / std_residual
        current_z_score = float(z_scores[-1])
        for i, (date, z) in enumerate(zip(x_dates, z_scores)):
            z_score_history.append({
                'date': date,
                'zScore': float(z),
                'priceX': float(x_prices[i]),
                'priceY': float(y_prices[i])
            })

    if not adf_result['is_cointegrated']:
        trade_signal = "N/A"
    elif current_z_score > 2:
        trade_signal = "SHORT_X_LONG_Y"
    elif current_z_score < -2:
        trade_signal = "LONG_X_SHORT_Y"
    else:
        trade_signal = "WAIT"

    return {
        'stockX': stock_x_data,
        'stockY': stock_y_data,
        'beta': regression['beta'],
        'intercept': regression['intercept'],
        'adf': adf_result['adf'],
        'isCointegrated': adf_result['is_cointegrated'],
        'errorRatio': regression['error_ratio'],
        'sigma': regression['sigma'],
        'meanResidual': float(mean_residual),
        'standardError': regression['standard_error'],
        'currentZScore': float(current_z_score),
        'tradeSignal': trade_signal,
        'zScoreHistory': z_score_history
    }


# ============ SECTOR MAPPING & LOT SIZES (from fetch_fo_stocks.py) ============

SECTOR_MAPPING = {
    "NIFTY": "Indices", "BANKNIFTY": "Indices", "FINNIFTY": "Indices",
    "MIDCPNIFTY": "Indices",
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "KOTAKBANK": "Banking",
    "SBIN": "Banking", "AXISBANK": "Banking", "INDUSINDBK": "Banking",
    "BANKBARODA": "Banking", "PNB": "Banking", "IDFCFIRSTB": "Banking",
    "FEDERALBNK": "Banking", "BANDHANBNK": "Banking", "RBLBANK": "Banking",
    "AUBANK": "Banking", "CUB": "Banking", "CANBK": "Banking",
    "INDIANB": "Banking", "UNIONBANK": "Banking", "IOB": "Banking",
    "BANKINDIA": "Banking",
    "BAJFINANCE": "NBFC", "BAJAJFINSV": "NBFC", "HDFC": "NBFC",
    "SBILIFE": "NBFC", "HDFCLIFE": "NBFC", "ICICIPRULI": "NBFC",
    "ICICIGI": "NBFC", "SBICARD": "NBFC", "CHOLAFIN": "NBFC",
    "MUTHOOTFIN": "NBFC", "M&MFIN": "NBFC", "SHRIRAMFIN": "NBFC",
    "LICHSGFIN": "NBFC", "RECLTD": "NBFC", "PFC": "NBFC",
    "MANAPPURAM": "NBFC", "L&TFH": "NBFC", "POONAWALLA": "NBFC",
    "CANFINHOME": "NBFC", "ABCAPITAL": "NBFC", "MFSL": "NBFC",
    "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT",
    "TECHM": "IT", "LTI": "IT", "LTIM": "IT", "MINDTREE": "IT",
    "MPHASIS": "IT", "COFORGE": "IT", "PERSISTENT": "IT",
    "LTTS": "IT", "OFSS": "IT", "ROUTE": "IT",
    "TATAELXSI": "IT", "BIRLASOFT": "IT", "NAUKRI": "IT",
    "ZOMATO": "IT", "PAYTM": "IT", "POLICYBZR": "IT",
    "DELHIVERY": "IT",
    "TATAMOTORS": "Automobile", "MARUTI": "Automobile", "M&M": "Automobile",
    "BAJAJ-AUTO": "Automobile", "EICHERMOT": "Automobile", "HEROMOTOCO": "Automobile",
    "ASHOKLEY": "Automobile", "TVSMOTOR": "Automobile", "ESCORTS": "Automobile",
    "MOTHERSON": "Auto Ancillary", "BALKRISIND": "Auto Ancillary", "BHARATFORG": "Auto Ancillary",
    "BOSCHLTD": "Auto Ancillary", "MRF": "Auto Ancillary", "APOLLOTYRE": "Auto Ancillary",
    "EXIDEIND": "Auto Ancillary", "AMARAJABAT": "Auto Ancillary", "CEATLTD": "Auto Ancillary",
    "SONACOMS": "Auto Ancillary", "ENDURANCE": "Auto Ancillary", "SUNDRMFAST": "Auto Ancillary",
    "SUNPHARMA": "Pharma", "DRREDDY": "Pharma", "CIPLA": "Pharma",
    "DIVISLAB": "Pharma", "BIOCON": "Pharma", "AUROPHARMA": "Pharma",
    "LUPIN": "Pharma", "TORNTPHARM": "Pharma", "ALKEM": "Pharma",
    "ABBOTINDIA": "Pharma", "GLENMARK": "Pharma", "IPCALAB": "Pharma",
    "LAURUSLABS": "Pharma", "ZYDUSLIFE": "Pharma", "APOLLOHOSP": "Healthcare",
    "FORTIS": "Healthcare", "MAXHEALTH": "Healthcare", "METROPOLIS": "Healthcare",
    "LALPATHLAB": "Healthcare", "NATCOPHARM": "Pharma", "GRANULES": "Pharma",
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG",
    "BRITANNIA": "FMCG", "DABUR": "FMCG", "MARICO": "FMCG",
    "GODREJCP": "FMCG", "COLPAL": "FMCG", "TATACONSUM": "FMCG",
    "EMAMILTD": "FMCG", "VBL": "FMCG", "UBL": "FMCG",
    "RADICO": "FMCG", "MCDOWELL-N": "FMCG", "PGHH": "FMCG",
    "JUBLFOOD": "FMCG", "PAGEIND": "Consumer", "TITAN": "Consumer",
    "BATAINDIA": "Consumer", "RELAXO": "Consumer", "VSTIND": "FMCG",
    "NYKAA": "Consumer",
    "RELIANCE": "Oil & Gas", "ONGC": "Oil & Gas", "IOC": "Oil & Gas",
    "BPCL": "Oil & Gas", "HINDPETRO": "Oil & Gas", "GAIL": "Oil & Gas",
    "PETRONET": "Oil & Gas", "MGL": "Oil & Gas", "IGL": "Oil & Gas",
    "GUJGASLTD": "Oil & Gas", "GSPL": "Oil & Gas", "OIL": "Oil & Gas",
    "MRPL": "Oil & Gas", "CASTROLIND": "Oil & Gas", "AEGISLOG": "Oil & Gas",
    "NTPC": "Power", "POWERGRID": "Power", "TATAPOWER": "Power",
    "ADANIPOWER": "Power", "ADANIGREEN": "Power", "NHPC": "Power",
    "SJVN": "Power", "TORNTPOWER": "Power", "JSW ENERGY": "Power",
    "CESC": "Power", "JSWENERGY": "Power",
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals",
    "VEDL": "Metals", "COALINDIA": "Metals", "NMDC": "Metals",
    "SAIL": "Metals", "NATIONALUM": "Metals", "JINDALSTEL": "Metals",
    "HINDZINC": "Metals", "APLAPOLLO": "Metals", "RATNAMANI": "Metals",
    "WELCORP": "Metals", "MOIL": "Metals", "GMRINFRA": "Metals",
    "LARSENTOUB": "Infrastructure", "LT": "Infrastructure", "ADANIENT": "Infrastructure",
    "ADANIPORTS": "Infrastructure", "DLF": "Infrastructure", "GODREJPROP": "Infrastructure",
    "OBEROIRLTY": "Infrastructure", "PRESTIGE": "Infrastructure", "BRIGADE": "Infrastructure",
    "PHOENIXLTD": "Infrastructure", "SOBHA": "Infrastructure", "SUNTECK": "Infrastructure",
    "LODHA": "Infrastructure", "IRB": "Infrastructure", "NCC": "Infrastructure",
    "NBCC": "Infrastructure", "PEL": "Infrastructure", "SUPREMEIND": "Infrastructure",
    "ASTRAL": "Infrastructure", "POLYCAB": "Infrastructure", "HAVELLS": "Infrastructure",
    "ULTRACEMCO": "Cement", "SHREECEM": "Cement", "AMBUJACEM": "Cement",
    "ACC": "Cement", "GRASIM": "Cement", "DALBHARAT": "Cement",
    "RAMCOCEM": "Cement", "JKCEMENT": "Cement", "INDIACEM": "Cement",
    "JKPAPER": "Cement", "JKLAKSHMI": "Cement", "BIRLACEM": "Cement",
    "PIDILITIND": "Chemicals", "SRF": "Chemicals", "ATUL": "Chemicals",
    "DEEPAKNTR": "Chemicals", "NAVINFLUOR": "Chemicals", "FLUOROCHEM": "Chemicals",
    "GNFC": "Chemicals", "GSFC": "Chemicals", "CHAMBLFERT": "Chemicals",
    "COROMANDEL": "Chemicals", "UPL": "Chemicals", "PIIND": "Chemicals",
    "TATACHEM": "Chemicals", "CLEAN": "Chemicals", "AARTIIND": "Chemicals",
    "FINEORG": "Chemicals", "ALKYLAMINE": "Chemicals", "GALAXYSURF": "Chemicals",
    "SUMICHEM": "Chemicals", "NOCIL": "Chemicals", "LINDEINDIA": "Chemicals",
    "BHARTIARTL": "Telecom", "IDEA": "Telecom", "INDIAMART": "Telecom",
    "TATACOMM": "Telecom", "INDUSTOWER": "Telecom", "SUNTV": "Media",
    "ZEEL": "Media", "PVR": "Media", "PVRINOX": "Media",
    "NETWORK18": "Media",
    "SIEMENS": "Capital Goods", "ABB": "Capital Goods", "BHEL": "Capital Goods",
    "BEL": "Capital Goods", "HAL": "Capital Goods", "CUMMINSIND": "Capital Goods",
    "THERMAX": "Capital Goods", "GRINDWELL": "Capital Goods", "VOLTAS": "Capital Goods",
    "BLUESTARCO": "Capital Goods", "CROMPTON": "Capital Goods", "WHIRLPOOL": "Capital Goods",
    "KAJARIACER": "Capital Goods", "CENTURYTEX": "Capital Goods", "KPITTECH": "Capital Goods",
    "AFFLE": "Capital Goods", "HONAUT": "Capital Goods", "CGPOWER": "Capital Goods",
    "TIINDIA": "Capital Goods", "KAYNES": "Capital Goods", "DIXON": "Capital Goods",
    "RAYMOND": "Textiles", "ARVIND": "Textiles", "TRIDENT": "Textiles",
    "WELSPUNIND": "Textiles", "KPR": "Textiles", "ABFRL": "Textiles",
    "TRENT": "Textiles", "SHOPERSTOP": "Textiles",
    "IRCTC": "Travel & Tourism", "INDIGO": "Aviation", "SPICEJET": "Aviation",
    "CONCOR": "Logistics", "GMRAIRPORT": "Aviation", "AIAENG": "Industrial",
    "MCX": "Financial Services", "IEX": "Utilities",
    "CDSL": "Financial Services", "PATANJALI": "FMCG", "MAZDOCK": "Industrial",
    "COCHINSHIP": "Industrial", "GRSE": "Industrial", "BDL": "Defence",
    "PARAS": "Pharma",
}

DEFAULT_LOT_SIZES = {
    "NIFTY": 75, "BANKNIFTY": 30, "FINNIFTY": 65, "MIDCPNIFTY": 120,
    "360ONE": 500, "ABB": 125, "ABCAPITAL": 3100, "ADANIENSOL": 675,
    "ADANIENT": 309, "ADANIGREEN": 600, "ADANIPORTS": 475, "ALKEM": 125,
    "AMBER": 100, "AMBUJACEM": 1050, "ANGELONE": 250, "APLAPOLLO": 350,
    "APOLLOHOSP": 125, "ASHOKLEY": 5000, "ASIANPAINT": 250, "ASTRAL": 425,
    "AUBANK": 1000, "AUROPHARMA": 550, "AXISBANK": 625, "BAJAJ-AUTO": 75,
    "BAJAJFINSV": 250, "BAJFINANCE": 750, "BANDHANBNK": 3600, "BANKBARODA": 2925,
    "BANKINDIA": 5200, "BDL": 325, "BEL": 1425, "BHARATFORG": 500,
    "BHARTIARTL": 475, "BHEL": 2625, "BIOCON": 2500, "BLUESTARCO": 325,
    "BOSCHLTD": 25, "BPCL": 1975, "BRITANNIA": 125, "BSE": 375,
    "CAMS": 750, "CANBK": 6750, "CDSL": 475, "CGPOWER": 850,
    "CHOLAFIN": 625, "CIPLA": 375, "COALINDIA": 1350, "COFORGE": 375,
    "COLPAL": 225, "CONCOR": 1250, "CROMPTON": 1800, "CUMMINSIND": 200,
    "CYIENT": 425, "DABUR": 1250, "DALBHARAT": 325, "DELHIVERY": 2075,
    "DIVISLAB": 100, "DIXON": 50, "DLF": 825, "DMART": 150,
    "DRREDDY": 625, "EICHERMOT": 175, "ETERNAL": 2425, "EXIDEIND": 1800,
    "FEDERALBNK": 5000, "FORTIS": 775, "GAIL": 3150, "GLENMARK": 375,
    "GMRAIRPORT": 6975, "GODREJCP": 500, "GODREJPROP": 275, "GRASIM": 250,
    "HAL": 150, "HAVELLS": 500, "HCLTECH": 350, "HDFCAMC": 300,
    "HDFCBANK": 550, "HDFCLIFE": 1100, "HEROMOTOCO": 150, "HFCL": 6450,
    "HINDALCO": 700, "HINDPETRO": 2025, "HINDUNILVR": 300, "HINDZINC": 1225,
    "HUDCO": 2775, "ICICIBANK": 700, "ICICIGI": 325, "ICICIPRULI": 925,
    "IDEA": 71475, "IDFCFIRSTB": 9275, "IEX": 3750, "IIFL": 1650,
    "INDHOTEL": 1000, "INDIANB": 1000, "INDIGO": 150, "INDUSINDBK": 700,
    "INDUSTOWER": 1700, "INFY": 400, "INOXWIND": 3272, "IOC": 4875,
    "IRCTC": 875, "IREDA": 3450, "IRFC": 4250, "ITC": 1600,
    "JINDALSTEL": 625, "JIOFIN": 2350, "JSWENERGY": 1000, "JSWSTEEL": 675,
    "JUBLFOOD": 1250, "KALYANKJIL": 1175, "KAYNES": 100, "KEI": 175,
    "KFINTECH": 450, "KOTAKBANK": 400, "KPITTECH": 400, "LAURUSLABS": 850,
    "LICHSGFIN": 1000, "LICI": 700, "LODHA": 450, "LT": 175,
    "LTF": 4462, "LTIM": 150, "LUPIN": 425, "M&M": 200,
    "MANAPPURAM": 3000, "MANKIND": 225, "MARICO": 1200, "MARUTI": 50,
    "MAXHEALTH": 525, "MAZDOCK": 175, "MCX": 125, "MFSL": 400,
    "MOTHERSON": 6150, "MPHASIS": 275, "MUTHOOTFIN": 275, "NATIONALUM": 3750,
    "NAUKRI": 375, "NBCC": 6500, "NCC": 2700, "NESTLEIND": 500,
    "NHPC": 6400, "NMDC": 6750, "NTPC": 1500, "NUVAMA": 75,
    "NYKAA": 3125, "OBEROIRLTY": 350, "OFSS": 75, "OIL": 1400,
    "ONGC": 2250, "PAGEIND": 15, "PATANJALI": 900, "PAYTM": 725,
    "PERSISTENT": 100, "PETRONET": 1800, "PFC": 1300, "PGEL": 700,
    "PHOENIXLTD": 350, "PIDILITIND": 500, "PIIND": 175, "PNB": 8000,
    "PNBHOUSING": 650, "POLICYBZR": 350, "POLYCAB": 125, "POWERGRID": 1900,
    "POWERINDIA": 50, "PPLPHARMA": 2500, "PRESTIGE": 450, "RBLBANK": 3175,
    "RECLTD": 1275, "RELIANCE": 500, "RVNL": 1375, "SAIL": 4700,
    "SAMMAANCAP": 4300, "SBICARD": 800, "SBILIFE": 375, "SBIN": 750,
    "SHREECEM": 25, "SHRIRAMFIN": 825, "SIEMENS": 125, "SOLARINDS": 75,
    "SONACOMS": 1050, "SRF": 200, "SUNPHARMA": 350, "SUPREMEIND": 175,
    "SUZLON": 8000, "SYNGENE": 1000, "TATACONSUM": 550, "TATAELXSI": 100,
    "TATAPOWER": 1450, "TATASTEEL": 5500, "TATATECH": 800, "TCS": 175,
    "TECHM": 600, "TIINDIA": 200, "TITAGARH": 725, "TITAN": 175,
    "TMPV": 800, "TORNTPHARM": 250, "TORNTPOWER": 375, "TRENT": 100,
    "TVSMOTOR": 175, "ULTRACEMCO": 50, "UNIONBANK": 4425, "UNITDSPR": 400,
    "UNOMINDA": 550, "UPL": 1355, "VBL": 1025, "VEDL": 1150,
    "VOLTAS": 375, "WIPRO": 3000, "YESBANK": 31100, "ZYDUSLIFE": 900,
}

STOCK_NAMES = {
    "NIFTY": "Nifty 50", "BANKNIFTY": "Bank Nifty", "FINNIFTY": "Nifty Financial Services",
    "MIDCPNIFTY": "Nifty Midcap Select",
    "HDFCBANK": "HDFC Bank", "ICICIBANK": "ICICI Bank", "KOTAKBANK": "Kotak Mahindra Bank",
    "SBIN": "State Bank of India", "AXISBANK": "Axis Bank", "INDUSINDBK": "IndusInd Bank",
    "BANKBARODA": "Bank of Baroda", "PNB": "Punjab National Bank", "FEDERALBNK": "Federal Bank",
    "IDFCFIRSTB": "IDFC First Bank", "BANDHANBNK": "Bandhan Bank", "RBLBANK": "RBL Bank",
    "AUBANK": "AU Small Finance Bank", "CANBK": "Canara Bank", "CUB": "City Union Bank",
    "BANKINDIA": "Bank of India",
    "BAJFINANCE": "Bajaj Finance", "BAJAJFINSV": "Bajaj Finserv", "SBILIFE": "SBI Life Insurance",
    "HDFCLIFE": "HDFC Life Insurance", "ICICIPRULI": "ICICI Prudential Life", "ICICIGI": "ICICI Lombard",
    "SBICARD": "SBI Cards", "CHOLAFIN": "Cholamandalam Finance", "MUTHOOTFIN": "Muthoot Finance",
    "M&MFIN": "Mahindra Finance", "SHRIRAMFIN": "Shriram Finance", "LICHSGFIN": "LIC Housing Finance",
    "RECLTD": "REC Limited", "PFC": "Power Finance Corp", "MANAPPURAM": "Manappuram Finance",
    "CANFINHOME": "Can Fin Homes", "ABCAPITAL": "Aditya Birla Capital",
    "TCS": "Tata Consultancy Services", "INFY": "Infosys", "WIPRO": "Wipro",
    "HCLTECH": "HCL Technologies", "TECHM": "Tech Mahindra", "LTIM": "LTIMindtree",
    "MPHASIS": "Mphasis", "COFORGE": "Coforge", "PERSISTENT": "Persistent Systems",
    "LTTS": "L&T Technology Services", "OFSS": "Oracle Financial Services", "TATAELXSI": "Tata Elxsi",
    "NAUKRI": "Info Edge (Naukri)",
    "TATAMOTORS": "Tata Motors", "MARUTI": "Maruti Suzuki", "M&M": "Mahindra & Mahindra",
    "BAJAJ-AUTO": "Bajaj Auto", "EICHERMOT": "Eicher Motors", "HEROMOTOCO": "Hero MotoCorp",
    "ASHOKLEY": "Ashok Leyland", "TVSMOTOR": "TVS Motor", "ESCORTS": "Escorts Kubota",
    "MOTHERSON": "Samvardhana Motherson", "BALKRISIND": "Balkrishna Industries", "BHARATFORG": "Bharat Forge",
    "BOSCHLTD": "Bosch", "MRF": "MRF", "APOLLOTYRE": "Apollo Tyres", "EXIDEIND": "Exide Industries",
    "SUNPHARMA": "Sun Pharma", "DRREDDY": "Dr. Reddy's Labs", "CIPLA": "Cipla",
    "DIVISLAB": "Divi's Laboratories", "BIOCON": "Biocon", "AUROPHARMA": "Aurobindo Pharma",
    "LUPIN": "Lupin", "TORNTPHARM": "Torrent Pharma", "ALKEM": "Alkem Laboratories",
    "ABBOTINDIA": "Abbott India", "GLENMARK": "Glenmark Pharma", "IPCALAB": "IPCA Laboratories",
    "LAURUSLABS": "Laurus Labs", "ZYDUSLIFE": "Zydus Lifesciences", "APOLLOHOSP": "Apollo Hospitals",
    "FORTIS": "Fortis Healthcare", "MAXHEALTH": "Max Healthcare", "METROPOLIS": "Metropolis Healthcare",
    "LALPATHLAB": "Dr. Lal PathLabs",
    "HINDUNILVR": "Hindustan Unilever", "ITC": "ITC", "NESTLEIND": "Nestle India",
    "BRITANNIA": "Britannia Industries", "DABUR": "Dabur India", "MARICO": "Marico",
    "GODREJCP": "Godrej Consumer Products", "COLPAL": "Colgate-Palmolive", "TATACONSUM": "Tata Consumer Products",
    "VBL": "Varun Beverages", "UBL": "United Breweries", "MCDOWELL-N": "United Spirits",
    "JUBLFOOD": "Jubilant FoodWorks", "PAGEIND": "Page Industries", "TITAN": "Titan Company",
    "BATAINDIA": "Bata India",
    "RELIANCE": "Reliance Industries", "ONGC": "ONGC", "IOC": "Indian Oil Corporation",
    "BPCL": "Bharat Petroleum", "HINDPETRO": "Hindustan Petroleum", "GAIL": "GAIL India",
    "PETRONET": "Petronet LNG", "MGL": "Mahanagar Gas", "IGL": "Indraprastha Gas",
    "GUJGASLTD": "Gujarat Gas",
    "NTPC": "NTPC", "POWERGRID": "Power Grid Corp", "TATAPOWER": "Tata Power",
    "NHPC": "NHPC", "TORNTPOWER": "Torrent Power", "JSWENERGY": "JSW Energy",
    "TATASTEEL": "Tata Steel", "JSWSTEEL": "JSW Steel", "HINDALCO": "Hindalco Industries",
    "VEDL": "Vedanta", "COALINDIA": "Coal India", "NMDC": "NMDC",
    "SAIL": "Steel Authority of India", "NATIONALUM": "National Aluminium", "JINDALSTEL": "Jindal Steel & Power",
    "HINDZINC": "Hindustan Zinc",
    "LT": "Larsen & Toubro", "ADANIENT": "Adani Enterprises", "ADANIPORTS": "Adani Ports",
    "DLF": "DLF", "GODREJPROP": "Godrej Properties", "OBEROIRLTY": "Oberoi Realty",
    "LODHA": "Macrotech Developers", "NCC": "NCC", "POLYCAB": "Polycab India",
    "HAVELLS": "Havells India", "ASTRAL": "Astral",
    "ULTRACEMCO": "UltraTech Cement", "SHREECEM": "Shree Cement", "AMBUJACEM": "Ambuja Cements",
    "ACC": "ACC", "GRASIM": "Grasim Industries", "DALBHARAT": "Dalmia Bharat",
    "RAMCOCEM": "Ramco Cements", "JKCEMENT": "JK Cement",
    "PIDILITIND": "Pidilite Industries", "SRF": "SRF", "ATUL": "Atul",
    "DEEPAKNTR": "Deepak Nitrite", "NAVINFLUOR": "Navin Fluorine", "UPL": "UPL",
    "PIIND": "PI Industries", "TATACHEM": "Tata Chemicals", "AARTIIND": "Aarti Industries",
    "FINEORG": "Fine Organic Industries",
    "BHARTIARTL": "Bharti Airtel", "IDEA": "Vodafone Idea", "INDUSTOWER": "Indus Towers",
    "SIEMENS": "Siemens", "ABB": "ABB India", "BHEL": "BHEL",
    "BEL": "Bharat Electronics", "HAL": "Hindustan Aeronautics", "CUMMINSIND": "Cummins India",
    "VOLTAS": "Voltas", "CROMPTON": "Crompton Greaves Consumer", "DIXON": "Dixon Technologies",
    "IRCTC": "IRCTC", "INDIGO": "InterGlobe Aviation", "MCX": "Multi Commodity Exchange",
    "IEX": "Indian Energy Exchange", "CDSL": "CDSL", "ZOMATO": "Zomato", "ETERNAL": "Zomato",
    "ASIANPAINT": "Asian Paints", "DMART": "Avenue Supermarts", "BSE": "BSE Limited",
    "ADANIGREEN": "Adani Green Energy", "ADANIENSOL": "Adani Energy Solutions",
    "CGPOWER": "CG Power", "HUDCO": "HUDCO", "BDL": "Bharat Dynamics",
    "CONCOR": "Container Corporation", "DELHIVERY": "Delhivery", "GMRAIRPORT": "GMR Airports",
    "CAMS": "CAMS", "BLUESTARCO": "Blue Star", "AMBER": "Amber Enterprises",
    "APLAPOLLO": "APL Apollo Tubes", "ANGELONE": "Angel One", "360ONE": "360 ONE WAM",
}


def fetch_lot_sizes_from_zerodha():
    try:
        url = "https://api.kite.trade/instruments/NFO"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        }

        response = requests.get(url, headers=headers, timeout=15)

        if response.status_code == 200:
            df = pd.read_csv(StringIO(response.text))
            fut_df = df[df['instrument_type'] == 'FUT']
            lot_sizes = {}
            for _, row in fut_df.iterrows():
                symbol = str(row.get('name', '')).strip().upper()
                raw_lot = row.get('lot_size', 0)
                lot_size = int(raw_lot) if raw_lot is not None else 0
                if symbol and symbol not in ['SENSEX', 'BANKEX', 'SENSEX50', 'NIFTYNXT50']:
                    if symbol not in lot_sizes and lot_size > 0:
                        lot_sizes[symbol] = lot_size

            print(f"[Zerodha API] Fetched lot sizes for {len(lot_sizes)} stocks")
            return lot_sizes

    except Exception as e:
        print(f"[Zerodha API] Fetch failed: {e}")

    return {}


def get_fo_stocks():
    live_lot_sizes = fetch_lot_sizes_from_zerodha()

    if live_lot_sizes:
        stocks = []
        for symbol, lot_size in live_lot_sizes.items():
            name = STOCK_NAMES.get(symbol, symbol)
            sector = SECTOR_MAPPING.get(symbol, 'Others')
            stocks.append({
                'ticker': symbol,
                'name': name,
                'sector': sector,
                'lotSize': lot_size
            })
        return sorted(stocks, key=lambda x: (x['sector'], x['ticker']))

    stocks = []
    for ticker, lot_size in DEFAULT_LOT_SIZES.items():
        name = STOCK_NAMES.get(ticker, ticker)
        sector = SECTOR_MAPPING.get(ticker, 'Others')
        stocks.append({
            'ticker': ticker,
            'name': name,
            'sector': sector,
            'lotSize': lot_size
        })
    return sorted(stocks, key=lambda x: (x['sector'], x['ticker']))


# ============ API ENDPOINTS ============

@app.get("/health")
async def health():
    return {"status": "ok", "service": "quantpair-analysis"}


@app.get("/api/fetch/{ticker}")
async def api_fetch_stock(ticker: str, days: int = 200):
    result = fetch_stock_data(ticker, days)
    if not result:
        raise HTTPException(status_code=404, detail=f"Failed to fetch data for {ticker}")
    return result


class AnalyzePairRequest(BaseModel):
    stockX: str
    stockY: str

@app.post("/api/analyze")
async def api_analyze_pair(req: AnalyzePairRequest):
    result = analyze_pair(req.stockX, req.stockY)
    if 'error' in result:
        raise HTTPException(status_code=400, detail=result['error'])
    return result


class RefreshZScoreRequest(BaseModel):
    stockX: str
    stockY: str
    beta: float
    intercept: float
    sigma: float
    meanResidual: float = 0

@app.post("/api/refresh-zscore")
async def api_refresh_zscore(req: RefreshZScoreRequest):
    try:
        symbol_x = get_yahoo_symbol(req.stockX)
        symbol_y = get_yahoo_symbol(req.stockY)

        stock_x = yf.Ticker(symbol_x)
        stock_y = yf.Ticker(symbol_y)

        hist_x = stock_x.history(period="1d")
        hist_y = stock_y.history(period="1d")

        if hist_x.empty or hist_y.empty:
            raise HTTPException(status_code=400, detail="Failed to fetch latest prices")

        price_x = float(hist_x['Close'].iloc[-1])
        price_y = float(hist_y['Close'].iloc[-1])

        predicted_y = req.beta * price_x + req.intercept
        current_residual = price_y - predicted_y
        current_z_score = (current_residual - req.meanResidual) / req.sigma if req.sigma != 0 else 0

        if current_z_score > 2:
            trade_signal = "SHORT_X_LONG_Y"
        elif current_z_score < -2:
            trade_signal = "LONG_X_SHORT_Y"
        else:
            trade_signal = "WAIT"

        return {
            'stockX': req.stockX,
            'stockY': req.stockY,
            'priceX': price_x,
            'priceY': price_y,
            'currentZScore': current_z_score,
            'tradeSignal': trade_signal,
            'success': True
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class StockInfo(BaseModel):
    ticker: str
    name: str
    sector: str
    lotSize: int

class BatchSectorRequest(BaseModel):
    stocks: List[StockInfo]

@app.post("/api/batch-sector")
async def api_batch_sector(req: BatchSectorRequest):
    if len(req.stocks) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 stocks")

    stock_data = {}
    for stock in req.stocks:
        data = fetch_stock_data(stock.ticker)
        if data:
            stock_data[stock.ticker] = data
        else:
            print(f"Warning: Failed to fetch {stock.ticker}")

    if len(stock_data) < 2:
        raise HTTPException(status_code=400, detail="Could not fetch enough stock data")

    results = []
    tickers = list(stock_data.keys())
    stocks_dict = {s.ticker: s for s in req.stocks}

    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            ticker_x = tickers[i]
            ticker_y = tickers[j]

            analysis = analyze_pair_cached(stock_data[ticker_x], stock_data[ticker_y])

            if 'error' not in analysis:
                stock_x_meta = stocks_dict.get(ticker_x)
                stock_y_meta = stocks_dict.get(ticker_y)

                results.append({
                    'stockXTicker': ticker_x,
                    'stockYTicker': ticker_y,
                    'stockXName': stock_x_meta.name if stock_x_meta else ticker_x,
                    'stockYName': stock_y_meta.name if stock_y_meta else ticker_y,
                    'stockXLotSize': stock_x_meta.lotSize if stock_x_meta else 1,
                    'stockYLotSize': stock_y_meta.lotSize if stock_y_meta else 1,
                    'stockXLastPrice': analysis['stockX']['lastPrice'],
                    'stockYLastPrice': analysis['stockY']['lastPrice'],
                    'beta': analysis['beta'],
                    'intercept': analysis['intercept'],
                    'adf': analysis['adf'],
                    'isCointegrated': analysis['isCointegrated'],
                    'errorRatio': analysis['errorRatio'],
                    'sigma': analysis['sigma'],
                    'meanResidual': analysis['meanResidual'],
                    'standardError': analysis['standardError'],
                    'currentZScore': analysis['currentZScore'],
                    'tradeSignal': analysis['tradeSignal'],
                    'zScoreHistory': analysis.get('zScoreHistory', [])
                })

    return {
        'success': True,
        'stocksDownloaded': len(stock_data),
        'pairsAnalyzed': len(results),
        'results': results
    }


@app.get("/api/fo-stocks")
async def api_fo_stocks():
    stocks = get_fo_stocks()
    return {'stocks': stocks, 'count': len(stocks)}


@app.get("/api/fo-stocks/sectors")
async def api_fo_sectors():
    stocks = get_fo_stocks()
    sectors = {}
    for stock in stocks:
        sector = stock['sector']
        if sector not in sectors:
            sectors[sector] = []
        sectors[sector].append(stock)
    return {'sectors': sectors}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
