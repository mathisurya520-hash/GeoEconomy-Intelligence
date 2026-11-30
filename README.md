# GeoEconomy Intelligence

An interactive Streamlit case study of macroeconomic, trade, and energy-market
indicators around the Russia-Ukraine conflict.

## Run the application on Windows

1. Open PowerShell in the project folder:

   ```powershell
   cd "C:\Users\Bomathi\OneDrive\Desktop\War_global"
   ```

2. If this is a fresh setup, create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run the interpreter and Streamlit directly
   using `.\.venv\Scripts\python.exe` and
   `.\.venv\Scripts\streamlit.exe`.

3. Install the packages listed in `requirements.txt`:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Start the website:

   ```powershell
   python -m streamlit run app.py
   ```

5. Open the local URL printed by Streamlit, usually
   `http://localhost:8501`.

## Where to change the website

The complete Streamlit application is in the root [app.py](./app.py). Its
sidebar contains all seven pages:

1. **Overview** - country indicator comparisons and a downloadable data preview.
2. **War & Conflict Analysis** - sourced timeline and descriptive economic,
   trade, and energy context.
3. **Energy & Oil Analysis** - date filter, daily Brent prices, monthly/yearly
   means, KPI cards, and CSV export.
4. **Global Inflation** - indicator cards, country comparisons, and data table.
5. **International Trade** - World Bank imports/exports, calculated trade
   balance, country/year filters, surplus/deficit charts, and CSV export.
6. **Economic Forecasting** - chronological holdout evaluation for Linear
   Regression and Random Forest, for GDP, inflation, unemployment, or Brent oil.
7. **About Project** - objectives, research questions, sources, methods,
   limitations, and future work.

To edit a page, open `app.py` and find its `elif page == "..."` block. The
dashboard uses the existing `data` folder and keeps the existing data-loading
scripts in `src`; no second copy of the app code is needed.

## Data and dependencies

- `data/world_bank_economic_data.csv` contains the local country-level GDP,
  inflation, and unemployment observations.
- `data/brent_oil_prices.csv` contains daily Brent spot-price observations.
- Trade observations are retrieved from the public World Bank Indicators API
  when the trade or conflict page is opened. Results are cached for one day.
  An internet connection is needed for the first fetch; the app displays an
  error if the service cannot be reached rather than fabricating trade data.
- Sources are linked in the relevant pages: World Bank WDI, FRED
  (DCOILBRENTEU), the United Nations, the EU Council, and the IEA.
- Dependencies are listed in `requirements.txt`. MySQL is not currently
  connected to the Streamlit app.

## Reading the forecasts responsibly

The annual macroeconomic dataset has very few observations. Forecasts are
experimental extrapolations, and model metrics on a short holdout are not
evidence of reliable future performance. Oil forecast dates approximate
business days and do not account for market holidays. The conflict page shows
descriptive changes, not causal estimates of the conflict's effect.