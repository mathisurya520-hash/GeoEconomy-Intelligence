# 🌍 GeoEconomy Intelligence
### Russia–Ukraine Conflict: Global Economic Impact Analysis

GeoEconomy Intelligence is an interactive data analytics project that explores global economic trends and the economic impact surrounding the Russia–Ukraine conflict.

The project combines a **Streamlit web application** and a **Power BI interactive dashboard** to analyze GDP, inflation, unemployment, international trade, and Brent crude oil prices across selected countries.

---

## 🎯 Project Objectives

- Analyze economic trends across selected countries.
- Explore economic indicators before and after the Russia–Ukraine conflict.
- Examine changes in global oil and energy prices.
- Compare international imports, exports, and trade balances.
- Build experimental forecasting models using Machine Learning.
- Present insights through interactive dashboards and visualizations.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly |
| Machine Learning | Scikit-learn |
| Web Application | Streamlit |
| Dashboard | Microsoft Power BI |
| Data Sources | World Bank API, FRED |
| Version Control | Git, GitHub |

---

## 🌐 Streamlit Web Application

The interactive website contains seven sections:

1. **Overview** – Global economic indicators, country comparisons, and dataset preview.
2. **War & Conflict Analysis** – Conflict timeline and economic indicator comparisons for selected countries.
3. **Energy & Oil Analysis** – Daily, monthly, and yearly Brent crude oil price trends.
4. **Global Inflation** – Inflation trends and country-wise comparisons.
5. **International Trade** – Imports, exports, trade balance, and trade position analysis.
6. **Economic Forecasting** – Experimental Linear Regression and Random Forest forecasts with chronological validation.
7. **About Project** – Project objectives, methodology, sources, and limitations.

### Run the Streamlit Application

**1. Clone the repository**

```bash
git clone https://github.com/mathisurya520-hash/GeoEconomy-Intelligence.git
```

**2. Navigate to the project folder**

```bash
cd GeoEconomy-Intelligence
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the environment (Windows)**

```bash
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the application**

```bash
streamlit run app.py
```

The application will open at:

`http://localhost:8501`

---

## 📊 Power BI Dashboard

The project also includes an interactive Power BI report with six analytical pages:

1. **Global Economic Overview** – GDP, inflation, unemployment, and oil price indicators.
2. **Russia–Ukraine War Impact Analysis** – Economic comparisons between Russia and Ukraine.
3. **Oil & Energy Price Trends** – Historical Brent oil price analysis.
4. **Inflation Comparison** – Country-wise inflation trends and rankings.
5. **International Trade Analysis** – Imports, exports, trade balance, and trade volume.
6. **Country-wise Economic Comparison** – Comparative economic performance across selected countries.

**Power BI Report File:** `war_global.pbix`

Open the PBIX file using Microsoft Power BI Desktop to explore the interactive report.

---

## 📁 Project Structure

```text
GeoEconomy-Intelligence/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── war_global.pbix
│
├── data/
│   ├── world_bank_economic_data.csv
│   └── brent_oil_prices.csv
│
└── src/
    ├── data_analysis.py
    ├── data_loader.py
    └── oil_data_loader.py
```

---

## 📚 Data Sources

- **World Bank – World Development Indicators:** GDP, inflation, unemployment, imports, and exports.
  https
