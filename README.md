# FraudShield

### Intelligent Financial Fraud Detection & Risk Intelligence System

![Python](https://img.shields.io/badge/Python-3.14.3-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react&logoColor=black)
![Node.js](https://img.shields.io/badge/Node.js-22_LTS-339933?logo=node.js&logoColor=white)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4)

## Overview

FraudShield is an end-to-end machine learning-based financial fraud detection and risk intelligence platform. It identifies potentially fraudulent transactions by combining transaction attributes with personalized customer behavioural analysis, explainable AI and continuous data distribution monitoring.

Rather than relying exclusively on predefined fraud rules, FraudShield evaluates transactions in the context of a customer's historical spending patterns, device usage, geographical deviations, transaction frequency and interactions with merchants and payees.

The platform provides an integrated interface for transaction analysis, customer profiling, model comparison, fraud investigation and monitoring. It is designed for local demonstration and financial risk assessment.

## Key features

| Feature | Description |
| --- | --- |
| Personalized behavioural analysis | Derives risk-related features from each customer's earlier transactions. |
| Multi-model fraud detection | Supports XGBoost, Random Forest, Histogram Gradient Boosting and Logistic Regression. |
| Explainable AI | Uses SHAP to explain the contribution of features to predictions. |
| Automatic fraud scoring | Processes newly imported transactions using the selected model. |
| Batch analysis | Scores existing transactions with model-specific progress tracking. |
| Multi-model comparison | Compares predictions and explanations across available models. |
| Model management | Supports model version selection, activation and prediction history. |
| Adaptive drift monitoring | Uses PSI to identify changes in feature distributions. |
| Transaction import | Validates Excel workbooks and previews records before confirmation. |
| Customer intelligence | Displays transaction history, customer statistics and registered location information. |
| Investigation management | Creates and tracks cases for suspicious transactions. |
| Analytical dashboards | Visualizes transaction statistics, risk indicators and monitoring results. |
| Deployment automation | Provides Windows batch scripts for setup, startup and data reset. |

## System architecture

```mermaid
flowchart TD
    U[User] --> UI[React and Vite frontend]
    UI <-->|REST API / SSE| API[FastAPI backend]
    API --> S[Application services]
    S <--> DB[(SQLite database)]
    S --> FE[Behavioural feature engineering]
    FE --> ML[Machine learning models]
    ML --> PR[Risk probability and alert decision]
    ML --> XAI[SHAP explanations]
    S --> CSV[Master CSV]
    CSV --> PSI[PSI drift monitoring]
    PR --> API
    XAI --> API
    PSI --> API
    UI --> OSM[OpenStreetMap / Nominatim]
```

The frontend communicates with the backend through REST APIs. The backend manages validation, data storage, feature engineering, model inference and monitoring. Server-sent events notify the frontend of relevant state changes.

## Machine learning models

| Algorithm | Role |
| --- | --- |
| XGBoost | Gradient-boosted decision trees for nonlinear fraud patterns. |
| Random Forest | Ensemble of decision trees for classification. |
| Histogram Gradient Boosting | Histogram-based boosting for efficient nonlinear classification. |
| Logistic Regression | Linear probabilistic classification and comparison baseline. |

Each model produces a fraud probability. A transaction is flagged when its probability meets or exceeds the model's configured decision threshold. A flag is a risk indicator, not proof of fraud.

### Personalized feature engineering

Examples of engineered features include:

- Distance between registered and transaction locations.
- Device changes and account age.
- Transaction frequency over the preceding hour, day, week and month.
- Recent failed transaction attempts.
- Historical average spending and amount deviation.
- Unusual transaction timing.
- Previously unseen merchants and payees.
- Time since the previous transaction and historical activity coverage.

Historical features use transactions strictly earlier than the transaction being scored. Personalization is achieved through customer-specific input features, not by training a separate model for every customer.

### Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) estimates how individual features contribute to a model prediction relative to a baseline. FraudShield provides model explanations to help users understand why a transaction received a particular risk score.

Positive contributions increase the explained model output; negative contributions decrease it. The output units depend on the explainer used. SHAP explanations describe model behaviour and do not establish causality.

### Adaptive drift monitoring

FraudShield compares reference and incoming feature distributions using the Population Stability Index (PSI):

$$\mathrm{PSI}=\sum_i (C_i-R_i)\ln\left(\frac{C_i}{R_i}\right)$$

Here, $R_i$ and $C_i$ are the reference and current proportions in group $i$. Small-value smoothing avoids division by zero and undefined logarithms.

| PSI | Interpretation |
| --- | --- |
| Below 0.10 | Low drift |
| 0.10 to below 0.25 | Moderate drift |
| 0.25 or above | High drift |

Monitored features include amount, distance from home, amount deviation ratio, device change, unusual transaction time, new merchant and new payee indicators.

Monitoring supports fixed and adaptive reference comparisons, historical and rolling views, and data-quality checks. Drift is an early warning signal, not a direct measurement of model accuracy. The system does not automatically retrain models.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, JavaScript (JSX), CSS, Vite |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| Database | SQLite |
| Machine learning | Scikit-learn, XGBoost, Joblib |
| Explainable AI | SHAP |
| Data processing | Pandas, NumPy, SciPy, OpenPyXL |
| Visualization | Recharts, Matplotlib, Lucide React |
| Location intelligence | OpenStreetMap, Nominatim reverse geocoding |
| Runtime and tooling | Python, Node.js, pip, npm |
| Deployment | Windows Batch, PowerShell, WinGet |
| Version control | Git and GitHub |

## Project structure

Simplified layout (generated files and individual model artifacts omitted):

```text
FraudShield/
├── backend/
│   ├── routers/          # REST API endpoints
│   ├── schemas/          # Request and response data structures
│   ├── services/         # Application and inference logic
│   ├── database.py       # SQLite connection and initialization
│   └── main.py           # FastAPI entry point
├── frontend/
│   ├── src/              # React application
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
├── modules/              # Fraud intelligence and analytical modules
├── models/               # Trained model artifacts and versions
├── data/                 # Local database, master CSV and operational data
├── requirements.txt
├── SETUP FRAUDSHIELD.bat
├── START FRAUDSHIELD.bat
├── RESET FRAUDSHIELD.bat
└── README.md
```

## Installation and setup

### System prerequisites

- Windows x64 with PowerShell.
- Python 3.14.3 (64-bit).
- Node.js 22 LTS (64-bit), including npm.
- Internet access for dependency installation and optional location lookup.
- WinGet for automatic runtime installation attempts (manual installation is an alternative).
- Required trained model artifacts and the complete project files.

Python packages are defined in `requirements.txt`. JavaScript packages are defined in `frontend/package.json` and locked in `frontend/package-lock.json`. Node.js is installed separately, not through pip.

### Option 1: Automated Windows setup (recommended)

1. Download the complete project as a ZIP and extract it, or clone the repository:

   ```powershell
   git clone https://github.com/KeerthiVasan11411/Fraud-Shield-Demo.git
   cd Fraud-Shield-Demo
   ```

2. Double-click `SETUP FRAUDSHIELD.bat`. The setup script checks required files and runtimes, attempts to install missing runtimes through WinGet, creates the virtual environment, installs dependencies, checks Python compatibility and builds the frontend.
3. After setup succeeds, double-click `START FRAUDSHIELD.bat`.
4. The launcher starts the backend and frontend, checks their HTTP responses and opens the default browser.

If automatic runtime installation fails, install the specified versions from [Python](https://www.python.org/downloads/) and [Node.js](https://nodejs.org/en/download), ensure they are on PATH and rerun setup. Do not copy `.venv` or `node_modules` from another computer.

### Option 2: Manual installation

From the project root in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
```

Verify that the selected Python interpreter is version 3.14.3 and Node.js is version 22 before installation.

Start the backend in one terminal from the project root:

```powershell
$env:FRAUDSHIELD_AUTO_DRIFT = '1'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in a second terminal from the project root:

```powershell
cd frontend
npm.cmd run dev -- --strictPort
```

### Application URLs

| Service | Local URL |
| --- | --- |
| FraudShield dashboard | http://127.0.0.1:5173 |
| Backend | http://127.0.0.1:8000 |
| Swagger API documentation | http://127.0.0.1:8000/docs |
| ReDoc API documentation | http://127.0.0.1:8000/redoc |
| Backend health check | http://127.0.0.1:8000/health |

Keep both server processes running while using the application. Stop them with `Ctrl+C` in their respective terminals when finished.

## Application workflow

1. Import an Excel workbook containing `Customers` and `Transactions` sheets.
2. Review validation results and confirm the import.
3. Select an available model and perform automatic, batch or individual transaction analysis.
4. Review fraud probabilities, alerts and SHAP explanations.
5. Compare model predictions and inspect customer transaction history.
6. Create investigation cases for transactions requiring further review.
7. Monitor distribution drift and data quality as new transactions arrive.

## REST API overview

The following are representative endpoints; consult Swagger for the complete request and response schemas.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Backend liveness |
| GET | `/api/v1/transactions` | Filter and list transactions |
| GET | `/api/v1/transactions/{transaction_id}` | Transaction details |
| POST | `/api/v1/transactions/import` | Upload workbook for preview |
| POST | `/api/v1/transactions/import/{job_id}/confirm` | Confirm import |
| POST | `/api/v1/transactions/analyze` | Multi-model analysis |
| GET | `/api/v1/customers/{customer_id}` | Customer profile |
| POST | `/api/v1/predictions` | Score a transaction |
| POST | `/api/v1/predictions/batch/start` | Start batch scoring |
| GET | `/api/v1/predictions/batch/status` | Batch progress |
| GET | `/api/v1/explanations/{transaction_id}` | Model explanation |
| GET | `/api/v1/models` | Model versions |
| POST | `/api/v1/models/{version}/activate` | Activate model |
| GET | `/api/v1/model-evaluations` | Evaluation runs |
| GET | `/api/v1/analytics/overview` | Dashboard statistics |
| GET | `/api/v1/monitoring/status` | Drift monitoring status |
| GET | `/api/v1/cases` | Investigation cases |
| GET | `/api/v1/events` | Server-sent change notifications |

## Resetting operational data

> [!WARNING]
> `RESET FRAUDSHIELD.bat` permanently deletes operational data. Close the application servers and any open data files before running it. Read the confirmation prompt carefully. Do not run it on data you need to retain.

## Troubleshooting

| Issue | Suggested action |
| --- | --- |
| Python or Node.js not detected | Install the required runtime, reopen the terminal and rerun setup. |
| Dependency installation fails | Check internet access, package availability and runtime compatibility. |
| Port 8000 or 5173 already in use | Stop existing servers using those ports before starting FraudShield. |
| Model loading fails | Verify required model artifacts and the package versions used to train them. |
| Frontend cannot reach backend | Check backend terminal logs and the `/health` endpoint. |
| Location name unavailable | Check internet access; coordinates can still be displayed. |

## Limitations and responsible use

- FraudShield is a local demonstration platform, not a production-certified banking system.
- Model alerts indicate potential fraud and require appropriate investigation.
- Model comparison on unlabeled operational transactions measures prediction behaviour, not supervised accuracy or recall.
- Drift monitoring does not establish model degradation or automatically retrain models.
- The local application is not designed for public network exposure without additional authentication, authorization, security and privacy controls.
- Use only trusted model artifacts; serialized Joblib/Pickle files can execute code when loaded.
- Do not commit confidential financial data, credentials or customer records to a public repository.
- Public Nominatim requests must comply with its [usage policy](https://operations.osmfoundation.org/policies/nominatim/). Do not submit private customer locations to the public service.
- Clean Windows client installation and pinned dependency availability must be verified before distribution.

## Acknowledgements

Built using the open-source Python, FastAPI, React, Scikit-learn, XGBoost and SHAP ecosystems. Location data is provided by [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

---

**FraudShield — Personalized fraud intelligence, explainable predictions and continuous monitoring.**
