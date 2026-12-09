# SmartCrop AI: AI-Powered Tools for Smarter, More Sustainable Farming

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-ee4c2c.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6+-orange.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/pytest-44%20passed%20(100%25)-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

SmartCrop AI is an offline-first, scientific machine learning digital assistant engineered for Indian and global agriculture. It replaces cloud-hosted proprietary LLMs with **11 locally-trained machine learning and deep learning models** operating across 22 scheduled Indian languages and English.

---

## Key Features & Core Machine Learning Engines

1. **Crop Suitability Recommendation**: 5-fold cross-validated Random Forest ensemble (99.55% CV accuracy) evaluating soil NPK chemistry, pH, rainfall, and temperature.
2. **Plant Pathology & Grad-CAM Heatmaps**: PyTorch CNN diagnosing 8 foliar diseases with transparent gradient-weighted visual attention activation heatmaps, curative chemical dosages, and organic bio-remedies.
3. **Fertilizer Deficit Optimization**: Multi-class nutrient classifier identifying specific soil deficiencies (Urea, DAP, 14-35-14) with exact application rates.
4. **Predictive Harvest Yield**: Gradient Boosting Regressor ($R^2 = 0.9967$, MAE = 0.22 qtl/acre) delivering point yield estimates and 90% confidence prediction intervals $[Q_{0.05}, Q_{0.95}]$.
5. **Market Price Intelligence & Spatial Mandi Router**: Holt-Winters Triple Exponential Smoothing forecasting 24 weeks of mandi prices with net return optimization after freight deduction.
6. **Integrated Pest & Weed Classifier**: Deep CNN vision model distinguishing destructive crop insects from invasive weeds with biological and IPM controls.
7. **Botanical Plant Identification**: 10-class flora convolutional network extracting binomial taxonomy and companion planting characteristics.
8. **Crop Foliage Health Monitor (GLI)**: Radiometric Green Leaf Index $(2G - R - B) / (2G + R + B)$ scoring canopy vitality on a 0-100 scale with foliar uniformity indicators.
9. **FAO-56 Smart Irrigation Scheduler**: Penman-Monteith reference evapotranspiration ($ET_0$) adjusted by crop growth stage coefficient ($K_c$) for precision water budgeting.
10. **Farm Finance & Economic ROI Calculator**: Farm ledger calculating gross revenue, cultivation expenses, net profit, ROI percentage, break-even price, and persistent expense tracking.
11. **SmartCrop GPT (Offline Multilingual Assistant)**: Rasa-style character n-gram TF-IDF vectorizer + Logistic Regression intent classifier + Cosine similarity retrieval over 1,500+ Kisan Call Centre (KCC) agronomist Q&As.

---

## Technology Stack

- **Backend**: Python 3.13, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy ORM, SQLite.
- **Machine Learning**: Scikit-Learn, PyTorch, XGBoost, Statsmodels, NumPy, Pandas, Joblib.
- **Frontend**: HTML5, Vanilla CSS3 (Earthy Green `#386641`, Sand `#E5E8E3`, Harvest Yellow `#E6AF2E`, PT Sans font), Jinja2, Web Speech API (STT & TTS), Responsive Mobile Drawer (`<768px`).
- **Data Persistence**: SQLite database (`smartcrop.db`) + Browser `localStorage`.
- **Localization**: Native zero-latency support for 22 Indian languages + English.

---

## Quickstart & Local Setup

### 1. Prerequisites
- Python 3.10+ (Python 3.13 recommended)
- Git

### 2. Clone Repository & Setup Virtual Environment
```bash
git clone https://github.com/your-username/smartcrop-ai.git
cd smartcrop-ai
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Data Preparation & Model Training (Single Command)
All 11 machine learning and deep learning models can be trained locally with:
```bash
python training/train_all.py
```
This automatically downloads/generates the datasets, performs stratified 70/15/15 splits, trains all scikit-learn/PyTorch pipelines, and serializes artifacts into `models/`.

### 5. Launch the Web Application
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Open your browser at **[http://localhost:8000](http://localhost:8000)**.
Interactive Swagger API documentation is available at **[http://localhost:8000/docs](http://localhost:8000/docs)**.

---

## Running Automated Tests

Run the complete test suite verifying all 25 user acceptance test cases (UTC-01 to UTC-25) and unit tests:
```bash
python -m pytest tests/ -v
```
**Test Result**: 44 passed, 0 failed (100% pass rate).

---

## Running with Docker

Run the entire application in an isolated container:
```bash
docker-compose up --build
```
Access the application at `http://localhost:8000`.

---

## Documentation

- [System Architecture](docs/architecture.md): 3-tier architecture, data flow, and directory structure.
- [Model Cards](docs/model-cards.md): Detailed model cards for all 11 models with datasets, metrics, and architectures.
- [Test Cases Matrix](docs/test-cases.md): Formal verification report for UTC-01 through UTC-25.
- [Presentation & Viva Voce Guide](docs/presentation-and-viva.md): Project presentation slide deck and 20+ technical viva voce Q&A.
- [Dataset Plan](docs/dataset-plan.md): Specification of datasets, sources, sizes, and cleaning procedures.

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.
