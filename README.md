# Suzgi AI · NephroPredict

**Платформа машинного обучения и клинического скрининга для раннего выявления риска хронической болезни почек (ХБП / СБА)**  
**Machine Learning and Clinical Screening Platform for Early Chronic Kidney Disease (CKD) Risk Detection**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Web-Flask-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![ML](https://img.shields.io/badge/ML-CatBoost%20%7C%20XGBoost%20%7C%20LightGBM-2E8B57)](#архитектура-ml-пайплайна)
[![Explainability](https://img.shields.io/badge/XAI-SHAP-FF6F00)](#архитектура-ml-пайплайна)
[![Localization](https://img.shields.io/badge/Lang-RU%20%7C%20EN%20%7C%20KZ-4582BD)](#веб-приложение-web_app)

[Русская версия](#о-проекте) · [English Version](#about-the-project)

---

## О проекте

**Suzgi AI (NephroPredict)** — исследовательская и прикладная система поддержки принятия врачебных решений (CDSS), направленная на доклинический скрининг риска хронической болезни почек (ХБП / Созылмалы бүйрек ауруы) за 6 месяцев до постановки клинического диагноза.

Проект объединяет воспроизводимый 5-этапный пайплайн машинного обучения (внутренняя кросс-валидация на когортах NHANES и внешняя валидация на когорте CKD-ROUTE), объяснимый искусственный интеллект (SHAP) и веб-приложение на базе **Flask**.

### Ключевые особенности
* **Защита от утечки данных (No Target Leakage):** строгая внутрифолдовая обработка данных и разделение выборок на каждом этапе.
* **Двухуровневый ансамбль (Stacking):** сочетание моделей градиентного бустинга (`CatBoost`, `XGBoost`, `LightGBM`), `Random Forest` и мета-классификатора (`Logistic Regression L2`).
* **Объяснимый ИИ (SHAP):** оценка вклада признаков на уровне когорты и отдельного пациента.
* **Внешняя валидация и калибровка:** перенос замороженных порогов (`frozen thresholds`), анализ сдвига когорт, калибровка вероятностей и анализ полезности решений (Decision Curve Analysis).
* **Графики и таблицы на казахском языке:** готовые визуализации (`figures_kk/`) и сводные таблицы (`tables_kk/`) в форматах PNG, SVG, CSV и XLSX.

### Архитектура ML-пайплайна

| Этап | Скрипт | Основные задачи |
| :--- | :--- | :--- |
| **Stage 1** | `src/stage_01_audit_prep.py` | Аудит когорт, анализ пропусков (`missingness`), гармонизация переменных и целевых меток (KDIGO / CKD-EPI / ACR). |
| **Stage 2** | `src/stage_02_train_models.py` | Кросс-валидация и сравнение базовых моделей по ROC-AUC, PR-AUC, Brier Score и калибровке. |
| **Stage 3** | `src/stage_03_ensembles_fe.py` | Feature Engineering, абляционный анализ, ансамбли (`Stacking`), выбор порогов и расчёт SHAP. |
| **Stage 4** | `src/stage_04_ckd_route.py` | Аудит когорты CKD-ROUTE, стратификация групп риска и проверка устойчивости во времени. |
| **Stage 5** | `src/stage_05_external_validation.py` | Внешняя валидация, перенос замороженных порогов, анализ подгрупп и DCA. |

### Веб-приложение (`web_app/`)
* `web_app/app.py` — маршруты и запуск Flask-приложения.
* `web_app/model_service.py` — загрузка моделей, предобработка входных данных и расчёт риска.
* `web_app/smoke_test.py` — автоматическая проверка работоспособности сервиса.
* `web_app/templates/` и `web_app/static/` — пользовательский интерфейс (`index.html`, `models.html`), стили, мультиязычность (`i18n.js`) и графики (`Chart.js`).

> **Примечание:** бинарные файлы обученных моделей (`models/*.joblib`) и временные директории (`outputs/`) исключены из репозитория через `.gitignore`.

### Быстрый старт

```bash
git clone https://github.com/imsanzhar/suzgi-ai-project.git
cd suzgi-ai-project

python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows (PowerShell)
# source .venv/bin/activate  # Linux / macOS

pip install -r web_app/requirements.txt

cd web_app
python app.py
```

Для запуска дымового теста:

```bash
cd web_app
python smoke_test.py
```

*Дисклеймер: проект создан для научно-исследовательских и образовательных целей и не заменяет медицинскую диагностику или консультацию врача.*

---

## About the Project

**Suzgi AI (NephroPredict)** is a research and clinical decision support system (CDSS) designed for preclinical screening of chronic kidney disease (CKD) risk up to 6 months prior to clinical diagnosis.

The repository combines a reproducible 5-stage machine learning pipeline (internal cross-validation on NHANES cohorts and external validation on CKD-ROUTE), explainable AI (SHAP), and a **Flask** web application.

### Key Highlights
* **Leakage Prevention:** strict fold-isolated preprocessing and splitting across training, tuning, and validation stages.
* **Two-Tier Stacking Ensemble:** combines gradient boosting models (`CatBoost`, `XGBoost`, `LightGBM`), `Random Forest`, and a `Logistic Regression L2` meta-learner.
* **Explainable AI (SHAP):** global feature attribution and per-case risk explanations.
* **External Validation & Calibration:** frozen threshold transfer, cohort shift checks, probability calibration, and Decision Curve Analysis (DCA).
* **Kazakh-Language Scientific Assets:** publication-ready charts (`figures_kk/`) and tables (`tables_kk/`) in PNG, SVG, CSV, and XLSX formats.

### ML Pipeline Architecture

| Stage | Script | Core Responsibilities |
| :--- | :--- | :--- |
| **Stage 1** | `src/stage_01_audit_prep.py` | Cohort audit, missingness analysis, feature harmonization, and target definitions (KDIGO / CKD-EPI / ACR). |
| **Stage 2** | `src/stage_02_train_models.py` | Cross-validation and benchmarking of baseline models across ROC-AUC, PR-AUC, Brier Score, and calibration. |
| **Stage 3** | `src/stage_03_ensembles_fe.py` | Feature engineering, ablation studies, stacking ensembles, threshold selection, and SHAP analysis. |
| **Stage 4** | `src/stage_04_ckd_route.py` | CKD-ROUTE cohort audit, risk stratification, and temporal sensitivity checks. |
| **Stage 5** | `src/stage_05_external_validation.py` | External validation, frozen threshold transfer, subgroup analysis, and DCA. |

### Repository Layout

```text
suzgi-ai-project/
├── configs/         # Stage YAML/JSON configs and locked ensemble parameters
├── src/             # Reproducible 5-stage ML pipeline scripts
├── web_app/         # Flask web app, model inference service, templates, and static assets
├── figures_kk/      # Figures and data exports (PNG, SVG, CSV, XLSX)
├── tables_kk/       # Benchmark, SHAP, threshold, and catalog tables (PNG, CSV, XLSX)
├── .python-version  # Target Python version
└── .gitignore       # Excludes heavy model binaries (*.joblib) and outputs/
```

### Quick Start

```bash
git clone https://github.com/imsanzhar/suzgi-ai-project.git
cd suzgi-ai-project

python -m venv .venv
source .venv/bin/activate  # Linux / macOS
# .venv\Scripts\Activate.ps1  # Windows (PowerShell)

pip install -r web_app/requirements.txt

cd web_app
python app.py
```

Run the smoke test:

```bash
cd web_app
python smoke_test.py
```

*Disclaimer: This software is intended strictly for academic research and educational purposes and does not replace professional medical advice or clinical diagnosis.*

---

## Автор / Author

* **Ережепов Санжар (Sanzhar Yerezhepov)** — автор исследования, разработчик ML-пайплайна и веб-платформы Suzgi AI.
* **Научный руководитель / Supervisor:** Караманова Гулнур (учитель информатики / Computer Science teacher).
