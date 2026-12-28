# MuleGuard 360

## Project Title

Real-Time Financial Crime Intelligence and Mule Account Detection Platform

## 1. Problem Statement

Financial institutions process large volumes of digital transactions every day.
Some accounts may be used to receive, transfer, or distribute funds associated
with suspicious financial activities.

Traditional rule-based monitoring systems may struggle to identify complex
transaction patterns, unusual customer behaviour, and relationships between
multiple accounts.

MuleGuard 360 aims to build a data-driven platform that processes transaction
events, identifies suspicious behaviour, assigns risk scores, and discovers
potentially connected suspicious account networks.

## 2. Project Objectives

1. Ingest financial transaction data from historical and streaming sources.
2. Validate, clean, and transform transaction records.
3. Build scalable batch and streaming data pipelines.
4. Engineer behavioural and transaction-based features.
5. Train machine learning models to identify potentially suspicious activity.
6. Discover suspicious account relationships using graph analytics.
7. Generate explainable risk scores and investigation alerts.
8. Provide an investigator dashboard to review alerts and supporting evidence.

## 3. Proposed Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Streaming | Apache Kafka |
| Processing | Apache Spark / PySpark |
| Data lake | Parquet + MinIO |
| Database | PostgreSQL |
| Machine Learning | Scikit-learn, XGBoost |
| Graph analytics | NetworkX |
| Explainability | SHAP |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Containerization | Docker |
| Version control | Git and GitHub |

## 4. Expected Output

The platform should provide:

- Transaction risk scores.
- Suspicious transaction alerts.
- Account-level risk indicators.
- Connected account network visualizations.
- Reasons explaining why an alert was generated.
- An investigation dashboard.

## 5. Important Limitation

Public fraud datasets do not necessarily contain verified mule-account labels.
Where synthetic mule networks or labels are generated, they will be clearly
identified as simulated data.

A risk score is an investigative signal, not proof that a person or account
has committed financial crime.
