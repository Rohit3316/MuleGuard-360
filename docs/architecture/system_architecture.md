# MuleGuard 360 — System Architecture

## High-Level Data Flow

1. Data Sources
   - Public historical transaction datasets
   - Synthetic transaction generator

2. Ingestion
   - Python ingestion scripts
   - Kafka transaction topic

3. Processing
   - PySpark batch processing
   - PySpark streaming processing
   - Data validation and deduplication
   - Feature engineering

4. Storage
   - Bronze: raw transaction records
   - Silver: cleaned and validated records
   - Gold: analytical features and aggregates
   - PostgreSQL: operational records and alerts
   - MinIO: object storage for Parquet data

5. Intelligence
   - Machine learning risk scoring
   - Anomaly detection
   - Graph-based account relationship analysis
   - Model explainability

6. Application
   - FastAPI backend
   - Streamlit investigation dashboard

7. Deployment
   - Docker
   - Docker Compose
