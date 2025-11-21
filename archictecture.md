# System Architecture

## Overview

This document describes the comprehensive system architecture for the Renewable Energy Forecasting Framework, encompassing both hydropower generation and solar irradiance prediction components.

## Table of Contents

- [High-Level Architecture](#high-level-architecture)
- [Data Pipeline Architecture](#data-pipeline-architecture)
- [Model Training Pipeline](#model-training-pipeline)
- [Inference Architecture](#inference-architecture)
- [Component Descriptions](#component-descriptions)

---

## High-Level Architecture

The system follows a modular, pipeline-based architecture with clear separation between data processing, model training, and inference components.

```mermaid
graph TB
    subgraph "Data Sources"
        A1[MIMIC-III<br/>Hydropower Data]
        A2[PVGIS-SARAH3<br/>Solar Data]
        A3[Meteorological<br/>Variables]
    end

    subgraph "Data Processing Layer"
        B1[Data Ingestion<br/>Module]
        B2[STL Decomposition<br/>Engine]
        B3[Preprocessing<br/>Pipeline]
        B4[Feature Engineering<br/>Module]
    end

    subgraph "Model Training Layer"
        C1[Dense Neural<br/>Network]
        C2[Conv1D<br/>Network]
        C3[LSTM<br/>Network]
        C4[Ensemble<br/>Constructor]
    end

    subgraph "Inference Layer"
        D1[Model Serving<br/>API]
        D2[Functional<br/>Composition]
        D3[Prediction<br/>Aggregator]
    end

    subgraph "Storage Layer"
        E1[(Training<br/>Data Store)]
        E2[(Model<br/>Registry)]
        E3[(Prediction<br/>Cache)]
    end

    subgraph "Application Layer"
        F1[REST API<br/>Endpoints]
        F2[Monitoring<br/>Dashboard]
        F3[Evaluation<br/>Framework]
    end

    A1 & A2 & A3 --> B1
    B1 --> B2 & B3
    B2 & B3 --> B4
    B4 --> E1

    E1 --> C1 & C2 & C3
    C1 & C2 & C3 --> C4
    C4 --> E2

    E2 --> D1
    D1 --> D2
    D2 --> D3
    D3 --> E3

    E3 --> F1
    F1 --> F2
    F2 --> F3

    style A1 fill:#e1f5ff
    style A2 fill:#e1f5ff
    style A3 fill:#e1f5ff
    style E1 fill:#fff4e1
    style E2 fill:#fff4e1
    style E3 fill:#fff4e1
    style F1 fill:#e8f5e9
    style F2 fill:#e8f5e9
    style F3 fill:#e8f5e9
```

---

## Data Pipeline Architecture

The data pipeline implements a multi-stage processing workflow with specialized handling for hydropower and solar data.

```mermaid
graph LR
    subgraph "Hydropower Pipeline"
        H1[Raw Power<br/>Generation Data]
        H2[Temporal<br/>Alignment]
        H3[STL<br/>Decomposition]
        H4[Component<br/>Partitioning]
        H5[Functional<br/>Segmentation]
    end

    subgraph "Solar Pipeline"
        S1[Raw Irradiance<br/>Data]
        S2[Nighttime<br/>Masking]
        S3[Multivariate<br/>Decomposition]
        S4[Variable-Specific<br/>Detrending]
        S5[Feature<br/>Normalization]
    end

    subgraph "Common Processing"
        C1[Data<br/>Validation]
        C2[Quality<br/>Assessment]
        C3[Train/Test<br/>Split]
        C4[Feature<br/>Store]
    end

    H1 --> H2 --> H3 --> H4 --> H5 --> C1
    S1 --> S2 --> S3 --> S4 --> S5 --> C1
    C1 --> C2 --> C3 --> C4

    style H1 fill:#e3f2fd
    style H2 fill:#e3f2fd
    style H3 fill:#e3f2fd
    style H4 fill:#e3f2fd
    style H5 fill:#e3f2fd
    style S1 fill:#fff8e1
    style S2 fill:#fff8e1
    style S3 fill:#fff8e1
    style S4 fill:#fff8e1
    style S5 fill:#fff8e1
    style C4 fill:#f3e5f5
```

---

## Model Training Pipeline

The training pipeline employs ensemble methodology with functional programming principles for optimal component-specific modeling.

```mermaid
graph TB
    subgraph "Data Preparation"
        A[Feature Store]
        B[Component<br/>Separation]
    end

    subgraph "Seasonal Component Training"
        C1[Dense NN<br/>Training]
        C2[Conv1D<br/>Training]
        C3[LSTM<br/>Training]
        C4[Model<br/>Selection]
    end

    subgraph "Trend Component Training"
        D1[Dense NN<br/>Training]
        D2[Conv1D<br/>Training]
        D3[LSTM<br/>Training]
        D4[Model<br/>Selection]
    end

    subgraph "Remainder Component Training"
        E1[Dense NN<br/>Training]
        E2[Conv1D<br/>Training]
        E3[LSTM<br/>Training]
        E4[Model<br/>Selection]
    end

    subgraph "Ensemble Construction"
        F1[Functional<br/>Composition]
        F2[Component<br/>Integration]
        F3[Performance<br/>Evaluation]
        F4[Model<br/>Registration]
    end

    A --> B
    B -->|Seasonal| C1 & C2 & C3
    B -->|Trend| D1 & D2 & D3
    B -->|Remainder| E1 & E2 & E3

    C1 & C2 & C3 --> C4
    D1 & D2 & D3 --> D4
    E1 & E2 & E3 --> E4

    C4 & D4 & E4 --> F1
    F1 --> F2 --> F3 --> F4

    style A fill:#e8eaf6
    style F4 fill:#c8e6c9
```

---

## Inference Architecture

The inference system implements functional programming composition for optimal prediction generation and aggregation.

```mermaid
graph LR
    subgraph "Input Processing"
        A[Incoming<br/>Request]
        B[Input<br/>Validation]
        C[Feature<br/>Extraction]
    end

    subgraph "Component Prediction"
        D1[Seasonal<br/>Predictor]
        D2[Trend<br/>Predictor]
        D3[Remainder<br/>Predictor]
    end

    subgraph "Ensemble Prediction"
        E1[Functional<br/>Composer]
        E2[Component<br/>Aggregator]
        E3[Confidence<br/>Estimator]
    end

    subgraph "Output Processing"
        F1[Result<br/>Formatting]
        F2[Caching<br/>Layer]
        F3[Response<br/>Delivery]
    end

    A --> B --> C
    C --> D1 & D2 & D3
    D1 & D2 & D3 --> E1
    E1 --> E2 --> E3
    E3 --> F1 --> F2 --> F3

    style A fill:#e1bee7
    style F3 fill:#c5e1a5
```

---

## Component Descriptions

### 1. Data Processing Components

#### STL Decomposition Engine

- **Purpose**: Separates time series into trend, seasonal, and remainder components
- **Technology**: Statsmodels STL implementation with Loess smoothing
- **Input**: Raw time series data (hourly observations)
- **Output**: Three decomposed component series
- **Key Parameters**:
  - Seasonal period: 24 hours (diurnal cycle)
  - Seasonal smoothing: 7 (weekly patterns)
  - Trend smoothing: Adaptive based on data length

#### Preprocessing Pipeline (Solar)

- **Purpose**: Addresses nighttime zero values and normalizes multivariate inputs
- **Techniques**:
  - Nighttime masking: Binary mask for zero-irradiance periods
  - Variable-specific detrending: STL for irradiance, differencing for meteorological
  - Min-Max normalization: Scale to [0, 1] range
- **Input**: Raw solar and meteorological data
- **Output**: Processed, normalized feature matrix

### 2. Model Training Components

#### Base Model Architectures

**Dense Neural Network**

```python
Architecture:
- Input Layer: Variable dimension based on window size
- Hidden Layer 1: 128 neurons, ReLU activation
- Hidden Layer 2: 64 neurons, ReLU activation
- Hidden Layer 3: 32 neurons, ReLU activation
- Output Layer: Prediction horizon dimension
Optimizer: Adam (lr=0.001)
Loss: Mean Squared Error
```

**Conv1D Network**

```python
Architecture:
- Conv1D Layer 1: 64 filters, kernel=3, ReLU
- Conv1D Layer 2: 32 filters, kernel=3, ReLU
- GlobalMaxPooling1D
- Dense Layer: 32 neurons, ReLU
- Output Layer: Prediction horizon dimension
Optimizer: Adam (lr=0.001)
Loss: Mean Squared Error
```

**LSTM Network**

```python
Architecture:
- LSTM Layer 1: 64 units, return_sequences=True
- LSTM Layer 2: 32 units
- Dense Layer: 32 neurons, ReLU
- Output Layer: Prediction horizon dimension
Optimizer: Adam (lr=0.001)
Loss: Mean Squared Error
```

#### Ensemble Constructor

- **Purpose**: Combines component-specific predictions using functional composition
- **Strategy**: Optimal model selection per component and time period
- **Configurations**:
  - Seasonal-Random: Best for hydropower (NSE: 0.892)
  - Seasonal-Trend: Alternative configuration
  - Full ensemble: All three components
- **Output**: Unified ensemble model with metadata

### 3. Inference Components

#### Model Serving API

- **Technology**: REST API (Flask/FastAPI framework)
- **Endpoints**:
  - `/predict/hydropower`: Single prediction
  - `/predict/solar`: Single prediction
  - `/batch/hydropower`: Batch predictions
  - `/batch/solar`: Batch predictions
  - `/health`: System health check
- **Authentication**: API key-based
- **Rate Limiting**: 100 requests/minute per key

#### Functional Composer

- **Purpose**: Applies functional programming principles for component combination
- **Features**:
  - Pure functions for component prediction
  - Immutable data structures
  - Composable prediction pipelines
  - Lazy evaluation for efficiency
- **Benefits**:
  - Reduced complexity
  - Enhanced testability
  - Improved maintainability

### 4. Storage Components

#### Training Data Store

- **Technology**: Parquet files with Apache Arrow
- **Schema**:
  - Timestamp (datetime64)
  - Original values (float64)
  - Decomposed components (float64 arrays)
  - Feature vectors (float64 arrays)
- **Partitioning**: By year and month for efficient querying
- **Compression**: Snappy algorithm

#### Model Registry

- **Technology**: MLflow Model Registry
- **Metadata Tracked**:
  - Model architecture and hyperparameters
  - Training metrics (MAE, RMSE, NSE)
  - Training timestamp and duration
  - Git commit hash for reproducibility
  - Deployment stage (Staging/Research)
- **Versioning**: Semantic versioning (MAJOR.MINOR.PATCH)

#### Prediction Cache

- **Technology**: Redis for low-latency access
- **Structure**:
  - Key: Hash of input features
  - Value: Prediction result with timestamp
  - TTL: 1 hour for real-time data
- **Purpose**: Reduces redundant computation for repeated queries

### 5. Application Components

#### REST API Layer

- **Framework**: FastAPI with async support
- **Features**:
  - OpenAPI documentation (Swagger UI)
  - Request validation with Pydantic
  - Async request handling
  - Error handling and logging
- **Deployment Design**: Architecture designed for Docker containers with Kubernetes orchestration (future work)

#### Monitoring Dashboard

- **Technology**: Streamlit for interactive visualization
- **Features**:
  - Real-time prediction monitoring
  - Model performance metrics
  - Data quality indicators
  - System health status
- **Visualization**:
  - Time series plots with Plotly
  - Performance metric tables
  - Component contribution analysis

#### Evaluation Framework

- **Metrics Computed**:
  - MAE (Mean Absolute Error)
  - RMSE (Root Mean Squared Error)
  - NSE (Nash-Sutcliffe Efficiency)
  - R² (Coefficient of Determination)
- **Reports Generated**:
  - Performance comparison tables
  - Residual analysis plots
  - Forecast horizon analysis
  - Component contribution breakdown

---

## Technology Stack

### Core Technologies

- **Programming Language**: Python 3.11
- **Deep Learning**: TensorFlow 2.x / Keras
- **Data Processing**: Pandas, NumPy, SciPy
- **Time Series**: Statsmodels (STL decomposition)
- **Visualization**: Matplotlib, Plotly, Seaborn

### Infrastructure

- **Containerization**: Docker
- **Orchestration**: Kubernetes
- **Model Serving**: TensorFlow Serving / FastAPI
- **Model Registry**: MLflow
- **Caching**: Redis
- **Monitoring**: Prometheus + Grafana

### Development Tools

- **Version Control**: Git
- **CI/CD**: GitHub Actions
- **Testing**: pytest, pytest-cov
- **Code Quality**: Black, flake8, mypy
- **Documentation**: Sphinx, MkDocs

---

## Deployment Architecture (Future Work)

```mermaid
graph TB
    subgraph "Proposed Deployment Environment"
        A[Load Balancer<br/>Nginx]

        subgraph "API Tier"
            B1[API Server 1<br/>FastAPI]
            B2[API Server 2<br/>FastAPI]
            B3[API Server N<br/>FastAPI]
        end

        subgraph "Model Serving Tier"
            C1[Model Server 1<br/>TF Serving]
            C2[Model Server 2<br/>TF Serving]
        end

        subgraph "Data Tier"
            D1[(PostgreSQL<br/>Metadata)]
            D2[(Redis<br/>Cache)]
            D3[S3/Object Store<br/>Models & Data]
        end

        subgraph "Monitoring Tier"
            E1[Prometheus<br/>Metrics]
            E2[Grafana<br/>Dashboards]
            E3[ELK Stack<br/>Logs]
        end
    end

    A --> B1 & B2 & B3
    B1 & B2 & B3 --> C1 & C2
    B1 & B2 & B3 --> D1 & D2
    C1 & C2 --> D3

    B1 & B2 & B3 -.-> E1
    C1 & C2 -.-> E1
    E1 --> E2
    B1 & B2 & B3 -.-> E3

    style A fill:#ffccbc
    style D1 fill:#fff9c4
    style D2 fill:#fff9c4
    style D3 fill:#fff9c4
    style E1 fill:#b2dfdb
    style E2 fill:#b2dfdb
    style E3 fill:#b2dfdb
```

---

## Security Architecture

### Authentication & Authorization

- **API Keys**: For service-to-service communication
- **JWT Tokens**: For user authentication
- **RBAC**: Role-based access control for different user types

### Data Protection

- **Encryption at Rest**: AES-256 for stored data
- **Encryption in Transit**: TLS 1.3 for all network communication
- **Input Validation**: Strict validation to prevent injection attacks
- **Rate Limiting**: Prevent abuse and DDoS attacks

### Compliance

- **Data Privacy**: GDPR-compliant data handling
- **Audit Logging**: Comprehensive logging of all access and modifications
- **Model Governance**: Version control and approval workflows for model management

---

## Scalability Considerations

### Horizontal Scaling

- **Stateless API Servers**: Can scale independently
- **Load Balancing**: Distribute traffic across multiple instances
- **Container Orchestration**: Kubernetes auto-scaling based on CPU/memory

### Vertical Scaling

- **GPU Acceleration**: For model training and inference
- **Memory Optimization**: Efficient data structures and caching
- **Batch Processing**: For bulk prediction requests

### Performance Optimization

- **Model Quantization**: Reduce model size without significant accuracy loss
- **Caching Strategy**: Multi-level caching (Redis + CDN)
- **Async Processing**: Non-blocking I/O for high throughput

---

## Disaster Recovery

### Backup Strategy

- **Database Backups**: Daily automated backups with 30-day retention
- **Model Versioning**: All models stored in version-controlled registry
- **Data Replication**: Multi-region replication for critical data

### Failover Mechanisms

- **Active-Active**: Multiple regions serving traffic simultaneously
- **Health Checks**: Automated detection and routing around failed instances
- **Circuit Breakers**: Prevent cascade failures

### Recovery Procedures

- **RTO (Recovery Time Objective)**: < 1 hour
- **RPO (Recovery Point Objective)**: < 15 minutes
- **Documented Runbooks**: Step-by-step recovery procedures

---

## Future Enhancements

### Planned Features

1. **Probabilistic Forecasting**: Uncertainty quantification for predictions
2. **Transfer Learning**: Adapt models across different geographical regions
3. **Real-Time Streaming**: Apache Kafka for real-time data ingestion
4. **Explainable AI**: SHAP values and feature importance visualization
5. **Multi-Model Serving**: A/B testing framework for model comparison

### Research Directions

1. **Attention Mechanisms**: Transformer architectures for time series
2. **Hybrid Modeling**: Combine physics-based and data-driven approaches
3. **Multi-Task Learning**: Joint prediction of multiple related variables
4. **Continual Learning**: Online model updates with streaming data

---

## References

This architecture is designed to support the methodologies described in:

**"Enhancing Renewable Energy Forecasting: A Hybrid Deep Learning Approach for Hydropower and Photovoltaic Systems"**

Key architectural principles derived from:

- STL decomposition methodology (Cleveland et al., 1990)
- Functional programming for ML pipelines (Meijer & Szyperski, 2009)
- Ensemble learning best practices (Dietterich, 2000)
- Production ML system design (Sculley et al., 2015)

---

**Document Version**: 1.0.0  
**Last Updated**: November 2025  
**Maintained By**: Ateya Terence  
**Contact**: tateya@uco.edu
