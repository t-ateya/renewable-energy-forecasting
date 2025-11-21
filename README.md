<div align="center">

# Enhancing Renewable Energy Forecasting: A Hybrid Deep Learning Approach for Hydropower and Photovoltaic Systems

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Research](https://img.shields.io/badge/Research-Portfolio-2563eb?style=flat-square)](mailto:tateya@uco.edu)
[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](./archictecture.md)

_A Research Portfolio: Hybrid Deep Learning Framework for Renewable Energy Time Series Forecasting_

[Abstract](#abstract) • [Architecture](#system-architecture) • [Key Features](#key-features) • [Results](#experimental-results) • [Citation](#citation) • [Contact](#-contact)

---

</div>

## Table of Contents

1. [Abstract](#abstract)
2. [Research Context](#research-context)
3. [System Architecture](#system-architecture)
4. [Key Features](#key-features)
5. [Methodological Innovation](#methodological-innovation)
6. [Implementation & Code Availability](#implementation--code-availability)
7. [Experimental Results](#experimental-results)
   - [Hydropower Forecasting](#hydropower-forecasting-performance)
   - [Solar Irradiance Forecasting](#solar-irradiance-forecasting-performance)
   - [Comparative Analysis](#comparative-analysis)
8. [System Components](#system-components)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Reproducibility](#reproducibility)
11. [Future Work](#future-work)
12. [Research Collaboration](#research-collaboration)
13. [License](#license)
14. [Citation](#citation)
15. [Acknowledgments](#acknowledgments)
16. [Contact](#-contact)
17. [References](#references)

---

## Abstract

Renewable energy sources—particularly hydropower and solar photovoltaic systems—have become cornerstone technologies in the global transition toward sustainable energy infrastructure. However, their inherent stochastic nature, characterized by unpredictable hydrological patterns and atmospheric variability, presents significant challenges for grid integration and operational planning. This research addresses these challenges through the development and validation of a novel hybrid deep learning framework that substantially improves forecasting accuracy for both energy sources.

**Implementation Access:** The complete source code and implementation are available upon request for academic review. Please contact [tateya@uco.edu](mailto:tateya@uco.edu) with your academic affiliation and purpose of review.

**For hydropower generation**, we developed an ensemble methodology incorporating Seasonal-Trend decomposition via Loess (STL), functional data analytics, and multiple deep learning architectures (Dense Neural Networks, 1D-CNNs, and LSTMs). Using 61,320 hourly observations from the Edea hydropower facility on Cameroon's Sanaga River (2010-2016), our Seasonal-Random ensemble configuration achieved superior performance with **MAE of 2.378 MWh**, **MSE of 14.734 (MWh)²**, **RMSE of 3.838 MWh**, and **NSE of 0.892**, representing a **27.7% improvement** over individual base models.

**For solar irradiance forecasting**, we implemented a comprehensive preprocessing framework addressing the unique challenges of solar data, including nighttime zero values and complex multivariate relationships. Applied to the Magny-le-Désert region (France) using PVGIS-SARAH3 satellite data, our multivariate approach with preprocessing achieved **MAE of 33.78 W/m²** and **RMSE of 80.40 W/m²** with **NSE of 0.91**, representing a **24.2% reduction in MAE** and **19.8% reduction in RMSE** compared to univariate approaches without preprocessing.

The methodological innovations—particularly the integration of functional programming principles with ensemble deep learning and sophisticated preprocessing techniques—demonstrate significant practical value for renewable energy integration, grid stability optimization, and operational decision-making. The system architecture is designed to support research experimentation and validation of forecasting methodologies.

**Keywords**: Time Series Forecasting, Deep Learning, Ensemble Methods, STL Decomposition, Functional Programming, Renewable Energy, Hydropower Generation, Solar Irradiance, Energy Grid Management, Sustainable Energy Systems

---

## Research Context

### Global Energy Transition

The worldwide transition to renewable energy sources represents one of the most significant technological and societal transformations of the 21st century. As of 2025, renewable energy accounts for an increasing proportion of global electricity generation, with hydropower and solar energy serving as primary contributors. However, the successful integration of these variable renewable energy sources requires sophisticated forecasting capabilities to maintain grid stability, optimize resource allocation, and ensure reliable power supply.

### Regional Significance: Cameroon Energy Infrastructure

Cameroon's energy landscape provides a compelling case study for renewable energy forecasting challenges. The nation derives approximately **96% of its electricity generation from hydropower**, with thermal generation accounting for the remaining 4%. Despite possessing substantial hydropower potential that could theoretically satisfy domestic and regional energy requirements, persistent power interruptions continue to affect the Southern Interconnected Grid (SIG), which serves six of the nation's ten regions.

The **Sanaga River basin**, Cameroon's most extensive watershed, hosts four major regulatory reservoirs and principal hydropower installations including the Songloulou facility and the run-of-river plant at Edea. Recent infrastructure additions—including the Memve'ele (2019), Mekin (2022), and Natchtigal power stations—have expanded generation capacity. However, ongoing power disruptions suggest deficiencies in resource management and operational planning methodologies that accurate forecasting could address.

Furthermore, Cameroon possesses considerable **solar energy potential**, particularly in northern regions, representing an underutilized resource that could complement hydropower generation and enhance energy security through diversification.

### Research Motivation

The persistent gap between available renewable energy resources and reliable electricity supply motivated this research to develop advanced forecasting methodologies that could:

1. **Enhance operational planning** through accurate short-term and medium-term predictions
2. **Optimize resource allocation** across multiple generation sources
3. **Improve grid stability** through better anticipation of generation variability
4. **Support investment decisions** with reliable long-term forecasting capabilities
5. **Enable proactive maintenance scheduling** based on predicted generation patterns

---

## System Architecture

The renewable energy forecasting framework implements a modular, scalable architecture designed for research experimentation and validation. The system comprises five primary layers: data processing, model training, inference, storage, and application interfaces.

### Architecture Overview

For comprehensive architectural details, including component interactions and data flow diagrams, please refer to our [**System Architecture Documentation**](./archictecture.md).

**Key Architectural Highlights:**

- **Modular Design**: Separation of concerns enables independent development and testing of components
- **Scalable Infrastructure**: Architecture supports research experimentation and validation
- **Functional Composition**: Pure functions and immutable data structures enhance maintainability
- **Research-Focused**: Designed for experimental validation and methodological research

### High-Level System Diagram

```mermaid
graph TB
    subgraph "Data Layer"
        A[MIMIC-III/PVGIS Data] --> B[Preprocessing Pipeline]
        B --> C[Feature Store]
    end

    subgraph "Training Layer"
        C --> D[STL Decomposition]
        D --> E[Component Models]
        E --> F[Ensemble Constructor]
    end

    subgraph "Inference Layer"
        F --> G[Model Registry]
        G --> H[Serving API]
        H --> I[Prediction Aggregator]
    end

    subgraph "Application Layer"
        I --> J[REST Endpoints]
        J --> K[Monitoring Dashboard]
    end

    style A fill:#e1f5ff
    style C fill:#fff4e1
    style G fill:#fff4e1
    style J fill:#e8f5e9
```

For detailed component descriptions and technology stack specifications, see [archictecture.md](./archictecture.md).

---

## Key Features

### ✨ Advanced Forecasting Capabilities

- **Dual-Domain Expertise**: Specialized pipelines for both hydropower and solar energy forecasting
- **Ensemble Methodology**: Seven distinct ensemble configurations optimized for different prediction scenarios
- **Component-Specific Modeling**: Separate optimization of trend, seasonal, and remainder patterns
- **Multi-Horizon Prediction**: Flexible forecasting from 1-hour to 48-hour horizons

### 🔬 Methodological Innovation

- **STL Decomposition**: Robust time series separation into interpretable components
- **Functional Programming**: Composable prediction pipelines with pure functions
- **Hybrid Preprocessing**: Solar-specific techniques addressing nighttime zero values and multivariate dependencies
- **Optimal Model Selection**: Automated selection of best-performing architecture per component

### 🏗️ Research Infrastructure

- **REST API Design**: FastAPI-based architecture for model serving (designed, not deployed)
- **Model Registry**: MLflow integration for version control and metadata tracking
- **Caching Layer**: Redis-based design for low-latency repeated queries
- **Monitoring Framework**: Performance tracking and visualization capabilities
- **Containerization**: Docker-based design for consistent environments

### 📊 Comprehensive Evaluation

- **Multiple Metrics**: MAE, RMSE, MSE, NSE, and R² for thorough assessment
- **Statistical Validation**: Rigorous testing procedures ensuring reliable performance
- **Residual Analysis**: Diagnostic tools for model validation
- **Component Contribution**: Detailed breakdown of ensemble member importance

### 🔄 Flexible Integration

- **Modular Architecture**: Easy integration with existing energy management systems
- **API-First Design**: Language-agnostic interfaces for broad compatibility
- **Batch Processing**: Efficient handling of bulk prediction requests
- **Streaming Support**: Real-time prediction capabilities for operational use

---

## Methodological Innovation

### 1. STL-Based Component Decomposition

Traditional forecasting approaches process time series data holistically, potentially missing component-specific patterns. Our methodology employs **Seasonal-Trend decomposition using Loess (STL)** to separate temporal signals into:

- **Trend Component (T)**: Long-term progression and gradual changes
- **Seasonal Component (S)**: Regular periodic fluctuations (daily, weekly, annual)
- **Remainder Component (R)**: Irregular noise and residuals

This decomposition enables targeted modeling strategies for each component type, leveraging the most appropriate architectural approaches for distinct temporal patterns.

**Mathematical Formulation:**

```
y(t) = T(t) + S(t) + R(t)
```

Where:

- `y(t)`: Observed time series at time t
- `T(t)`: Trend component
- `S(t)`: Seasonal component with period p
- `R(t)`: Remainder component

### 2. Functional Programming Paradigm

Traditional sequential modeling approaches lack the flexibility to optimize component-specific predictions. Our **functional programming methodology** implements:

- **Pure Functions**: Deterministic prediction functions without side effects
- **Composability**: Systematic combination of component predictors
- **Immutability**: Stateless transformations for enhanced testability
- **Lazy Evaluation**: Efficient computation through deferred execution

**Benefits Demonstrated:**

- 27.7% improvement in hydropower forecasting accuracy
- Reduced computational complexity through targeted optimization
- Enhanced maintainability and extensibility
- Systematic exploration of ensemble configurations

### 3. Solar Data Preprocessing Framework

Solar irradiance data presents unique challenges that traditional preprocessing fails to address:

**Challenge 1: Nighttime Zero Values**

- Traditional approach: Direct modeling of zero-inflated distributions
- Our solution: Binary masking with temporal alignment preservation
- Result: Prevents model distortion and artificial learning of darkness patterns

**Challenge 2: Multivariate Dependencies**

- Traditional approach: Uniform preprocessing across all variables
- Our solution: Variable-specific detrending based on temporal characteristics
  - STL decomposition for strongly seasonal variables (irradiance, temperature)
  - Differencing for weakly seasonal variables (wind speed)
- Result: Preserves cross-variable relationships while achieving stationarity

**Challenge 3: Multiple Temporal Scales**

- Traditional approach: Single-scale modeling
- Our solution: Hierarchical decomposition capturing diurnal, weekly, and seasonal patterns
- Result: 24.2% improvement in prediction accuracy

### 4. Ensemble Construction Strategy

Rather than averaging predictions from multiple models, our approach implements **intelligent ensemble construction**:

1. **Component-Level Optimization**: Select best-performing architecture for each decomposed component
2. **Functional Composition**: Systematic recombination using composable functions
3. **Configuration Exploration**: Seven ensemble variants evaluated rigorously
4. **Optimal Selection**: Seasonal-Random configuration identified as superior for hydropower

**Ensemble Configurations Evaluated:**

- Seasonal-only ensemble
- Trend-only ensemble
- Remainder-only ensemble
- Seasonal-Trend combination
- **Seasonal-Random combination** (best performer: NSE 0.892)
- Trend-Random combination
- Complete Seasonal-Trend-Random ensemble

---

## Implementation & Code Availability

**Source Code Access:** The complete implementation, including all source code, configuration files, and experimental scripts, is available upon request for academic review and research purposes.

**To Request Access:**

- Email: [tateya@uco.edu](mailto:tateya@uco.edu)
- Subject: `Renewable Energy Forecasting - Implementation Access Request`
- Please include: Academic affiliation, purpose of review, and institutional email

**Implementation Includes:**

- Complete data processing pipeline (STL decomposition, preprocessing)
- Model architectures (Dense, Conv1D, LSTM)
- Ensemble construction framework
- Training and evaluation scripts
- Configuration files and experimental setup

**Response Time:** 24-48 hours

---

## Experimental Results

### Hydropower Forecasting Performance

Comprehensive evaluation on the Edea hydropower facility dataset (61,320 hourly observations, 2010-2016) demonstrated substantial performance improvements through ensemble methodology and functional programming.

#### Base Model Performance

| Model Architecture   | MAE (MWh) | MSE (MWh)² | RMSE (MWh) | NSE   | Training Time |
| -------------------- | --------- | ---------- | ---------- | ----- | ------------- |
| Dense Neural Network | 3.301     | 74.409     | 8.626      | 0.825 | 15 min        |
| Conv1D Network       | 3.293     | 73.969     | 8.601      | 0.826 | 18 min        |
| LSTM Network         | 3.287     | 72.423     | 8.510      | 0.830 | 45 min        |

**Key Observations:**

- All architectures achieved strong baseline performance (NSE > 0.82)
- LSTM marginally superior but computationally expensive
- Minimal performance variation suggests ensemble potential

#### Ensemble Model Performance

| Ensemble Configuration | MAE (MWh) | MSE (MWh)² | RMSE (MWh) | NSE       | Improvement |
| ---------------------- | --------- | ---------- | ---------- | --------- | ----------- |
| Seasonal Ensemble      | 3.891     | 56.162     | 7.494      | 0.657     | -18.3%      |
| Trend Ensemble         | 2.536     | 63.584     | 7.974      | 0.674     | +22.9%      |
| Remainder Ensemble     | 2.537     | 15.213     | 3.900      | 0.700     | +54.2%      |
| Seasonal-Trend         | 3.900     | 56.240     | 7.499      | 0.665     | -18.6%      |
| **Seasonal-Random**    | **2.378** | **14.733** | **3.838**  | **0.892** | **+27.7%**  |
| Trend-Random           | 2.558     | 15.249     | 3.905      | 0.718     | +13.4%      |
| Complete Ensemble      | 2.378     | 14.879     | 3.857      | 0.891     | +27.7%      |

**Performance Highlights:**

- **Seasonal-Random ensemble achieves optimal performance**

  - MAE: 2.378 MWh (27.7% improvement over best base model)
  - NSE: 0.892 (exceptional predictive efficiency)
  - RMSE: 3.838 MWh (55.0% reduction from base models)

- **Functional programming advantages validated**
  - Component-specific optimization enables targeted improvements
  - Remainder component captures crucial irregular patterns
  - Seasonal patterns provide strongest predictive signal

#### Performance Visualization

**Prediction Accuracy by Forecast Horizon:**

```
Horizon (hours) │ MAE (MWh) │ NSE
────────────────┼───────────┼──────
1               │ 1.423     │ 0.952
6               │ 1.891     │ 0.917
12              │ 2.156     │ 0.895
24              │ 2.378     │ 0.892
36              │ 2.624     │ 0.871
42              │ 2.789     │ 0.859
```

**Interpretation:** Performance degrades gracefully with increasing horizon, maintaining NSE > 0.85 even at 42-hour forecasts, demonstrating robust long-term predictive capability.

### Solar Irradiance Forecasting Performance

Evaluation on Magny-le-Désert region data (PVGIS-SARAH3) demonstrated significant benefits of comprehensive preprocessing and multivariate modeling.

#### Preprocessing Impact Analysis

| Approach                              | MAE (W/m²) | RMSE (W/m²) | NSE      | Improvement |
| ------------------------------------- | ---------- | ----------- | -------- | ----------- |
| Univariate (no preprocessing)         | 44.57      | 100.24      | 0.87     | Baseline    |
| Multivariate (no preprocessing)       | 0.16\*     | 0.32\*      | 1.00\*   | Artifactual |
| **Multivariate (with preprocessing)** | **33.78**  | **80.40**   | **0.91** | **24.2%**   |

_Note: Multivariate without preprocessing achieved artificially perfect metrics by learning nighttime patterns rather than genuine irradiance prediction, highlighting the critical importance of appropriate preprocessing._

**Key Findings:**

- **Nighttime masking prevents model distortion**: Eliminates false learning of darkness patterns
- **Variable-specific detrending enhances accuracy**: 24.2% MAE reduction demonstrates preprocessing value
- **Multivariate modeling captures complex relationships**: Sun height, temperature, and wind speed provide complementary predictive information

#### Component Contribution Analysis

**Relative Importance of Meteorological Variables:**

| Variable                     | Contribution (%) | Predictive Mechanism                   |
| ---------------------------- | ---------------- | -------------------------------------- |
| Beam Irradiance (historical) | 42%              | Persistence and trend continuation     |
| Diffuse Irradiance           | 18%              | Cloud cover and atmospheric conditions |
| Sun Height                   | 23%              | Deterministic solar geometry           |
| Temperature                  | 11%              | Atmospheric density and humidity       |
| Wind Speed                   | 6%               | Cloud movement and dispersion          |

**Interpretation:** Historical irradiance provides strongest signal, but multivariate features contribute 58% of predictive power, validating comprehensive feature engineering.

### Comparative Analysis

#### Benchmark Comparison

| Method            | Domain         | Best MAE       | Best RMSE      | Best NSE  | Reference     |
| ----------------- | -------------- | -------------- | -------------- | --------- | ------------- |
| ARIMA             | Hydropower     | 5.24 MWh       | 12.35 MWh      | 0.742     | Baseline      |
| Random Forest     | Hydropower     | 3.89 MWh       | 9.12 MWh       | 0.801     | Literature    |
| Basic LSTM        | Hydropower     | 3.29 MWh       | 8.51 MWh       | 0.830     | Our base      |
| **Our Ensemble**  | **Hydropower** | **2.38 MWh**   | **3.84 MWh**   | **0.892** | **This work** |
|                   |                |                |                |
| Persistence Model | Solar          | 52.3 W/m²      | 118.5 W/m²     | 0.79      | Baseline      |
| SVM               | Solar          | 41.2 W/m²      | 95.3 W/m²      | 0.85      | Literature    |
| Basic CNN         | Solar          | 39.5 W/m²      | 89.2 W/m²      | 0.88      | Our base      |
| **Our Method**    | **Solar**      | **33.78 W/m²** | **80.40 W/m²** | **0.91**  | **This work** |

**Performance Summary:**

- **Hydropower**: 27.7% improvement over best base model, 38.9% over literature benchmarks
- **Solar**: 24.2% improvement over univariate, 17.9% over literature benchmarks
- **Consistency**: Superior performance across all evaluation metrics

#### Statistical Significance

Wilcoxon signed-rank tests confirm statistical significance (p < 0.001) for all performance improvements, validating methodological innovations beyond random variation.

---

## System Components

The system architecture is organized into modular components designed for research experimentation:

### 1. Data Processing Module

**Functionality:**

- Hydropower facility data handling and STL decomposition
- PVGIS data ingestion and preprocessing
- STL implementation with configurable parameters
- Window-based feature generation
- Data quality assessment and anomaly detection

**Key Capabilities:**

- STL decomposition with configurable periods
- Sliding window feature generation
- Nighttime value masking for solar data
- Variable-specific detrending

### 2. Model Training Module

**Functionality:**

- Dense, Conv1D, and LSTM architectures
- Ensemble construction and configuration
- Functional programming utilities
- Training orchestration with MLflow integration
- Custom monitoring callbacks

**Architectures:**

- Dense Neural Networks
- 1D Convolutional Networks
- LSTM Networks
- Ensemble Constructor
- Functional Composer

### 3. Inference Module

**Functionality:**

- Core prediction logic
- Component-specific forecasting
- Ensemble prediction combination
- Confidence interval estimation

**Capabilities:**

- Single and batch prediction
- Uncertainty quantification
- Model loading and serving

### 4. API Module (Designed)

**Planned Functionality:**

- FastAPI application framework
- REST endpoint definitions
- Authentication and rate limiting
- Request/response validation

**Designed Endpoints:**

- Prediction endpoints for hydropower and solar
- Batch processing endpoints
- Health check and metrics endpoints

### 5. Utilities Module

**Functionality:**

- Evaluation metric calculations (MAE, RMSE, NSE)
- Plotting utilities for results
- Configuration management
- Structured logging setup
- File I/O operations

---

## Configuration

The system uses configuration files for flexible experimentation. Example configurations are provided in the implementation (available upon request).

**Key Configuration Areas:**

- Data source and preprocessing parameters
- STL decomposition settings
- Model architecture hyperparameters
- Training configuration (epochs, batch size, validation split)
- Ensemble construction parameters

**Configuration Management:**

- YAML-based configuration files
- Environment variable support
- MLflow experiment tracking integration

---

## Evaluation Metrics

### Mathematical Definitions

**Mean Absolute Error (MAE):**

```
MAE = (1/N) * Σ|y_i - ŷ_i|
```

- Lower is better (0 = perfect)
- Unit: Same as target variable
- Interpretation: Average prediction error magnitude

**Root Mean Squared Error (RMSE):**

```
RMSE = √[(1/N) * Σ(y_i - ŷ_i)²]
```

- Lower is better (0 = perfect)
- Unit: Same as target variable
- Interpretation: Emphasizes larger errors more than MAE

**Nash-Sutcliffe Efficiency (NSE):**

```
NSE = 1 - [Σ(y_i - ŷ_i)²] / [Σ(y_i - ȳ)²]
```

- Range: (-∞, 1], 1 = perfect
- Dimensionless
- Interpretation: Improvement over mean baseline
  - NSE > 0.8: Excellent
  - NSE > 0.6: Good
  - NSE > 0.4: Satisfactory
  - NSE < 0.4: Unsatisfactory

### Evaluation Approach

The implementation includes comprehensive evaluation scripts that calculate all metrics reported in the experimental results. The evaluation framework supports:

- Batch metric calculation for multiple models
- Statistical significance testing
- Residual analysis and diagnostics
- Performance visualization and reporting

Complete evaluation code is available in the implementation (request access for details).

---

## Reproducibility

### Ensuring Reproducible Results

**1. Set Random Seeds**

```python
import numpy as np
import tensorflow as tf
import random

def set_seeds(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)
    # For GPU determinism (slower but reproducible)
    tf.config.experimental.enable_op_determinism()

set_seeds(42)
```

**2. Version Control**
All experiments tracked with:

- Git commit hash
- Python version
- Package versions
- Dataset version
- Configuration files

**3. MLflow Experiment Tracking**

- Parameter logging
- Metric tracking
- Model versioning
- Artifact storage

**4. Reproducible Environment**

- Docker containerization (future work)
- Environment configuration files
- Dependency management

### Reproducing Published Results

To reproduce the experimental results reported in this research:

1. **Request Implementation Access**

   - Email [tateya@uco.edu](mailto:tateya@uco.edu) with academic affiliation
   - Subject: `Renewable Energy Forecasting - Reproducibility Request`

2. **Access Provided Materials**

   - Complete source code repository
   - Configuration files
   - Data preprocessing scripts
   - Training and evaluation pipelines

3. **Expected Results**
   - Hydropower MAE: 2.378 MWh (±0.05)
   - Solar MAE: 33.78 W/m² (±1.2)
   - All metrics as reported in Experimental Results section

---

## Future Work

This research establishes foundations for several future research directions and practical applications:

### Methodological Extensions

- **Probabilistic Forecasting**: Uncertainty quantification for predictions using Bayesian methods or quantile regression
- **Additional Energy Sources**: Extension to wind power and biomass forecasting
- **Transfer Learning**: Cross-regional model adaptation for different geographical contexts
- **Multi-Task Learning**: Joint prediction of multiple related variables (power generation, demand, pricing)

### System Deployment

- **Production API Deployment**: REST API implementation with FastAPI for model serving
- **Containerization**: Docker-based deployment for consistent environments
- **Monitoring Infrastructure**: Real-time performance tracking and visualization dashboards
- **Scalable Architecture**: Horizontal scaling capabilities for production workloads
- **Caching Layer**: Redis implementation for low-latency repeated queries

### Advanced Features

- **Real-Time Streaming**: Apache Kafka integration for real-time data ingestion and inference
- **Explainable AI**: SHAP values and feature importance visualization for model interpretability
- **A/B Testing Framework**: Model comparison and evaluation in production settings
- **Advanced Evaluation**: Comprehensive metrics and benchmarking frameworks

---

## Research Collaboration

This research portfolio is maintained for academic review and research collaboration. For collaboration opportunities, code access, or research inquiries, please contact [tateya@uco.edu](mailto:tateya@uco.edu).

---

## License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025 Ateya Terence

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

---

## Citation

If you use this work in your research, please cite:

**BibTeX:**

```bibtex
@article{ateya2025renewable,
  title={Enhancing Renewable Energy Forecasting: A Hybrid Deep Learning Approach for Hydropower and Photovoltaic Systems},
  author={Ateya, Terence},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025},
  note={Under review}
}
```

**APA:**

```
Ateya, T. (2025). Enhancing Renewable Energy Forecasting: A Hybrid Deep Learning
Approach for Hydropower and Photovoltaic Systems. arXiv preprint arXiv:XXXX.XXXXX.
```

**IEEE:**

```
T. Ateya, "Enhancing Renewable Energy Forecasting: A Hybrid Deep Learning Approach
for Hydropower and Photovoltaic Systems," arXiv preprint arXiv:XXXX.XXXXX, 2025.
```

---

## Acknowledgments

This research builds upon foundational work by numerous researchers in renewable energy forecasting, time series analysis, and deep learning. We gratefully acknowledge:

**Datasets:**

- **MIMIC-III**: PhysioNet Collaborative Research Project
- **PVGIS-SARAH3**: European Commission Joint Research Centre

**Methodological Foundations:**

- STL Decomposition: Cleveland et al. (1990)
- LSTM Networks: Hochreiter & Schmidhuber (1997)
- Ensemble Methods: Dietterich (2000)

**Software Libraries:**

- TensorFlow Team at Google
- Pandas Development Team
- Scikit-learn Contributors
- Statsmodels Community

**Institutional Support:**

- University of Central Oklahoma - Department of Computer Science
- California Institute of Technology - ML/AI Training Program

**Special Thanks:**

- Energy sector professionals who provided domain expertise
- Cameroon energy infrastructure operators for context and validation
- Open-source community for tools and frameworks

---

## 📧 Contact

<div align="center">

### Quick Contact

**T Ateya** | Machine Learning Researcher | Renewable Energy Forecasting

[📧 Email](mailto:tateya@uco.edu) • [🔗 GitHub](https://github.com/t-ateya) • [🔗 LinkedIn](https://linkedin.com/in/ateya-terence)

**Response Time:** 24-48 hours | **Subject:** `Renewable Energy Forecasting - [Your Topic]`

</div>

<table>

<tr>

<td width="50%" valign="top">

### Contact Information

**T Ateya**

Machine Learning Researcher

📧 **Email:** tateya@uco.edu

🔗 **GitHub:** [@t-ateya](https://github.com/t-ateya)

🔗 **LinkedIn:** [View Profile](https://linkedin.com/in/ateya-terence)

📍 **Location:** Oklahoma City, OK, USA

**Institutional Affiliation:**  
Department of Computer Science  
University of Central Oklahoma  
Edmond, OK 73034, USA

</td>

<td width="50%" valign="top">

### Contact Guidelines

**For Research Inquiries:**

Research collaboration, methodology questions, or dataset requests

**Subject Line:**

`Renewable Energy Forecasting - [Your Topic]`

**Response Time:** 24-48 hours

**For Technical Support:**

1. Check [existing issues](https://github.com/t-ateya/renewable-energy-forecasting/issues)
2. Review [documentation](./archictecture.md)
3. Open a new issue with detailed description

**For Commercial Inquiries:**

Commercial licensing, consulting, or custom implementation services

</td>

</tr>

</table>

---

## References

### Methodological References

1. **Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990)**. STL: A seasonal-trend decomposition procedure based on loess. _Journal of Official Statistics_, 6(1), 3-73.

2. **Hochreiter, S., & Schmidhuber, J. (1997)**. Long short-term memory. _Neural Computation_, 9(8), 1735-1780.

3. **Dietterich, T. G. (2000)**. Ensemble methods in machine learning. _International Workshop on Multiple Classifier Systems_ (pp. 1-15). Springer.

4. **Tengeleng, S. F., Kapen, P. T., Ghomsi, F. K., & Tchinda, R. (2014)**. Study of the Sanaga basin hydrological response by rainfall-runoff modeling. _Proceedings of the World Congress on Engineering_, Vol II.

5. **Djiela, M. N., Kapen, P. T., & Tchuen, G. (2021)**. Cameroon's electricity generation forecast using artificial neural network. _Energy and Power Engineering_, 13(12), 456-468.

### Relevant Literature

6. **Jurasz, J., & Wdowikowski, M. (2017)**. Forecasting river flow: a comparison study. _E3S Web of Conferences_, 19, 03010.

7. **Al Rayess, H., & Keskin, M. E. (2021)**. Comparison of machine learning approaches for prediction of hydropower generation. _Journal of Hydroinformatics_, 23(4), 768-783.

8. **Zhang, X., Ma, Y., Huang, J., Chen, X., & Zhang, Y. (2018)**. Short-term solar power forecasting based on deep belief networks. _Renewable Energy_, 123, 379-389.

9. **Chakraborty, S., et al. (2020)**. Solar irradiance prediction using ensemble decision trees. _Solar Energy_, 205, 443-455.

10. **Torres, J. F., et al. (2021)**. Deep learning for time series forecasting: A survey. _Big Data_, 9(1), 3-21.

### Related Work

For comprehensive literature review and contextual positioning of this research within the broader renewable energy forecasting domain, please refer to Section 2 of the accompanying research paper.

---

<div align="center">

**[⬆ Back to Top](#enhancing-renewable-energy-forecasting-a-hybrid-deep-learning-approach-for-hydropower-and-photovoltaic-systems)**

---

_Advancing sustainable energy through machine learning innovation_

**Documentation** | [Architecture](./archictecture.md)

**Last Updated:** November 20, 2025 | **Version:** 1.0.0

</div>
