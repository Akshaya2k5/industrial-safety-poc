# 🏭 AI-Driven Industrial Safety Prediction & Accident Prevention Platform

## Project Overview
Industrial and boiler-related accidents in manufacturing and pharmaceutical sectors pose serious risks to worker safety, infrastructure, and the environment. Existing safety practices are largely reactive, relying on manual inspections and post-incident analysis.

This project presents an AI-driven Industrial Safety Prediction and Accident Prevention Platform that analyzes historical maintenance logs, inspection reports, and failure records to predict high-risk conditions, detect anomalies, and generate early warning alerts—even without real-time IoT sensor data.

The solution is developed as a Proof of Concept (PoC) for the **Department of Industries & Commerce (Factories Team), Government of Andhra Pradesh**, under the theme **AI for Industrial Safety and Risk Management**.

---

## Problem Statement
Current industrial safety management faces the following challenges:
- Periodic and manual inspections with no continuous monitoring
- Reactive response after accidents occur
- Limited use of historical data for prediction
- Lack of early warning systems for inspectors and regulators

These limitations lead to preventable accidents, downtime, and safety violations.

---

## Solution Overview
The proposed platform shifts industrial safety from reactive to predictive using Artificial Intelligence and Machine Learning.

### Key Capabilities
- AI-based accident risk prediction using historical industrial data
- Anomaly detection to identify abnormal pressure and temperature patterns
- Intelligent early warning alerts with recommended actions
- Explainable AI outputs for transparency and regulatory trust
- Data-driven prioritization of safety inspections

The system is modular, scalable, and designed for future IoT integration.

---

## System Architecture

Historical Industrial Data
(Maintenance Logs, Failures, Audits)
            ↓
Data Preprocessing
            ↓
AI Risk Prediction Model
            ↓
Anomaly Detection Engine
            ↓
Risk Scoring & Alert Engine
            ↓
Early Warning Alerts
            ↓
Inspectors & Regulators



---

## Technology Stack

### Backend
- Python
- FastAPI
- Uvicorn

### AI / Machine Learning
- Scikit-learn
- Random Forest Classifier
- Isolation Forest (Anomaly Detection)

### Data Processing
- Pandas
- NumPy

### Visualization
- Swagger UI (FastAPI `/docs`) used as the live dashboard

---

## Dataset Description

For this Proof of Concept, the AI risk prediction model is trained using a **synthetic industrial safety dataset** generated to simulate real-world operating conditions.

### Dataset Characteristics
- Size: 10,000 records
- Type: Synthetic (privacy-safe)
- Storage Location: `data/large_industrial_data.csv`
- Format: CSV

### Features Used
- `pressure` – Boiler pressure readings
- `temperature` – Operating temperature
- `maintenance_delay_days` – Days of delayed maintenance
- `previous_failures` – Count of past failures
- `accident_occurred` – Target variable (0 = No Accident, 1 = Accident)

### Dataset Purpose
Due to the sensitive nature of real industrial safety data, a synthetic dataset was generated for the PoC.  
The dataset reflects realistic ranges and risk patterns and demonstrates the **scalability of the AI pipeline**.  
The architecture supports seamless replacement with real industrial datasets when available.


## AI Models Used

### Accident Risk Prediction
- Model: Random Forest Classifier
- Inputs:
  - Boiler pressure
  - Temperature
  - Maintenance delay (days)
  - Previous failures
- Outputs:
  - Risk probability (0–1)
  - Risk level: LOW / MEDIUM / HIGH
- Explainability:
  - Feature contribution analysis showing why a risk is high

---

### Anomaly Detection
- Model: Isolation Forest
- Purpose: Detect abnormal operating conditions without IoT
- Outputs:
  - Anomaly score
  - Status: NORMAL / ANOMALY

---

## Alert Generation Logic
Alerts are automatically generated when:
- Accident risk level is HIGH, or
- An anomaly is detected

### Alert Details
- Unique alert ID and timestamp
- Severity: HIGH or MEDIUM
- Alert type: RISK or ANOMALY
- Context-aware recommended actions

---

## API Endpoints

### Health Check

---

## Proof of Concept (PoC) Scope
- Location: Vizag Pharma City and Nandyal Industrial Area
- Industries: Two pharmaceutical units
- Data: Historical (non-IoT) industrial datasets
- Duration: Three months (simulated)

---

## PoC Success Criteria
- Minimum 80% accuracy in predicting high-risk conditions
- Successful anomaly detection from historical data
- Early warning alerts generated before simulated failures
- Improved inspection prioritization efficiency

---

## Data Privacy & Compliance
- Compliant with the Digital Personal Data Protection (DPDP) Act, 2023
- Industrial data anonymized and encrypted
- Explainable AI logs maintained
- Human-in-the-loop verification supported

---

## How to Run the Project

### Install Dependencies
```bash
pip install -r backend/requirements.txt

Start Backend Server
cd backend
uvicorn main:app --reload

Open API Dashboard
http://127.0.0.1:8000/docs

