# Agentic AI Marketing Analyst

A Streamlit application that allows business users to upload a CSV dataset and use an AI-guided workflow for:

1. Visual analysis and business insights.
2. Machine-learning recommendation, training, evaluation, and interpretation.

The application is designed as a classroom demonstration for a marketing-focused business AI programme.

---

## What the Application Does

The user uploads a clean tabular CSV file and provides a short description of the dataset and business objective.

The application then provides two workflows.

## Tab 1: Charts and Insights

The AI agent:

1. Reviews the dataset profile.
2. Suggests useful marketing or commercial charts.
3. Specifies:
   - Chart type
   - X-axis
   - Y-axis
   - Grouping variable
   - Aggregation
   - Business purpose
4. Allows the user to:
   - Approve selected charts
   - Request additional charts
   - Regenerate recommendations
5. Generates approved charts using Python and Plotly.
6. Analyses the calculated chart data.
7. Produces a management-oriented narrative.

## Tab 2: Machine Learning

The AI agent:

1. Reviews the dataset profile.
2. Suggests feasible machine-learning use cases.
3. Identifies:
   - Business objective
   - Problem type
   - Target variable
   - Input features
   - Recommended model
   - Alternative models
   - Evaluation metrics
   - Risks and cautions
4. Allows the user to approve one recommendation.
5. Builds and evaluates the selected model.
6. Displays:
   - Test-set metrics
   - Confusion matrix
   - Actual versus predicted values
   - Feature influence
   - Cluster profiles
   - Clustering quality measures
7. Produces a business-oriented interpretation of the model results.

---

## Supported Data

The first version supports:

- CSV files only
- One clean tabular dataset
- Column names in the first row
- Numeric, categorical, boolean, and date-like columns

The application does not currently support:

- Excel workbooks
- Multiple tables in one file
- Images
- Free-form documents
- Time-series forecasting
- Neural-network models

---

## Supported Charts

The application can generate:

- Bar charts
- Line charts
- Scatter plots
- Histograms
- Box plots
- Correlation heatmaps
- Funnel charts
- Pie charts

Charts are generated using Plotly.

---

## Supported Machine-Learning Models

### Classification

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

### Regression

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Clustering

- K-Means Clustering

For K-Means, the application evaluates candidate cluster counts and selects a solution using the silhouette score and Davies–Bouldin Index.

---

## Project Structure

```text
Session05-AgenticAI-App/
│
├── app.py
├── config.py
├── data_profiler.py
│
├── ai_models.py
├── ai_service.py
├── chart_builder.py
├── chart_insight_ui.py
│
├── ml_models.py
├── ml_service.py
├── ml_recommendation_ui.py
├── ml_engine.py
├── ml_result_ui.py
├── ml_insight_models.py
├── ml_insight_service.py
├── ml_insight_ui.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## File Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Main Streamlit application and navigation |
| `config.py` | Configuration and secure API-key loading |
| `data_profiler.py` | Dataset profiling and semantic-type detection |
| `ai_models.py` | Structured chart recommendation and insight schemas |
| `ai_service.py` | OpenAI chart recommendation and interpretation calls |
| `chart_builder.py` | Data transformation and Plotly chart generation |
| `chart_insight_ui.py` | Chart narrative presentation |
| `ml_models.py` | Structured ML recommendation schemas |
| `ml_service.py` | OpenAI ML recommendation calls |
| `ml_recommendation_ui.py` | ML recommendation and approval interface |
| `ml_engine.py` | Preprocessing, training, testing, and evaluation |
| `ml_result_ui.py` | Model results and model-narrative workflow |
| `ml_insight_models.py` | Structured model-insight schema |
| `ml_insight_service.py` | OpenAI model-result interpretation |
| `ml_insight_ui.py` | Management-oriented model narrative display |

---

## Engineering Principle

The language model does not calculate chart values or model metrics.

Python performs:

- Data cleaning
- Aggregation
- Chart preparation
- Train/test splitting
- Feature preprocessing
- Model training
- Prediction
- Metric calculation
- Feature-influence calculation
- Cluster evaluation

The language model receives calculated results and converts them into:

- Recommendations
- Explanations
- Business narratives
- Suggested next actions

This separation reduces numerical hallucination and improves reproducibility.

---

## Local Installation

### 1. Open the Project Folder

Open the following folder in VS Code:

```text
Session05-AgenticAI-App
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Upgrade Pip

```powershell
python -m pip install --upgrade pip
```

### 5. Install Dependencies

```powershell
pip install -r requirements.txt
```

---

## OpenAI Configuration

Copy:

```text
.env.example
```

and create:

```text
.env
```

Add your OpenAI configuration:

```dotenv
OPENAI_API_KEY=your_actual_api_key
OPENAI_MODEL=your_available_openai_model
```

Never commit the `.env` file or API key to GitHub.

The `.gitignore` file excludes `.env` and Streamlit secrets.

---

## Run the Application Locally

```powershell
python -m streamlit run app.py
```

Streamlit normally opens:

```text
http://localhost:8501
```

To use a different port:

```powershell
python -m streamlit run app.py --server.port 8502
```

---

## Recommended User Workflow

### Visual Analysis

1. Upload a CSV file.
2. Describe the dataset and business objective.
3. Open **Charts and Insights**.
4. Select **Suggest Charts**.
5. Review and approve useful recommendations.
6. Select **Generate Approved Charts**.
7. Select **Analyse Generated Charts**.

### Machine Learning

1. Open **Machine Learning**.
2. Select **Suggest ML Models**.
3. Review the proposed target, features, model, metrics, and cautions.
4. Select one recommendation.
5. Choose the recommended model or an alternative.
6. Select **Build and Evaluate Model**.
7. Select **Analyse Model Results**.

---

## Data Privacy

The application does not intentionally send the complete uploaded CSV to OpenAI.

It sends selected information such as:

- Dataset profile
- Column names
- Data types
- Missing-value summaries
- Representative values
- Calculated chart data
- Calculated model metrics
- Diagnostic tables
- User-provided business context

Users should avoid uploading confidential or personally identifiable information unless organisational policies permit it.

---

## Model Evaluation

### Classification

The application may display:

- Accuracy
- Weighted precision
- Weighted recall
- Weighted F1 score
- ROC-AUC
- Confusion matrix
- Test predictions
- Feature influence

### Regression

The application displays:

- Mean Absolute Error
- Root Mean Squared Error
- R-squared
- Actual versus predicted chart
- Residual distribution
- Feature influence

### Clustering

The application displays:

- Silhouette score
- Davies–Bouldin Index
- Inertia
- Selected cluster count
- PCA visualisation
- Cluster profiles

---

## Limitations

This is a classroom demonstration rather than a production AutoML platform.

Important limitations include:

- Small datasets may produce unstable results.
- Random train/test splitting may be unsuitable for time-dependent data.
- Feature importance does not establish causation.
- High model performance may indicate target leakage.
- Automated hyperparameter optimisation is not implemented.
- Model fairness testing is not implemented.
- Production monitoring is not implemented.
- Uploaded data remains in the active Streamlit session.
- OpenAI API usage is charged to the configured account.

---

## Security

Never commit:

- `.env`
- `.streamlit/secrets.toml`
- API keys
- Private customer datasets
- Confidential model files
- Generated outputs containing sensitive information

Before pushing changes, run:

```powershell
git status
```

Confirm that `.env` is not listed.

---

## GitHub Commit

From the main repository folder, run:

```powershell
git status
git add Session05-AgenticAI-App
git commit -m "Add Session 5 agentic AI marketing analytics app"
git push origin main
```

Before committing, verify that the OpenAI API key is not included in any tracked file.

---

## Deployment

The application can be deployed from GitHub using Streamlit Community Cloud.

Deployment requires:

- A GitHub repository
- `app.py`
- `requirements.txt`
- An OpenAI API key configured through Streamlit Secrets

The API key must be entered in the deployment platform’s secret-management interface. It must not be stored in GitHub.

Example Streamlit Secrets configuration:

```toml
OPENAI_API_KEY = "your_actual_api_key"
OPENAI_MODEL = "your_available_openai_model"
```

---

## Educational Purpose

The application demonstrates an agentic workflow:

1. Inspect the available context.
2. Recommend an analytical action.
3. Explain the recommendation.
4. Obtain human approval.
5. Execute the approved action.
6. Evaluate the results.
7. Translate the results into business language.

The user remains responsible for approving charts, selecting models, interpreting limitations, and deciding whether the analysis is appropriate.