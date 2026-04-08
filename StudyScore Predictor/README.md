



# StudyScore Predictor: Linear Regression for Academic Performance

> A machine learning project that predicts student test scores based on study hours using simple linear regression.

## 📋 Project Overview

**StudyScore Predictor** is a predictive analytics tool designed to estimate student test performance based on study time investment. Using simple linear regression, this model quantifies the relationship between study hours and academic outcomes, providing actionable insights for students, educators, and academic planners.

### Key Objectives
- Quantify the correlation between study hours and test scores
- Build a reproducible, interpretable regression model
- Evaluate model performance using standard regression metrics
- Enable score prediction for new study hour inputs

## 🎯 Business/Educational Value

| Stakeholder | Value Proposition |
|-------------|------------------|
| **Students** | Estimate expected scores based on planned study time; optimize study schedules |
| **Educators** | Identify at-risk students; tailor intervention strategies based on study patterns |
| **Academic Advisors** | Data-driven guidance for study planning and resource allocation |
| **Researchers** | Baseline model for exploring additional predictors (attendance, prior performance, etc.) |

## 📊 Dataset

**Source**: `test_study_dataset.csv` (synthetic/educational dataset)

| Column | Description | Type |
|--------|-------------|------|
| `student_id` | Unique student identifier | int |
| `study_hours` | Hours spent studying for the test | float |
| `test_score` | Final test score (target variable) | int |
| `age` | Student age | int |
| `gender` | Student gender (M/F) | object |
| `previous_score` | Prior academic performance | int |
| `attendance_rate` | Class attendance percentage | int |

**Records**: 50 students  
**Target Variable**: `test_score`  
**Primary Feature**: `study_hours`

> 🔒 *Note: This dataset is for educational purposes. In production, ensure compliance with data privacy regulations (FERPA, GDPR, etc.).*

## 🛠️ Technical Stack

| Tool/Library | Purpose |
|--------------|---------|
| **Python 3.10+** | Core programming language |
| **Pandas** | Data loading, cleaning, and manipulation |
| **NumPy** | Numerical computations |
| **Matplotlib** | Visualization of actual vs. predicted values |
| **Scikit-learn** | Model training, evaluation, and metrics |
| **Pickle** | Model serialization for deployment |

## 🧪 Methodology

### 1. Data Preprocessing
```python
# Load and inspect data
test_study = pd.read_csv("test_study_dataset.csv")

# Feature selection: focus on study_hours → test_score relationship
test_study = test_study[['study_hours', 'test_score']]
```

### 2. Train-Test Split
- **Split Ratio**: 80% training, 20% testing
- **Random State**: 42 (for reproducibility)

### 3. Model Training
```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, Y_train)
```

### 4. Model Evaluation Metrics
| Metric | Value | Interpretation |
|--------|-------|---------------|
| **R² Score** | 0.941 | 94.1% of variance in test scores explained by study hours |
| **RMSE** | 1.87 | Average prediction error ≈ ±1.87 points |
| **MAE** | 1.52 | Mean absolute error ≈ ±1.52 points |
| **MSE** | 3.49 | Squared error metric for optimization |

### 5. Model Equation
```
Predicted Score = 53.96 + (4.71 × Study Hours)
```
- **Intercept (53.96)**: Baseline score with zero study hours
- **Coefficient (4.71)**: Each additional study hour increases predicted score by ~4.71 points

## 📈 Visualizations

### Actual vs. Predicted Scores
![Actual vs Predicted](visualizations/actual_vs_predicted.png)
*Scatter plot with regression line showing strong linear correlation*

## 🚀 Usage

### Quick Start
```bash
# Clone repository
git clone https://github.com/yourusername/edupredict.git
cd edupredict

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook regression_study.ipynb
```

### Making Predictions
```python
import pickle
import numpy as np

# Load trained model
with open('test_score_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Predict score for 6 hours of study
study_hours = np.array([[6]])
predicted_score = model.predict(study_hours)
print(f"Predicted Score: {predicted_score[0][0]:.2f}")
```

### Sample Predictions
| Study Hours | Predicted Score |
|-------------|----------------|
| 2.0 | 63.38 |
| 4.0 | 72.80 |
| 6.0 | 82.22 |
| 8.0 | 91.64 |

## 📁 Project Structure

```
edupredict/
├── regression_study.ipynb      # Jupyter notebook with full analysis
├── test_study_dataset.csv      # Input dataset
├── test_score_model.pkl        # Serialized trained model
├── README.md                   # Project documentation

```

## 🔍 Limitations & Considerations

1. **Single Feature Model**: Only `study_hours` is used; real-world performance depends on multiple factors (sleep, prior knowledge, test difficulty, etc.)
2. **Linear Assumption**: Assumes a linear relationship; diminishing returns at high study hours are not captured
3. **Small Dataset**: 50 samples limit generalizability; larger datasets improve robustness
4. **Synthetic Data**: Results may not fully reflect real student behavior patterns

## 🔄 Future Enhancements

- [ ] Add polynomial regression to capture non-linear study-score relationships
- [ ] Incorporate additional features: attendance, prior scores, sleep hours
- [ ] Implement cross-validation for more robust performance estimation
- [ ] Add confidence intervals to predictions for uncertainty quantification
- [ ] Compare multiple algorithms (Ridge, Lasso, Random Forest)


## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Adetu Muihbdeen Siyanbola**  
🎓 Third-year Computer Science (Data Science) Student, Osun State University  
🔗 [LinkedIn](https://linkedin.com/in/adetu-siyanbola) | ✨ [X/Twitter](https://x.com/AdetuMD) | 📝 [Substack](https://siyanadetu.substack.com)

