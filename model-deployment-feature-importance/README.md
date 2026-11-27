# Model Deployment and Feature Importance Mini Project

This project follows your uploaded mini-project brief. It uses the Iris flower
classification dataset and a Random Forest model with built-in feature importance.

## Files
- `data/iris.csv` — Iris dataset.
- `train_model.py` — data inspection, preparation, training, evaluation, saving,
  and feature-importance chart creation.
- `app.py` — Flask prediction form and JSON endpoint.
- `test_api.py` — API smoke tests.
- `requirements.txt` — required Python packages.

## Setup in VS Code / PowerShell
Run these commands from this project folder:

```powershell
python -m pip install -r requirements.txt
python train_model.py
```

Training creates `iris_model.joblib` and `feature_importance.png`. It prints
accuracy, precision, recall, F1-score, and a confusion matrix. Copy the actual
results from your run into your report.

## Start the Flask application
In Terminal 1:

```powershell
python app.py
```

Keep this terminal open. Visit `http://127.0.0.1:5000` in your browser and enter
the four flower measurements in centimetres.

## Test the API
Open a second terminal while the server is still running:

```powershell
python test_api.py
```

JSON endpoint: `POST http://127.0.0.1:5000/predict`

Example body:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

The response contains `predicted_species`. The feature chart is available at
`http://127.0.0.1:5000/feature-importance`.

## Deployment
For a host such as Render, use build command `pip install -r requirements.txt`
and start command `gunicorn app:app`. Train the model before deployment and
include `iris_model.joblib` and `feature_importance.png`. Do not use Flask debug
mode in production.

## Short report
The Random Forest classifier predicts Iris species using sepal length, sepal
width, petal length, and petal width. The target is species. Report the metrics
printed by `train_model.py`; do not invent or hard-code results. The horizontal
bar chart ranks features by the model's built-in importance scores. Feature
importance describes model behavior and does not prove causation.

## Limitation
Iris is a small educational dataset. Results may not generalize to other flower
species or different measurement conditions.
