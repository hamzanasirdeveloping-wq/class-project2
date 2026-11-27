from pathlib import Path
import math
import joblib
import pandas as pd
from flask import Flask, jsonify, request, render_template_string, send_file

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "iris_model.joblib"
if not MODEL_PATH.exists():
    raise FileNotFoundError("Run 'python train_model.py' before starting the app.")

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
FEATURES = artifact["features"]
app = Flask(__name__)

PAGE = """
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Iris Species Predictor</title>
<style>
body{font-family:Arial;max-width:760px;margin:35px auto;padding:0 18px;background:#f4f7fb;color:#1d2939}
main{background:white;padding:24px;border-radius:14px;box-shadow:0 4px 18px #0001}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
label{display:block;font-weight:bold;margin-bottom:6px}
input{width:100%;box-sizing:border-box;padding:11px;border:1px solid #ccd5e0;border-radius:8px}
button{margin-top:18px;padding:12px 20px;background:#1769aa;color:white;border:0;border-radius:8px}
.result{margin-top:18px;padding:14px;background:#e8f5e9;border-radius:8px}
img{max-width:100%}.muted{color:#667085}
</style></head><body><main>
<h1>Iris Species Predictor</h1><p class="muted">Enter flower measurements in centimetres.</p>
<form method="post" action="/predict"><div class="grid">
<div><label>Sepal length</label><input name="sepal_length" type="number" min="0" step="any" required value="{{values.get('sepal_length','')}}"></div>
<div><label>Sepal width</label><input name="sepal_width" type="number" min="0" step="any" required value="{{values.get('sepal_width','')}}"></div>
<div><label>Petal length</label><input name="petal_length" type="number" min="0" step="any" required value="{{values.get('petal_length','')}}"></div>
<div><label>Petal width</label><input name="petal_width" type="number" min="0" step="any" required value="{{values.get('petal_width','')}}"></div>
</div><button type="submit">Predict species</button></form>
{% if prediction %}<div class="result"><b>Predicted species: {{prediction}}</b></div>{% endif %}
{% if error %}<div class="result">{{error}}</div>{% endif %}
<h2>Feature importance</h2><p class="muted">Importance shows how the model uses features; it does not prove causation.</p>
<img src="/feature-importance" alt="Feature importance chart">
</main></body></html>
"""

def validate(payload):
    values = {}
    for name in FEATURES:
        if name not in payload:
            raise ValueError("Missing required feature: " + name)
        try:
            value = float(payload[name])
        except (TypeError, ValueError):
            raise ValueError(name + " must be a valid number")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be a finite number greater than zero")
        values[name] = value
    return values

@app.get("/")
def home():
    return render_template_string(PAGE, prediction=None, error=None, values={})

@app.post("/predict")
def predict():
    if request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send a JSON object"}), 400
        try:
            values = validate(payload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        result = str(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
        return jsonify({"predicted_species": result})

    form_values = request.form.to_dict()
    try:
        values = validate(form_values)
        result = str(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
        return render_template_string(PAGE, prediction=result, error=None, values=form_values)
    except ValueError as exc:
        return render_template_string(PAGE, prediction=None, error=str(exc), values=form_values), 400

@app.get("/feature-importance")
def feature_importance():
    chart = BASE / "feature_importance.png"
    if not chart.exists():
        return jsonify({"error": "Run train_model.py to create the chart"}), 404
    return send_file(chart, mimetype="image/png")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
