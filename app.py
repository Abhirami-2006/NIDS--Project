from flask import Flask, render_template, request, redirect, url_for
import pickle
import pandas as pd
import shap
import numpy as np
import matplotlib
matplotlib.use("Agg")

app = Flask(__name__)
latest_result = None

# Load model
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model", "nids_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "encoders.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(ENCODER_PATH, "rb") as f:
    encoders = pickle.load(f)

# Create SHAP explainer once at startup (expensive to recreate per request)
explainer = shap.TreeExplainer(model)


def safe_encode(encoder, value, field_name):
    """Encode a categorical value, raising a clear error if unseen."""
    try:
        return encoder.transform([value])[0]
    except ValueError:
        raise ValueError(
            f"Unrecognized value '{value}' for field '{field_name}'. "
            f"Expected one of: {list(encoder.classes_)}"
        )


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.route("/dashboard")
def dashboard():
    global latest_result

    if latest_result is None:
        return """
        <h2>No Analysis Available</h2>
        <p>Please analyze traffic first.</p>
        <a href='/predict'>Go To Analysis</a>
        """

    return render_template("dashboard.html", **latest_result)


@app.route("/result", methods=["POST"])
def result():
    global latest_result

    try:
        duration = int(request.form["duration"])

        protocol_type = request.form["protocol_type"]
        service = request.form["service"]
        flag = request.form["flag"]

        src_bytes = int(request.form["src_bytes"])
        dst_bytes = int(request.form["dst_bytes"])

        count = int(request.form["count"])
        srv_count = int(request.form["srv_count"])

        protocol_type_enc = safe_encode(encoders["protocol_type"], protocol_type, "protocol_type")
        service_enc = safe_encode(encoders["service"], service, "service")
        flag_enc = safe_encode(encoders["flag"], flag, "flag")

        input_data = pd.DataFrame([[
            duration,
            protocol_type_enc,
            service_enc,
            flag_enc,
            src_bytes,
            dst_bytes,
            count,
            srv_count
        ]], columns=[
            "duration",
            "protocol_type",
            "service",
            "flag",
            "src_bytes",
            "dst_bytes",
            "count",
            "srv_count"
        ])

        prediction = model.predict(input_data)[0]

        if prediction == 0:
            result_text = "SAFE TRAFFIC"
        else:
            result_text = "ATTACK DETECTED"

        # ---- Attack risk probability ----
        attack_risk = 0
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_data)[0]
            # Probability of class 1 (attack) if binary, else use predicted class's prob
            if len(proba) > 1:
                attack_risk = round(float(proba[1]) * 100, 1)
            else:
                attack_risk = round(float(proba[0]) * 100, 1)

        # ---- SHAP explanation ----
        shap_values = explainer.shap_values(input_data)

        if isinstance(shap_values, list):
            # Old SHAP API: list of arrays, one per class
            feature_impacts = shap_values[1][0]
        else:
            shap_values = np.array(shap_values)

            if shap_values.ndim == 3:
                # New SHAP API: shape (n_samples, n_features, n_classes)
                class_index = int(prediction) if shap_values.shape[2] > 1 else 0
                feature_impacts = shap_values[0, :, class_index]
            elif shap_values.ndim == 2:
                # shape (n_samples, n_features)
                feature_impacts = shap_values[0]
            else:
                feature_impacts = np.ravel(shap_values)

        feature_names = input_data.columns

        contributions = []
        for feature, impact in zip(feature_names, feature_impacts):
            scalar_impact = float(np.ravel(impact)[0])
            contributions.append((feature, round(abs(scalar_impact), 4)))

        contributions.sort(key=lambda x: x[1], reverse=True)
        top_features = contributions[:5] if prediction == 1 else []

        # Split into separate lists for Chart.js
        chart_labels = [f[0] for f in top_features]
        chart_values = [f[1] for f in top_features]

        # ---- Raw feature values (for display in template) ----
        feature_values = {
            "duration": duration,
            "protocol_type": protocol_type,
            "service": service,
            "flag": flag,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "count": count,
            "srv_count": srv_count
        }

        # ---- Human-readable rule-based explanations ----
        explanations = []

        if prediction == 1:
            if count > 50:
                explanations.append(
                    f"High connection count detected ({count} connections), which may indicate scanning or repeated access attempts."
                )

            if srv_count > 30:
                explanations.append(
                    f"High service count detected ({srv_count} requests), suggesting unusual activity."
                )

            if src_bytes > 1000:
                explanations.append(
                    f"Large source traffic volume detected ({src_bytes} bytes)."
                )

            if dst_bytes > 1000:
                explanations.append(
                    f"Large destination traffic volume detected ({dst_bytes} bytes)."
                )

            if duration > 100:
                explanations.append(
                    f"Connection duration ({duration}) was longer than expected."
                )

            if service != "http":
                explanations.append(
                    f"Network service '{service}' contributed to the attack prediction."
                )

            if protocol_type != "tcp":
                explanations.append(
                    f"Protocol '{protocol_type}' influenced the model's decision."
                )

        # ---- Determine threat level ----
        if result_text == "ATTACK DETECTED":
            if attack_risk >= 80:
                threat_level = "HIGH"
            elif attack_risk >= 50:
                threat_level = "MEDIUM"
            else:
                threat_level = "LOW"
        else:
            threat_level = "LOW"

        # ---- Save this result so /dashboard can display it later ----
        latest_result = {
            "prediction": result_text,
            "threat_level": threat_level,
            "attack_risk": attack_risk,
            "top_features": top_features,
            "chart_labels": chart_labels,
            "chart_values": chart_values,
            "feature_values": feature_values,
            "explanations": explanations
        }

        # Redirect (not render directly) so a page refresh won't re-submit the form
        return redirect(url_for("dashboard"))

    except ValueError as e:
        return render_template("predict.html", error=str(e)), 400
    except KeyError as e:
        return render_template("predict.html", error=f"Missing form field: {e}"), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)