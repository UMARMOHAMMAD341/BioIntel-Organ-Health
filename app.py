from flask import Flask, render_template, request
import numpy as np
import pickle
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

model = pickle.load(open("biointel_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

FEATURE_NAMES = [
    "heart_rate", "blood_pressure_sys", "blood_pressure_dia", "spo2",
    "temperature", "respiratory_rate", "creatinine", "bilirubin", "platelets"
]

ORGAN_NAMES = [
    "heart_problem", "lung_problem", "liver_problem", "kidney_problem",
    "brain_problem", "pancreas_problem", "gallbladder_problem",
    "intestine_problem", "thyroid_problem", "spleen_problem"
]

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches='tight', dpi=150)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    plt.close(fig)
    return img_b64

def make_bar_chart(org_labels, preds):
    fig, ax = plt.subplots(figsize=(8,3.2))
    values = [int(p) for p in preds]
    colors = ['#2e7dff' if v==0 else '#ff6b6b' for v in values]
    ax.barh(org_labels, values, color=colors)
    ax.set_xlim(-0.2, 1.2)
    ax.set_xlabel("Status (0 = Healthy, 1 = At Risk)")
    ax.set_title("Organ Risk Status")
    return fig_to_base64(fig)

def make_pie_chart(preds):
    at_risk = int(sum(int(p) for p in preds))
    healthy = len(preds) - at_risk
    labels = ['Healthy', 'At Risk']
    sizes = [healthy, at_risk]
    colors = ['#2e7dff', '#ff6b6b']
    fig, ax = plt.subplots(figsize=(3.6,3.6))
    ax.pie(sizes, labels=labels, autopct='%1.0f%%', colors=colors, startangle=140)
    ax.set_title("Overall Organs: Healthy vs At Risk")
    return fig_to_base64(fig)

def make_radar_chart(org_labels, preds):
    labels = [l.replace('_problem','').replace('_',' ').title() for l in org_labels]
    values = [int(p) for p in preds]
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]
    fig = plt.figure(figsize=(6,4.5))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values, 'o-', linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_ylim(0,1)
    ax.set_title("Organ Risk Radar")
    return fig_to_base64(fig)

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", prediction=None, charts=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = []
        for f in FEATURE_NAMES:
            v = request.form.get(f)
            values.append(float(v))

        arr = np.array(values).reshape(1, -1)
        arr_scaled = scaler.transform(arr)
        preds = model.predict(arr_scaled)[0]

        result_lines = []
        for organ, p in zip(ORGAN_NAMES, preds):
            label = organ.replace("_problem", "").replace("_"," ").title()
            status = "At Risk" if int(p)==1 else "Healthy"
            result_lines.append({"organ": label, "status": status, "value": int(p)})

        org_labels_display = [o.replace("_problem","").replace("_"," ").title() for o in ORGAN_NAMES]
        bar_b64 = make_bar_chart(org_labels_display, preds)
        pie_b64 = make_pie_chart(preds)
        radar_b64 = make_radar_chart(ORGAN_NAMES, preds)

        charts = {"bar": bar_b64, "pie": pie_b64, "radar": radar_b64}

        return render_template("index.html", prediction=result_lines, charts=charts)

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {e}", charts=None)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
