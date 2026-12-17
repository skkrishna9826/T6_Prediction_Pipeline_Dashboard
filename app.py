"""
T6: Lead Conversion Predictor - Gradio dashboard and API
Domain: Data Science with Python (26T-M2-DSP) | Project: 26T-M2-DSP-P02
Author: Krishnan S

Put these files in the same folder as this script:
    clean_data.csv   (made by T1)
    best_model.pkl   (made by T4; if it is missing or cannot be loaded,
                      the same tuned model is retrained from clean_data.csv)

Run:   python app.py
The app prints a local link and a temporary public link.
The prediction API is available at the endpoint named "predict".
"""
import os

import joblib
import pandas as pd
import gradio as gr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

raw = pd.read_csv("clean_data.csv")


def add_features(d):
    """The three engineered features from T2."""
    d = d.copy()
    d["contacted_before"] = (d["pdays"] != 999).astype(int)
    d["many_calls"] = (d["campaign"] > 3).astype(int)
    d["age_group"] = pd.cut(d["age"], [0, 30, 60, 120],
                            labels=["young", "adult", "senior"]).astype(str)
    return d


feat = add_features(raw)
X = pd.get_dummies(feat.drop(columns="y"), dtype=int)


def load_model():
    if os.path.exists("best_model.pkl"):
        try:
            return joblib.load("best_model.pkl")
        except Exception as e:
            print("Could not load best_model.pkl, retraining instead:", e)
    y = feat["y"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    return HistGradientBoostingClassifier(
        class_weight="balanced", early_stopping=False, random_state=42,
        min_samples_leaf=20, max_leaf_nodes=31, max_iter=300,
        learning_rate=0.01, l2_regularization=0.1).fit(X_train, y_train)


best_model = load_model()

num = pd.api.types.is_numeric_dtype
defaults = {c: raw[c].median() if num(raw[c]) else raw[c].mode()[0]
            for c in raw.columns if c != "y"}

names = ["age", "job", "marital", "education", "contact", "month",
         "campaign", "pdays", "previous", "poutcome", "nr.employed"]


def predict(*values):
    row = dict(defaults)
    row.update(zip(names, values))
    d = pd.DataFrame([row])
    d = add_features(d)
    d = pd.get_dummies(d, dtype=int).reindex(columns=X.columns, fill_value=0)
    score = best_model.predict_proba(d)[0, 1] * 100
    level = "HIGH" if score >= 70 else "MEDIUM" if score >= 50 else "LOW"
    note = "\nSenior client: please review manually." if values[0] > 60 else ""
    color = {"HIGH": "#16a34a", "MEDIUM": "#d97706", "LOW": "#dc2626"}[level]
    warning = f"<p style='color:white'>&#9888; {note.strip()}</p>" if note else ""
    return f"""
    <div style="background:{color};padding:24px;border-radius:16px;text-align:center">
      <p style="color:white;font-size:18px;margin:0">Lead score</p>
      <p style="color:white;font-size:56px;font-weight:bold;margin:4px 0">{score:.0f}/100</p>
      <div style="background:rgba(255,255,255,0.35);border-radius:8px;height:14px">
        <div style="background:white;width:{score:.0f}%;height:14px;border-radius:8px"></div>
      </div>
      <p style="color:white;font-size:24px;font-weight:bold;margin:12px 0 0">Priority: {level}</p>
      {warning}
    </div>"""


def build_app():
    inputs = []
    for n in names:
        if num(raw[n]):
            label = "pdays (999 = never contacted)" if n == "pdays" else n
            inputs.append(gr.Number(label=label, value=float(defaults[n])))
        else:
            inputs.append(gr.Dropdown(sorted(raw[n].unique().tolist()),
                                      label=n, value=defaults[n]))

    banner = """
<div style="background:linear-gradient(90deg,#7c3aed,#db2777,#f59e0b);padding:18px;border-radius:14px;text-align:center">
  <p style="color:white;font-size:18px;margin:0">Enter the client's details and click <b>Submit</b></p>
</div>"""

    theme = gr.themes.Soft(primary_hue="violet", secondary_hue="pink")
    new_gradio = int(gr.__version__.split(".")[0]) >= 6  # the theme goes in a different place

    app = gr.Interface(predict, inputs, gr.HTML(label="Result"),
                       title="\U0001F3AF Lead Conversion Predictor", description=banner,
                       api_name="predict", **({} if new_gradio else {"theme": theme}))
    return app, ({"theme": theme} if new_gradio else {})


if __name__ == "__main__":
    app, launch_args = build_app()
    app.launch(share=True, **launch_args)
