# debug_model.py
import joblib, pandas as pd
from app1 import extract_features, prepare_features   # if app1.py in same dir
import os

model_path = "phishing_model.pkl"
if not os.path.exists(model_path):
    raise SystemExit("phishing_model.pkl not found in current dir")

model = joblib.load(model_path)
print("MODEL type:", type(model))
print("model.classes_ :", getattr(model, "classes_", "N/A"))
print("model.feature_names_in_ :", getattr(model, "feature_names_in_", "N/A"))

# build features for sample URL
urls = ["https://www.google.com", "http://example.com",
        "https://login-secure.example.com/account",
        "http://bit.ly/2XxYz", "http://192.168.0.1/login"]
for u in urls:
    X = prepare_features(u)   # uses model.feature_names_in_ if available
    print("\nURL:", u)
    print("Feature columns:", list(X.columns)[:20], "... total:", X.shape[1])
    try:
        pred = model.predict(X)[0]
        print("predict:", pred)
    except Exception as e:
        print("predict error:", e)
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X)
            print("predict_proba shape:", probs.shape)
            print("predict_proba:", probs)
            # show mapping of probabilities with classes
            classes = list(getattr(model, "classes_", []))
            for idx, cls in enumerate(classes):
                print(f"prob for class {cls} (index {idx}) ->", probs[:, idx][0])
        except Exception as e:
            print("predict_proba error:", e)

# If you have the training csv:
csv_path = "phishing_dataset.csv"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print("\nTrain file sample head:\n", df.head())
    # try common label column names
    for col in ['label','class','target','status']:
        if col in df.columns:
            print("Label column", col, "value counts:\n", df[col].value_counts())
