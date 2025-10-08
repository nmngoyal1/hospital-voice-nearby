# calibrate_thresholds.py
import json, numpy as np, pandas as pd, joblib, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from labels import ALL_LABELS

MODEL_DIR = "models/xlmr-intent"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
mlb = joblib.load(f"{MODEL_DIR}/mlb.joblib")

# Reload the same split as in training step:
df = pd.read_csv("data/intent_train.csv")
df["labels"] = df["labels"].fillna("").apply(lambda s: s.split("|") if s else [])
Y = mlb.transform(df["labels"]).astype("float32")
n = len(df)
idx = np.random.RandomState(42).choice(n, size=int(0.2*n), replace=False)  # pseudo val if you didn't persist split
texts = df["text"].iloc[idx].tolist()
y_true = Y[idx]

def batched_predict(texts, bs=32):
    probs_list = []
    model.eval(); model.cuda() if torch.cuda.is_available() else None
    for i in range(0, len(texts), bs):
        batch = texts[i:i+bs]
        enc = tok(batch, truncation=True, padding=True, max_length=128, return_tensors="pt")
        if torch.cuda.is_available():
            enc = {k:v.cuda() for k,v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        probs_list.append(probs)
    return np.vstack(probs_list)

probs = batched_predict(texts)

def best_threshold(y_true, y_prob):
    # scalar threshold maximizing F1 for a single label
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.2, 0.8, 25):
        pred = (y_prob >= t).astype(int)
        tp = (pred & y_true).sum()
        fp = (pred & (1-y_true)).sum()
        fn = ((1-pred) & y_true).sum()
        prec = tp/(tp+fp+1e-9); rec = tp/(tp+fn+1e-9)
        f1 = 2*prec*rec/(prec+rec+1e-9)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)

per_label_thresh = {lab: best_threshold(y_true[:,i], probs[:,i]) for i,lab in enumerate(ALL_LABELS)}

with open(f"{MODEL_DIR}/thresholds.json","w") as f:
    json.dump(per_label_thresh, f, indent=2)
print(per_label_thresh)
