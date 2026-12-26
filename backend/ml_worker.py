"""
Persistent Python ML inference worker for the Node.js backend.
Communicates over stdin/stdout using newline-delimited JSON so that
heavy models (BERT, XGBoost, Random Forest, Logistic Regression, TF-IDF,
and Influence Scorer) stay warm in memory across requests.
"""

import json
import os
import pickle
import re
import string
import sys
import warnings

warnings.filterwarnings("ignore")

# Ensure stdout is UTF-8 line-buffered
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Resolve models directory (handles both streamlit_app/models/models and streamlit_app/models)
def resolve_models_dir():
    env_dir = os.environ.get("MODELS_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    candidates = [
        os.path.join(PROJECT_ROOT, "streamlit_app", "models", "models"),
        os.path.join(PROJECT_ROOT, "streamlit_app", "models"),
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "category_encoder.pkl")):
            return c
    return candidates[0]


MODELS_DIR = resolve_models_dir()

STOP_WORDS = {
    "the", "a", "an", "is", "in", "it", "of", "and", "to", "was", "for", "on",
    "are", "with", "as", "at", "be", "by", "from", "or", "that", "this", "have",
    "had", "not", "but", "what", "all", "were", "when", "we", "there", "been",
    "has", "would", "their", "he", "she", "they", "said", "say", "says", "also",
    "could", "one", "two", "new", "like", "year", "time", "way",
}

INFLUENCE_LABELS = {0: "Low", 1: "Medium", 2: "High"}

STATE = {
    "ready": False,
    "categories": [],
    "encoder": None,
    "tfidf": None,
    "xgb": None,
    "lr": None,
    "rf": None,
    "inf_scorer": None,
    "inf_scaler": None,
    "bert": None,
    "tokenizer": None,
    "device": "cpu",
    "bert_ok": False,
    "available_models": [],
    "load_errors": {},
}


def log_err(msg: str):
    sys.stderr.write(f"[ml_worker] {msg}\n")
    sys.stderr.flush()


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


def get_sentiment(text: str):
    try:
        from textblob import TextBlob
        blob = TextBlob(text[:500])
        return float(blob.sentiment.polarity), float(blob.sentiment.subjectivity)
    except Exception:
        return 0.0, 0.0


def load_pickle_safe(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        STATE["load_errors"][filename] = str(exc)
        log_err(f"Failed to load {filename}: {exc}")
        return None


def init_models():
    log_err(f"Loading models from {MODELS_DIR}")

    encoder = load_pickle_safe("category_encoder.pkl")
    if encoder is not None and hasattr(encoder, "classes_"):
        STATE["encoder"] = encoder
        STATE["categories"] = [str(c) for c in encoder.classes_]
    else:
        STATE["categories"] = [
            "business", "entertainment", "health", "science", "sports", "technology"
        ]

    STATE["tfidf"] = load_pickle_safe("tfidf_vectorizer.pkl")
    STATE["xgb"] = load_pickle_safe("xgboost.pkl")
    STATE["lr"] = load_pickle_safe("logistic_regression.pkl")
    STATE["rf"] = load_pickle_safe("random_forest.pkl")
    STATE["inf_scorer"] = load_pickle_safe("influence_scorer.pkl")
    STATE["inf_scaler"] = load_pickle_safe("influence_scaler.pkl")

    if STATE["tfidf"] is not None:
        if STATE["lr"] is not None:
            STATE["available_models"].append("logistic_regression")
        if STATE["rf"] is not None:
            STATE["available_models"].append("random_forest")
        if STATE["xgb"] is not None:
            STATE["available_models"].append("xgboost")

    # Attempt to load fine-tuned BERT lazily / safely
    bert_path = os.path.join(MODELS_DIR, "bert_news_classifier")
    if os.path.isdir(bert_path):
        try:
            import torch
            from transformers import AutoTokenizer, BertForSequenceClassification

            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(bert_path)
            bert = BertForSequenceClassification.from_pretrained(bert_path)
            bert.to(device).eval()

            STATE["tokenizer"] = tokenizer
            STATE["bert"] = bert
            STATE["device"] = device
            STATE["bert_ok"] = True
            STATE["available_models"].insert(0, "bert")
            log_err(f"BERT loaded on {device}")
        except Exception as exc:
            STATE["load_errors"]["bert"] = str(exc)
            log_err(f"BERT load skipped: {exc}")

    STATE["ready"] = True
    log_err(f"Ready. Available models: {STATE['available_models']}")


def predict_article(title: str, content: str, requested_model: str = "auto") -> dict:
    import numpy as np

    clean = clean_text(f"{title} {content}")
    categories = STATE["categories"]
    model_used = "heuristic"
    cat_id = 0
    cat_conf = 0.5
    all_probs = {}

    chosen = (requested_model or "auto").lower()
    if chosen == "auto":
        if STATE["bert_ok"]:
            chosen = "bert"
        elif "logistic_regression" in STATE["available_models"]:
            chosen = "logistic_regression"
        elif "random_forest" in STATE["available_models"]:
            chosen = "random_forest"
        elif "xgboost" in STATE["available_models"]:
            chosen = "xgboost"

    if chosen == "bert" and STATE["bert_ok"]:
        import torch

        tok = STATE["tokenizer"]
        enc = tok(
            clean[:512] if clean else f"{title} {content}"[:512],
            max_length=256,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = STATE["bert"](
                input_ids=enc["input_ids"].to(STATE["device"]),
                attention_mask=enc["attention_mask"].to(STATE["device"]),
            )
        probs = torch.softmax(out.logits, dim=1).cpu().numpy()[0]
        cat_id = int(probs.argmax())
        cat_conf = float(probs.max())
        all_probs = {
            categories[i]: round(float(probs[i]), 6)
            for i in range(min(len(categories), len(probs)))
        }
        model_used = "bert"
    elif STATE["tfidf"] is not None and chosen in ("logistic_regression", "random_forest", "xgboost"):
        clf = {
            "logistic_regression": STATE["lr"],
            "random_forest": STATE["rf"],
            "xgboost": STATE["xgb"],
        }.get(chosen)

        if clf is not None:
            vec = STATE["tfidf"].transform([clean])
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(vec)[0]
                cat_id = int(probs.argmax())
                cat_conf = float(probs.max())
                all_probs = {
                    categories[i]: round(float(probs[i]), 6)
                    for i in range(min(len(categories), len(probs)))
                }
            else:
                pred = clf.predict(vec)[0]
                cat_id = int(pred)
                cat_conf = 1.0
                all_probs = {
                    categories[i]: (1.0 if i == cat_id else 0.0)
                    for i in range(len(categories))
                }
            model_used = chosen

    category = categories[cat_id] if cat_id < len(categories) else "unknown"

    # Sentiment & Influence Scoring
    pol, subj = get_sentiment(content if content.strip() else title)
    word_count = len(clean.split())
    features = np.array(
        [[len(title), len(content), word_count, pol, subj, abs(pol), cat_id]],
        dtype=float,
    )

    inf_scorer = STATE["inf_scorer"]
    if inf_scorer is not None and hasattr(inf_scorer, "predict_proba"):
        try:
            expected_n = getattr(inf_scorer, "n_features_in_", features.shape[1])
            feats_use = features[:, :expected_n]
            inf_proba = inf_scorer.predict_proba(feats_use)[0]
            inf_label_id = int(inf_proba.argmax())
            if len(inf_proba) >= 3:
                inf_score = float(inf_proba[2] * 1.0 + inf_proba[1] * 0.5 + inf_proba[0] * 0.1)
            else:
                inf_score = float(inf_proba.max())
            inf_score = round(min(max(inf_score, 0.0), 1.0), 4)
            influence_model = "xgboost_scorer"
        except Exception as exc:
            log_err(f"Influence scorer fallback: {exc}")
            inf_score = round(min(abs(pol) * 0.4 + min(len(content) / 5000.0, 0.6), 1.0), 4)
            inf_label_id = 2 if inf_score > 0.66 else (1 if inf_score > 0.33 else 0)
            influence_model = "heuristic"
    else:
        inf_score = round(min(abs(pol) * 0.4 + min(len(content) / 5000.0, 0.6), 1.0), 4)
        inf_label_id = 2 if inf_score > 0.66 else (1 if inf_score > 0.33 else 0)
        influence_model = "heuristic"

    # Sort probabilities descending for cleaner API payloads
    sorted_probs = dict(sorted(all_probs.items(), key=lambda kv: kv[1], reverse=True))

    return {
        "category": category,
        "category_conf": round(cat_conf, 6),
        "all_probs": sorted_probs,
        "influence_score": inf_score,
        "influence_label": INFLUENCE_LABELS.get(inf_label_id, "Low"),
        "sentiment_pol": round(pol, 4),
        "sentiment_subj": round(subj, 4),
        "word_count": word_count,
        "model_used": model_used,
        "influence_model": influence_model,
    }


def send_json(payload: dict):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main():
    init_models()
    send_json({
        "type": "ready",
        "models_dir": MODELS_DIR,
        "available_models": STATE["available_models"],
        "bert_ok": STATE["bert_ok"],
        "influence_scorer_ok": STATE["inf_scorer"] is not None,
        "categories": STATE["categories"],
        "load_errors": STATE["load_errors"],
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = req.get("action")
            if action == "ping":
                send_json({
                    "id": req_id,
                    "ok": True,
                    "available_models": STATE["available_models"],
                    "bert_ok": STATE["bert_ok"],
                })
            elif action == "predict":
                result = predict_article(
                    title=str(req.get("title", "")),
                    content=str(req.get("content", "")),
                    requested_model=str(req.get("model", "auto")),
                )
                send_json({"id": req_id, "ok": True, "result": result})
            else:
                send_json({"id": req_id, "ok": False, "error": f"Unknown action: {action}"})
        except Exception as exc:
            send_json({"id": req_id, "ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
