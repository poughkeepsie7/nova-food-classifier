"""Serve the versioned NOVA benchmark and optional saved ingredient model."""

import argparse
import csv
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "submission" / "full"
MODEL = ROOT / "models" / "full" / "tfidf_logreg.joblib"
CLASSES = ["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"]
ASSETS = {
    "/": (ROOT / "web" / "index.html", "text/html; charset=utf-8"),
    "/app.css": (ROOT / "web" / "app.css", "text/css; charset=utf-8"),
    "/app.js": (ROOT / "web" / "app.js", "text/javascript; charset=utf-8"),
    "/results.csv": (RESULTS / "results_table.csv", "text/csv; charset=utf-8"),
    "/report.pdf": (ROOT.parent / "output" / "pdf" / "NOVA_report.pdf", "application/pdf"),
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=1)
def benchmark():
    """Group the published results by model for the browser."""
    scores = read_csv(RESULTS / "results_table.csv")
    names = [row["model"] for row in scores]
    comparisons = {name: {} for name in names}
    tables = {"classes": "per_class_metrics", "efficiency": "model_efficiency",
              "errors": "error_summary", "slices": "error_slices"}
    for kind, file in tables.items():
        for row in read_csv(RESULTS / f"{file}.csv"):
            comparisons[row["model"]].setdefault(kind, []).append(row)
    for name in names:
        rows = read_csv(RESULTS / f"confusion_{name}.csv")
        comparisons[name]["confusion"] = [[int(row[label]) for label in CLASSES] for row in rows]
    return {"scores": scores, "models": comparisons, "classes": CLASSES,
            "train_count": sum(int(row["train_count"]) for row in read_csv(RESULTS / "split_summary.csv")),
            "test_count": sum(int(row["support"]) for row in comparisons[names[0]]["classes"])}


@lru_cache(maxsize=1)
def text_model():
    import joblib

    return joblib.load(MODEL)


def predict(ingredients):
    """Use the original TF-IDF transformer, classifier, and class order."""
    import pandas as pd
    from models import predict_proba

    bundle = text_model()
    inputs = bundle["text_featurizer"].transform(pd.DataFrame({"ingredients_text": [ingredients]}))
    if not inputs.nnz:
        raise ValueError("The model found no known ingredient text. Add a longer ingredient list.")
    scores = predict_proba(bundle["model"], inputs)[0]
    return {"group": CLASSES[scores.argmax()], "scores": scores.tolist()}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, payload):
        self.respond(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/benchmark":
            self.send_json(HTTPStatus.OK, {**benchmark(), "live_prediction": MODEL.is_file()})
            return
        asset = ASSETS.get(route)
        if route.startswith("/roc/") and route[5:] in benchmark()["models"]:
            asset = (RESULTS / "figures" / "roc" / f"{route[5:]}.png", "image/png")
        if asset and asset[0].is_file():
            self.respond(HTTPStatus.OK, asset[0].read_bytes(), asset[1])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32_000:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            ingredients = payload["ingredients"].strip() if isinstance(payload["ingredients"], str) else ""
            if not 3 <= len(ingredients) <= 4000:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Enter an ingredient list of 3–4,000 characters."})
            return
        if not MODEL.is_file():
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "The saved full-run ingredient model is unavailable on this machine."})
            return
        try:
            result = predict(ingredients)
        except ValueError as exc:
            self.send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
        except Exception as exc:
            self.log_error("Model inference failed: %s", exc)
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not load or run the saved ingredient model."})
        else:
            self.send_json(HTTPStatus.OK, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"NOVA benchmark dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
