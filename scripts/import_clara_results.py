"""Import Clara's real CNN results (Colab run of 6 Dec 2026) into results/cnn_metrics_<arch>.json.

Sources (in results/clara_run/):
  comparaison_modeles.csv             accuracy / macro precision / recall / F1 / spoiled recall (3 decimals)
  confusion_<arch>.png                confusion matrices (counts copied below, row = true, column = predicted)
  models/freshness_<arch>.keras       trained models (parameter count + CPU latency measured by this script)

Every derived metric is recomputed from the confusion matrix and checked against the CSV, so a
transcription error in the matrices makes the script fail instead of silently changing the blog.

    python scripts/import_clara_results.py                    # keeps the latency already recorded
    python scripts/import_clara_results.py --measure-latency  # re-measures it on this machine
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "clara_run"
CLASSES = ["freshapples", "freshbanana", "freshoranges", "rottenapples", "rottenbanana", "rottenoranges"]

# Copied from confusion_efficientnetb0.png and confusion_mobilenetv2.png (rows = true label)
CM = {
    "efficientnetb0": [[395, 0, 0, 0, 0, 0],
                       [0, 381, 0, 0, 0, 0],
                       [0, 0, 384, 0, 0, 4],
                       [3, 0, 0, 596, 0, 2],
                       [0, 0, 0, 0, 530, 0],
                       [0, 0, 1, 4, 0, 398]],
    "mobilenetv2":    [[395, 0, 0, 0, 0, 0],
                       [0, 381, 0, 0, 0, 0],
                       [2, 0, 385, 0, 0, 1],
                       [4, 0, 0, 597, 0, 0],
                       [0, 0, 0, 0, 530, 0],
                       [1, 0, 1, 3, 0, 398]],
}
TEST_SUPPORT = [395, 381, 388, 601, 530, 403]   # Table I, Kalluri test split


def metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    prec, rec = tp / cm.sum(0), tp / cm.sum(1)
    f1 = 2 * prec * rec / (prec + rec)
    fresh = np.array([1, 1, 1, 0, 0, 0], bool)
    sp_tp = cm[~fresh][:, ~fresh].sum()
    sp_fn = cm[~fresh][:, fresh].sum()            # spoiled item predicted fresh (dangerous error)
    sp_fp = cm[fresh][:, ~fresh].sum()            # fresh item predicted spoiled (false alarm)
    food = np.array([0, 1, 2, 0, 1, 2])
    same_food = food[:, None] == food[None, :]
    bp, br = sp_tp / (sp_tp + sp_fp), sp_tp / (sp_tp + sp_fn)
    errors = [{"true": CLASSES[i], "pred": CLASSES[j], "n": int(cm[i, j])}
              for i in range(6) for j in range(6) if i != j and cm[i, j]]
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "precision_macro": float(prec.mean()), "recall_macro": float(rec.mean()), "f1_macro": float(f1.mean()),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                          "support": int(cm[i].sum())} for i, c in enumerate(CLASSES)},
        "binary_spoiled": {"accuracy": float((cm.sum() - sp_fn - sp_fp) / cm.sum()), "precision": float(bp),
                           "recall": float(br), "f1": float(2 * bp * br / (bp + br)),
                           "spoiled_predicted_fresh": int(sp_fn), "fresh_predicted_spoiled": int(sp_fp)},
        "food_recognition_accuracy": float(cm[same_food].sum() / cm.sum()),
        "n_errors": int(cm.sum() - tp.sum()),
        "n_errors_wrong_food": int(cm[~same_food].sum()),
        "errors": errors,
    }


def latency_and_params(path: Path):
    """Parameter count + mean CPU latency (batch 1, after warm-up) in THIS environment."""
    try:
        import os
        import tensorflow as tf
        m = tf.keras.models.load_model(path)
        x = np.random.default_rng(0).integers(0, 255, (1, 224, 224, 3)).astype("float32")
        for _ in range(5):
            m(x, training=False)
        n = 50; t = time.perf_counter()
        for _ in range(n):
            m(x, training=False)
        return int(m.count_params()), round((time.perf_counter() - t) / n * 1000, 1), f"CPU ({os.cpu_count()} cores, test container)"
    except Exception as e:  # TF missing: keep the gap visible
        print(f"  could not load {path.name}: {e}")
        return None, None, None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure-latency", action="store_true",
                    help="re-measure CPU latency (machine-dependent); by default the recorded values are kept")
    args = ap.parse_args()
    csv_rows = {r["modèle"]: r for r in csv.DictReader(open(RUN / "comparaison_modeles.csv", encoding="utf-8"))}
    for arch, cm in CM.items():
        cm = np.array(cm)
        assert cm.sum(1).tolist() == TEST_SUPPORT, f"{arch}: row sums != test split sizes"
        m = metrics(cm)
        ref = csv_rows[arch]
        for key, col in [("accuracy", "accuracy"), ("precision_macro", "precision (macro)"),
                         ("recall_macro", "recall (macro)"), ("f1_macro", "F1 (macro)")]:
            assert abs(m[key] - float(ref[col])) <= 0.0006, f"{arch} {key}: {m[key]:.4f} vs CSV {ref[col]}"
        assert abs(m["binary_spoiled"]["recall"] - float(ref["rappel 'pourri'"])) <= 0.0006, f"{arch} spoiled recall"
        dest = ROOT / "results" / f"cnn_metrics_{arch}.json"
        old = json.loads(dest.read_text()) if dest.exists() else {}
        if args.measure_latency or not old.get("latency_ms_per_image"):
            params, lat, device = latency_and_params(ROOT / "models" / f"freshness_{arch}.keras")
        else:
            params, lat, device = old.get("params"), old["latency_ms_per_image"], old.get("latency_device")
        out = {"arch": arch, "data_kind": "real", "source": "Clara's Colab run, models saved 2026-12-06",
               "separate_test_split": True, "n_test": int(cm.sum()), "class_names": CLASSES, **m,
               "confusion_matrix": cm.tolist(), "params": params, "latency_ms_per_image": lat,
               "latency_device": device, "train_time_s": None}
        dest.write_text(json.dumps(out, indent=2))
        print(f"{arch}: acc={m['accuracy']:.4f} F1={m['f1_macro']:.4f} spoiled recall={m['binary_spoiled']['recall']:.4f} "
              f"errors={m['n_errors']} (wrong fruit {m['n_errors_wrong_food']}) params={params} latency={lat} ms  [CSV check OK]")


if __name__ == "__main__":
    main()
