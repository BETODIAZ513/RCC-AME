"""Evaluación y entrenamiento reproducibles en el conjunto de desarrollo Pump."""

import json
from time import perf_counter

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from envolventes import IDS, extract_group, manifest, write_csv
from red import (
    BATCH,
    Detector,
    cnn,
    indices,
    pairs,
    predict_rows,
    references,
    score,
    tf,
)


def save(path, info):
    path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


class Timer(tf.keras.callbacks.Callback):
    def __init__(self, out):
        super().__init__()
        self.out, self.rows = out, []

    def on_epoch_begin(self, epoch, logs=None):
        self.t = perf_counter()

    def on_test_begin(self, logs=None):
        self.v = perf_counter()

    def on_test_end(self, logs=None):
        self.val = perf_counter() - self.v

    def on_epoch_end(self, epoch, logs=None):
        loss, vl = map(float, [logs["loss"], logs["val_loss"]])
        if not np.isfinite([loss, vl]).all():
            raise ValueError("Pérdida no finita")
        self.rows.append(
            dict(
                epoch=epoch + 1,
                loss=loss,
                val_loss=vl,
                train_seconds=perf_counter() - self.t - self.val,
                validation_seconds=self.val,
            )
        )
        write_csv(self.out / "history.csv", self.rows)
        print(
            f"Época {epoch + 1}/{self.params['epochs']}  loss={loss:.6f} val_loss={vl:.6f}",
            flush=True,
        )


def metrics(rows, ident):
    y = [int(r["label"]) for r in rows]
    s = [r["score"] for r in rows]
    tn, fp, fn, tp = map(
        int, confusion_matrix(y, [r["prediction"] for r in rows], labels=[0, 1]).ravel()
    )
    area = (
        {}
        if ident == "macro"
        else dict(AUC=roc_auc_score(y, s), pAUC=roc_auc_score(y, s, max_fpr=0.10))
    )
    return dict(
        id=ident,
        **area,
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
        accuracy=(tn + tp) / len(y),
        recall=tp / (tp + fn),
        FPR=fp / (tn + fp),
        F1=2 * tp / (2 * tp + fp + fn),
    )


def report(out, predictions):
    write_csv(out / "scores.csv", predictions)
    detail = [metrics([r for r in predictions if r["id"] == k], k) for k in IDS]
    total = metrics(predictions, "macro")
    for key in ("AUC", "pAUC"):
        total[key] = float(np.mean([r[key] for r in detail]))
    write_csv(out / "metrics.csv", detail + [total])

    print(f"AUC macro {total['AUC']:.2%} | pAUC macro {total['pAUC']:.2%}", flush=True)
    return total


def evaluate(data, model, out, workers):
    if out.exists():
        raise FileExistsError(f"Elige una carpeta de salida nueva. Ya existe {out}")
    detector = Detector(model)
    rows = [r for r in manifest(data) if r["split"] == "prueba"]
    arrays = extract_group(data, rows, workers)
    predictions = predict_rows(
        detector.net, detector.ref, detector.thresholds, arrays, rows
    )
    out.mkdir(exist_ok=False, parents=True)
    return report(out, predictions)


def train_one(out, seed, epochs, normals, normal_features, test, test_features):
    out.mkdir(exist_ok=False, parents=True)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    fit = np.array([r["split"] == "ajuste" for r in normals])
    ids = indices(normals)
    ref = references(normal_features, ids, fit)
    np.savez(out / "referencias.npz", **ref)
    train = pairs(normal_features, ref, ids, fit)
    valid = pairs(normal_features, ref, ids, ~fit)
    net = cnn()
    cfg = dict(
        machine="pump",
        model=net.name,
        ids=IDS,
        seed=seed,
        batch_pairs=BATCH,
        epochs=epochs,
        parameters=net.count_params(),
        adjust=int(fit.sum()),
        validation=int((~fit).sum()),
        pairs_per_epoch=len(train[1]),
        loss="BCE ponderada de identidad incompatible",
        optimizer="Adam 0.001",
        scale_floor_db=1.0,
        score="logit de incompatibilidad con ID conocido",
        threshold="percentil 90 higher, solo normales de validación del ID",
        metrics="macro AUC y pAUC estandarizada max_fpr=.10 entre IDs, recuentos agrupados",
        decision="score > threshold",
        selection=f"época {epochs} sin selección en prueba",
        partition_seed=2026,
        tensorflow=tf.__version__,
        numpy=np.__version__,
    )
    save(out / "config.json", cfg)
    print(cfg, flush=True)
    (out / "arquitectura.json").write_text(net.to_json(), encoding="utf-8")
    timer = Timer(out)
    tick = perf_counter()
    net.fit(
        train[0],
        train[1],
        sample_weight=train[2],
        batch_size=BATCH,
        epochs=epochs,
        validation_data=valid,
        callbacks=[timer],
        verbose=0,
        shuffle=True,
    )
    elapsed = perf_counter() - tick
    assert len(timer.rows) == epochs
    net.save(str(out / "model.h5"), include_optimizer=False)
    net.load_weights(str(out / "model.h5"))
    val_rows = [r for r in normals if r["split"] == "validacion"]
    val_scores = score(
        net, {k: v[~fit] for k, v in normal_features.items()}, ref, ids[~fit]
    )
    valid_out = [dict(r, score=s) for r, s in zip(val_rows, val_scores)]
    write_csv(out / "scores_validacion.csv", valid_out)
    thresholds = {
        k: float(
            np.quantile(
                [r["score"] for r in valid_out if r["id"] == k], 0.9, method="higher"
            )
        )
        for k in IDS
    }
    save(out / "umbrales.json", thresholds)

    tick = perf_counter()
    predictions = predict_rows(net, ref, thresholds, test_features, test)
    cached = perf_counter() - tick
    total = report(out, predictions)
    times = dict(
        fit_with_validation=elapsed,
        train_epochs=sum(r["train_seconds"] for r in timer.rows),
        validation_epochs=sum(r["validation_seconds"] for r in timer.rows),
        test_cached=cached,
    )
    save(out / "timing_seconds.json", times)
    return dict(
        seed=seed,
        AUC_pct=100 * total["AUC"],
        pAUC_pct=100 * total["pAUC"],
        TN=total["TN"],
        FP=total["FP"],
        FN=total["FN"],
        TP=total["TP"],
        fit_with_validation_s=elapsed,
    )


def train(data, out, seeds, epochs, workers):
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or not all(0 <= s < 2**32 for s in seeds)
    ):
        raise ValueError(
            "Las semillas deben ser distintas y estar entre 0 y 4294967295."
        )
    if out.exists():
        raise FileExistsError(f"Elige una carpeta de salida nueva. Ya existe {out}")
    rows = manifest(data)
    normals = [r for r in rows if r["split"] != "prueba"]
    test = [r for r in rows if r["split"] == "prueba"]
    normal_features = extract_group(data, normals, workers)
    test_features = extract_group(data, test, workers)
    out.mkdir(exist_ok=False, parents=True)
    results = []
    for seed in seeds:
        print(f"Semilla {seed}", flush=True)
        results.append(
            train_one(
                out / f"seed_{seed}",
                seed,
                epochs,
                normals,
                normal_features,
                test,
                test_features,
            )
        )
        write_csv(out / "serie.csv", results)
