"""RCC-AME de dos ramas. El logit mide incompatibilidad con el ID informado."""

import json
import os
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"


import tensorflow as tf
from tensorflow.keras import layers as L

from envolventes import BANKS, IDS, extract_signal, read_wav

BATCH = 128
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)


def indices(rows):
    return np.array([IDS.index(r["id"]) for r in rows], dtype=int)


def references(features, ids, fit):
    ref = {}
    for name, x in features.items():
        groups = [x[fit & (ids == j)] for j in range(len(IDS))]
        ref[name + "_center"] = np.stack(
            [g.mean(axis=0, dtype=float) for g in groups]
        ).astype("float32")
        ref[name + "_scale"] = (
            np.stack([g.std(axis=0, dtype=float) for g in groups])
            .clip(min=1.0)
            .astype("float32")
        )
    return ref


def relative(features, ref, samples, claims):
    return {
        k: (x[samples] - ref[k + "_center"][claims]) / ref[k + "_scale"][claims]
        for k, x in features.items()
    }


def pairs(features, ref, ids, mask):
    # Igual peso global para identidad correcta y para las otras tres.
    samples = np.repeat(np.flatnonzero(mask), len(IDS))
    claims = np.tile(np.arange(len(IDS)), mask.sum())
    mismatch = (ids[samples] != claims).astype("float32")
    weights = np.where(mismatch == 0, 2.0, 2.0 / 3.0).astype("float32")
    return relative(features, ref, samples, claims), mismatch[:, None], weights


def cnn():
    # Una convolución recorre las frecuencias portadoras. Cada canal representa
    # el nivel medio o la potencia de modulación de la envolvente.
    signals, branches = {}, []
    for name, (bands, _, high) in BANKS.items():
        x = signals[name] = L.Input(shape=(bands + 1, len(high) + 1), name=name)
        x = L.Conv1D(
            16, 5, strides=2 if name == "fina" else 1, padding="same", activation="relu"
        )(x)
        x = L.AveragePooling1D(2)(x)
        x = L.Conv1D(24, 5, padding="same", activation="relu")(x)
        x = L.AveragePooling1D(2)(x)
        x = L.Conv1D(24, 3, padding="same", activation="relu")(x)
        branches.append(L.GlobalAveragePooling1D()(x))
    fused = L.Concatenate()(branches)
    z = L.Dense(24, activation="relu")(fused)
    logits = L.Dense(1, name="incompatibilidad")(z)
    net = tf.keras.Model(signals, logits, name="p16_envolvente")
    net.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    )
    return net


def score(net, arrays, ref, ids):
    pred = []
    for i in range(0, len(ids), BATCH):
        sl = slice(i, i + BATCH)
        batch = relative(arrays, ref, sl, ids[sl])
        pred.extend(net(batch, training=False).numpy().ravel().tolist())
    if not np.all(np.isfinite(pred)):
        raise ValueError("Puntuación no finita")
    return pred


def predict_rows(net, ref, thresholds, arrays, rows):
    values = score(net, arrays, ref, indices(rows))
    return [
        dict(
            row,
            score=s,
            threshold=thresholds[row["id"]],
            prediction=int(s > thresholds[row["id"]]),
        )
        for row, s in zip(rows, values)
    ]


class Detector:
    """Detector para los cuatro IDs conocidos. Reutiliza la red para todos los WAV."""

    def __init__(self, folder):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.thresholds = json.loads(
            (folder / "umbrales.json").read_text(encoding="utf-8")
        )
        self.net = cnn()
        if (
            tuple(self.config["ids"]) != IDS
            or self.net.count_params() != self.config["parameters"]
        ):
            raise ValueError("La configuración no corresponde a RCC-AME de dos ramas")
        if (
            set(self.thresholds) != set(IDS)
            or not np.isfinite(list(self.thresholds.values())).all()
        ):
            raise ValueError("Umbrales inválidos")
        self.net.load_weights(str(folder / "model.h5"))
        with np.load(folder / "referencias.npz", allow_pickle=False) as data:
            self.ref = {k: data[k] for k in data.files}
        for name, (bands, _, high) in BANKS.items():
            expected = (len(IDS), bands + 1, len(high) + 1)
            for suffix in ("_center", "_scale"):
                arr = self.ref[name + suffix]
                if arr.shape != expected or not np.isfinite(arr).all():
                    raise ValueError(f"Referencia inválida en {name}")
            if (self.ref[name + "_scale"] < 1).any():
                raise ValueError("Escala de normalización inválida")

    def predict(self, wav, ident):
        if ident not in IDS:
            raise ValueError(f"Usa uno de los ID {IDS}")
        arrays = {k: x[None, ...] for k, x in extract_signal(read_wav(wav)).items()}
        row = predict_rows(
            self.net, self.ref, self.thresholds, arrays, [{"id": ident}]
        )[0]
        row["estado"] = "anómalo" if row["prediction"] else "normal"
        return row
