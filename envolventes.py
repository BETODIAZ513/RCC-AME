"""Pump P16. Banco de filtros analíticos y espectro de la envolvente de cada banda."""

import csv
import random
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft

IDS = ("00", "02", "04", "06")
FS, N = 16000, 160000
# Número de intervalos entre portadoras, muestras de envolvente, límites superiores en Hz.
BANKS = {
    "fina": (512, 640, [1, 4, 8, 16]),
    "ancha": (64, 5000, [1, 4, 8, 16, 32, 64, 125]),
}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def manifest(data):
    """Reconstruye la partición fija a partir del directorio Pump del usuario."""
    data = Path(data)
    rng = random.Random(2026)
    fit, valid = [], []
    for ident in IDS:
        files = sorted((data / "train").glob(f"normal_id_{ident}_*.wav"))
        held = set(rng.sample(files, math.ceil(len(files) * 0.10)))
        fit.extend(f for f in files if f not in held)
        valid.extend(sorted(held))
    test = sorted((data / "test").glob("*.wav"))
    rows = []
    for split, files in (("ajuste", fit), ("validacion", valid), ("prueba", test)):
        for f in files:
            rows.append(dict(split=split, path=f.relative_to(data).as_posix(),
                             id=f.stem.split("_")[2], label=str(int(f.name.startswith("anomaly_"))),
                             sha256=sha256(f.read_bytes()).hexdigest()))
    if (
        not len(rows)
        == len({r["sha256"] for r in rows})
        == len({r["path"] for r in rows})
        == 4205
    ):
        raise ValueError("Partición incompleta o con duplicados")
    for tag, count in (("ajuste", 3012), ("validacion", 337), ("prueba", 856)):
        group = [r for r in rows if r["split"] == tag]
        if len(group) != count or {r["id"] for r in group} != set(IDS):
            raise ValueError(f"Partición incorrecta en {tag}")
        folder = "test" if tag == "prueba" else "train"
        for r in group:
            state = "anomaly" if r["label"] == "1" else "normal"
            prefix = f"{folder}/{state}_id_{r['id']}_"
            if (
                not r["path"].startswith(prefix)
                or not r["path"][len(prefix) :].removesuffix(".wav").isdigit()
                or not r["path"].endswith(".wav")
                or r["label"] not in (("0", "1") if folder == "test" else ("0",))
            ):
                raise ValueError(f"Archivo o etiqueta incorrectos en {r['path']}")
    return rows


@lru_cache(None)
def filters(name):
    bands, size, limits = BANKS[name]
    width = N / (2 * bands)
    centers = np.arange(bands + 1) * width
    offsets = np.arange(-int(np.ceil(width)), int(np.ceil(width)) + 1)
    bins = np.rint(centers).astype(int)[:, None] + offsets
    d = np.abs(bins - centers[:, None]) / width
    # Respuesta plana hasta el 50% de la semianchura y atenuación cosenoidal.
    gain = (1 + np.cos(np.pi * np.clip(2 * d - 1, 0, 1))) / 2
    # Transformada de Hilbert en frecuencia: cero en frecuencias negativas,
    # doble amplitud en las positivas salvo DC y Nyquist.
    gain *= ((bins >= 0) & (bins <= N // 2)) * np.where(
        (bins == 0) | (bins == N // 2), 1, 2
    )
    assert len(offsets) < size
    return bins.clip(0, N // 2), (gain * (size / N)).astype(np.float32)


def extract_signal(x):
    if x.shape != (N,) or not np.isfinite(x).all():
        raise ValueError("WAV mono de 10 s requerido")
    spectrum = fft.rfft(x.astype(np.float32, copy=False))
    result = {}
    for name, (_, size, limits) in BANKS.items():
        bins, gains = filters(name)
        # Desplazar contiguamente la banda a 0 solo cambia la fase de la señal analítica.
        env = np.abs(fft.ifft(spectrum[bins] * gains, n=size, axis=-1))
        mean = env.mean(axis=1)
        energy = (np.abs(fft.rfft(env - mean[:, None], axis=1)) / size) ** 2
        columns = [mean**2]
        lo = 0
        for hi in limits:
            # Ventana completa de diez segundos, resolución de 0,1 Hz.
            columns.append(2 * energy[:, lo * 10 + 1 : hi * 10 + 1].sum(axis=1))
            lo = hi
        result[name] = 10 * np.log10(np.stack(columns, axis=1) + 1.0e-15)
    return result


def selftest():
    t = np.arange(N) / FS
    for frequency, name, carrier, channel in [(5, "fina", 64, 3), (50, "ancha", 8, 6)]:
        x = (
            0.5
            * (1 + 0.4 * np.cos(2 * np.pi * frequency * t))
            * np.sin(2 * np.pi * 1000 * t)
        )
        features = extract_signal(x)[name][carrier]
        assert 1 + np.argmax(features[1:]) == channel
        np.testing.assert_allclose(
            features[[0, channel]], 10 * np.log10([0.25, 0.02]), atol=0.01
        )
    print("Verificada la portadora de 1 kHz con modulaciones a 5 y 50 Hz.", flush=True)


def read_wav(path, expected_hash=None):
    raw = Path(path).read_bytes()
    if expected_hash and sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 diferente al del experimento en {path}")
    with sf.SoundFile(BytesIO(raw)) as f:
        if (
            f.format not in ("WAV", "WAVEX")
            or f.channels != 1
            or f.samplerate != FS
            or len(f) != N
        ):
            raise ValueError(
                "Se requiere un WAV mono de 10 s a 16 kHz (160 000 muestras)."
            )
        return f.read(dtype="float32")


def extract_group(root, rows, workers=3):
    """Carga los WAV en el orden del manifiesto. Cada archivo se comprueba con SHA-256."""

    def one(row):
        return extract_signal(read_wav(root / row["path"], row["sha256"]))

    arrays = {
        k: np.empty((len(rows), b + 1, len(h) + 1), np.float32)
        for k, (b, _, h) in BANKS.items()
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, features in enumerate(pool.map(one, rows), 1):
            for k, x in features.items():
                arrays[k][i - 1] = x
            if i % 500 == 0 or i == len(rows):
                print(f"Audios procesados {i}/{len(rows)}", flush=True)
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Características no finitas")
    return arrays
