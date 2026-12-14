"""Entrenamiento de RCC-AME para DCASE2020 Task 2, Pump."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", required=True, type=Path, help="Directorio con train y test")
    parser.add_argument("--salida", required=True, type=Path, help="Directorio nuevo")
    parser.add_argument("--semillas", nargs="+", required=True, type=int)
    parser.add_argument("--epocas", type=int, default=50)
    parser.add_argument("--hilos", type=int, default=3)
    args = parser.parse_args()
    if min(args.epocas, args.hilos) < 1:
        parser.error("Las épocas y los hilos deben ser positivos.")
    if not all((args.datos / k).is_dir() for k in ("train", "test")):
        parser.error("Debe proporcionar la carpeta Pump con train y test.")
    from experimento import train
    train(args.datos, args.salida, args.semillas, args.epocas, args.hilos)


if __name__ == "__main__":
    main()
