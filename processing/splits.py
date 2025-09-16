from __future__ import annotations
import argparse
from pathlib import Path
import json

from processing.utils import read_any, stratified_split_by_length


def main():
    ap = argparse.ArgumentParser("prepare_splits")
    ap.add_argument("--input", required=True, help="Parquet o carpeta con .parquet")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--field", default="password_leet")
    ap.add_argument("--min-len", type=int, default=1, help="Longitud mínima")
    ap.add_argument(
        "--dedup", action="store_true", help="Drop duplicates por campo de texto"
    )
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = read_any(args.input, args.field)

    # Relleno de espacios vacios en las columnas especificadas
    df[args.field] = df[args.field].astype(str).fillna("")
    df["length"] = df[args.field].str.len().astype(int)
    df = df[df["length"] >= args.min_len].copy()

    if args.dedup:
        df = df.drop_duplicates(subset=[args.field]).copy()

    train, test = stratified_split_by_length(
        df, test_size=args.test_size, seed=args.seed
    )

    # Exportación de evidencia
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train.parquet"
    test_path = out_dir / "test.parquet"
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)

    register = {
        "input": args.input,
        "out_dir": str(out_dir),
        "rows_total": int(len(df)),
        "rows_train": int(len(train)),
        "rows_test": int(len(test)),
        "min_len": args.min_len,
        "dedup": bool(args.dedup),
        "test_size": args.test_size,
        "seed": args.seed,
        "field": args.field,
        "length_bins": 10,
    }
    (out_dir / "split_register.json").write_text(
        json.dumps(register, indent=2), encoding="utf-8"
    )
    print(
        f"División Correcta. Archivos generados en ={train_path}: Características ({len(train)} filas) | test={test_path} ({len(test)} filas)"
    )


if __name__ == "__main__":
    main()
