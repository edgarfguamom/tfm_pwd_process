import utils
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import preprocessing.utils.utils as pre_ut

# Rutas (ajústalas)
raw_path = Path("data/raw/passwords_raw.parquet")
clean_path = Path("data/clean/passwords_clean.parquet")
out_path = Path("reports/faseA_length_dist_before_after.png")

out_path.parent.mkdir(parents=True, exist_ok=True)

base_route = utils.get_route() / "mining" / "document_details.csv"
df = pre_ut.read_dataset(doc_name="documents_details.csv")
len_raw = 0

for index, row in df.iterrows():
    df: pd.DataFrame = pre_ut.load_dataset_from_row(row=row)
    columns_to_drop = [col for col in df.columns if col not in ["password", "email"]]
    len_raw += len(df)


# Cargar
# raw = pd.read_parquet(raw_path)
clean = pd.read_parquet(clean_path)

# Longitudes (elimina nulos por seguridad)
len_raw = raw["password"].dropna().astype(str).str.len()
len_clean = clean["password"].dropna().astype(str).str.len()

# Mismos bins para comparar (0 a 64 chars, ajusta si necesitas)
bins = np.arange(0, 65, 1)

plt.figure(figsize=(10, 6))
# Hist densidad para comparar proporciones
plt.hist(len_raw, bins=bins, density=True, alpha=0.45, label="Antes (bruto)")
plt.hist(len_clean, bins=bins, density=True, alpha=0.45, label="Después (limpio)")

# Líneas de media (opcional, quítalas si no quieres)
plt.axvline(len_raw.mean(), linestyle="--", linewidth=1)
plt.axvline(len_clean.mean(), linestyle="--", linewidth=1)

plt.title("Distribución de longitudes — Antes vs Después de limpieza")
plt.xlabel("Longitud de la contraseña (caracteres)")
plt.ylabel("Densidad")
plt.legend()
plt.tight_layout()
plt.savefig(out_path, dpi=200)
print(f"Guardado en: {out_path}")
