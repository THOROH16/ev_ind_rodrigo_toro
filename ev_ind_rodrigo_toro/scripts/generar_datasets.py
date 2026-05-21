from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

np.random.seed(42)
n_samples = 2000

edad = np.random.randint(18, 70, n_samples)
ingreso = np.random.normal(50000, 15000, n_samples)
antiguedad = np.random.randint(1, 20, n_samples)
num_productos = np.random.choice([1, 2, 3, 4], n_samples, p=[0.4, 0.35, 0.2, 0.05])
tiene_tarjeta = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
actividad_movil = np.random.choice([0, 1], n_samples, p=[0.2, 0.8])

abandono = ((ingreso < 35000) & (antiguedad < 3)) | ((edad > 60) & (num_productos < 2)) | ((num_productos > 3) & (actividad_movil == 0))
abandono = abandono.astype(int)
noise_idx = np.random.choice(n_samples, int(0.1 * n_samples), replace=False)
abandono[noise_idx] = 1 - abandono[noise_idx]

df = pd.DataFrame(
    {
        "edad": edad,
        "ingreso": np.round(ingreso, 2),
        "antiguedad_meses": antiguedad * 12,
        "num_productos": num_productos,
        "tiene_tarjeta": tiene_tarjeta,
        "actividad_movil": actividad_movil,
        "abandono": abandono,
    }
)

entrada = ROOT / "Dataset" / "Antes" / "student_ENTRADA.csv"
salida = ROOT / "Dataset" / "Después" / "student_SALIDA.csv"
entrada.parent.mkdir(parents=True, exist_ok=True)
salida.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(entrada, index=False, encoding="utf-8")

df_salida = df.copy()
df_salida["ingreso"] = df_salida["ingreso"].clip(lower=0)
df_salida["segmento_riesgo"] = pd.cut(df_salida["ingreso"], bins=[-1, 35000, 65000, float("inf")], labels=["alto", "medio", "bajo"])
df_salida["grupo_antiguedad"] = pd.cut(df_salida["antiguedad_meses"], bins=[0, 24, 96, float("inf")], labels=["reciente", "intermedio", "consolidado"])
df_salida.to_csv(salida, index=False, encoding="utf-8")

print("Datasets generados correctamente")
