import pandas as pd

df = pd.read_parquet('dataset_clean.parquet')

print("--- REVISION GENERAL ---")
print(f"Filas: {df.shape[0]}")
print(f"Columnas: {df.shape[1]}")

print("\n--- TIPOS DE DATOS ---")
# Verificamos que todo sea numerico (int o float) para la DNN
print(df.dtypes)

print("\n--- VALORES NULOS ---")
# La DNN fallara si hay valores NaN/Null
print(df.isnull().sum())

print("\n--- PRIMERAS 5 FILAS ---")
print(df.head())

print("\n--- BALANCE DEL STATUS ---")
print(df['Status'].value_counts(normalize=True))
