import pandas as pd
from sklearn.preprocessing import LabelEncoder

print("Cargando dataset...")

try:
    df = pd.read_csv('dataset.csv')
except Exception as e:
    print(f"Error al cargar el CSV: {e}")

# Procesar Fechas
df['Hire_Date'] = pd.to_datetime(df['Hire_Date'])
df['Hire_Year'] = df['Hire_Date'].dt.year
df['Hire_Month'] = df['Hire_Date'].dt.month
df['Hire_Day'] = df['Hire_Date'].dt.day
df['Tenure_Days'] = (pd.Timestamp.now() - df['Hire_Date']).dt.days

# Feature Engineering
df['Name_Length'] = df['Full_Name'].astype(str).str.len()
# Evitar posible division por cero (creo que no existe uno con cero pero porsiacaso)
df['Exp_Age_Ratio'] = df['Experience_Years'] / (df['Age'].replace(0, 1))

# Encoding de variables categóricas
le = LabelEncoder()

columnas_codificar = [
    'Country', 'City', 'Department', 'Job_Level', 
    'Work_Mode', 'Performance_Rating', 'Job_Title' 
]

for col in columnas_codificar:
    if col in df.columns:
        df[col] = le.fit_transform(df[col].astype(str))
        print(f"Columna '{col}' codificada.")
        
# 'Status' es nuestro target
mapeo_status = {
    'Active': 0,
    'Retired': 1,
    'Terminated': 1,
    'Resigned': 1
}

df['Status'] = df['Status'].map(mapeo_status)
df = df.dropna(subset=['Status'])
df['Status'] = df['Status'].astype(int)

# Eliminar columnas que no procesa la DNN
columnas_a_eliminar = ['Employee_ID', 'Full_Name', 'Hire_Date', 'Year']
df_final = df.drop(columns=columnas_a_eliminar)

# Guardado
df_final.to_parquet('dataset_clean.parquet', index=False) 

print("-" * 30)
print(f"PROCESO COMPLETADO")
print(f"Columnas finales en el dataset: {len(df_final.columns)}")
print(f"Listado de columnas para la DNN: {list(df_final.columns)}")
print("Dataset guardado como 'dataset_clean.parquet'")
