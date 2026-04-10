import pandas as pd
import numpy as np
import tensorflow as tf
import keras_tuner as kt
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Config para intel core i5 con 2 nucleos y 4 hilos (notebook de ignacio orellana) ---
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

# --- Carga de Datos ---
print("Cargando dataset...")
df = pd.read_parquet('dataset_clean.parquet')

X = df.drop('Status', axis=1)
y = df['Status']

# Separar: 80% entrenamiento, 10% validacion, 10% prueba
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.11, random_state=42)

# Escalado para mas eficiencia
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# --- Modelo manual (Pregunta 1) ---
def build_manual_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

print("\n--- Entrenando Modelo Manual ---")
manual_model = build_manual_model()
history_manual = manual_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10, 
    batch_size=4096, # Batch grande para que sirva mejor con la cpu
    verbose=1
)

# --- Automatizacion (Pregunta 2 - Keras Tuner) ---
def build_tuner_model(hp):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(X_train.shape[1],)))
    
    # El Tuner probara entre 2 y 4 capas
    for i in range(hp.Int('num_layers', 2, 4)):
        model.add(tf.keras.layers.Dense(
            units=hp.Int(f'units_{i}', 32, 128, step=32),
            activation='relu'
        ))
        if hp.Boolean(f'bn_{i}'):
            model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(hp.Float(f'dp_{i}', 0.0, 0.4, step=0.1)))
    
    model.add(tf.keras.layers.Dense(1, activation='sigmoid'))
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(hp.Choice('lr', [1e-3, 1e-4])),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

print("\n--- Iniciando Busqueda Automatizada (Keras Tuner) ---")
# RandomSearch con pocas pruebas
tuner = kt.RandomSearch(
    build_tuner_model,
    objective='val_accuracy',
    max_trials=3, 
    directory='tuner_results',
    project_name='dnn_opt'
)

# Muestreo completo para el Tuner
tuner.search(X_train, y_train, epochs=3, validation_data=(X_val, y_val), batch_size=8192)

best_model = tuner.get_best_models(num_models=1)[0]

# --- Obtener y Entrenar el Mejor Modelo para obtener sus graficos ---
print("\n--- Entrenando el Mejor Modelo del Tuner para el Grafico ---")
# Entrenamos el ganador por unas cuantas epocas para capturar su convergencia
history_tuner = best_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5, 
    batch_size=8192,
    verbose=1
)

# --- Funcion de Graficos Mejorada ---
def save_plot(history, title, filename):
    plt.figure(figsize=(12, 5))
    
    # Grafico de Perdida
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Entrenamiento')
    plt.plot(history.history['val_loss'], label='Validacion')
    plt.title(f'Loss - {title}')
    plt.legend()
    
    # Grafico de Precision
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Entrenamiento')
    plt.plot(history.history['val_accuracy'], label='Validacion')
    plt.title(f'Accuracy - {title}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Exito: Grafico guardado como {filename}")
    plt.close() # Libera RAM de tu i5

# --- Generar los dos archivos para el informe ---
save_plot(history_manual, "Modelo Manual (Punto 1)", "grafico_manual.png")
save_plot(history_tuner, "Modelo Tuner (Punto 2)", "grafico_tuner.png")

# --- Evaluacion final comparativa ---
print("\n--- RESULTADOS FINALES ---")
loss_m, acc_m = manual_model.evaluate(X_test, y_test, verbose=0)
loss_a, acc_a = best_model.evaluate(X_test, y_test, verbose=0)

print(f"Modelo Manual (Pregunta 1) -> Accuracy: {acc_m:.4f}")
print(f"Modelo Tuner  (Pregunta 2) -> Accuracy: {acc_a:.4f}")

# Guardar el modelo ganador en caso de necesitarlo
best_model.save('mejor_modelo.keras')
