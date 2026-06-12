"""
Smart Baby Room - API de Inferencia con Red Neuronal
Despliegue en Railway
Endpoint: POST /predecir
"""

import os
import json
import numpy as np
import joblib
from flask import Flask, request, jsonify
from tensorflow import keras

app = Flask(__name__)

print("🔄 Cargando modelo de Red Neuronal...")

try:
    with open('model_architecture.json', 'r') as f:
        arquitectura_json = f.read()
    modelo = keras.models.model_from_json(arquitectura_json)
    modelo.load_weights('smart_baby_room_model.weights.h5')
    modelo.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print("✅ Modelo cargado correctamente.")
except Exception as e:
    print(f"❌ Error al cargar modelo: {e}")
    modelo = None

try:
    scaler = joblib.load('scaler.pkl')
    print("✅ Scaler cargado correctamente.")
except Exception as e:
    print(f"❌ Error al cargar scaler: {e}")
    scaler = None

ESTADOS  = {0: "SEGURO", 1: "ADVERTENCIA", 2: "PELIGRO"}
MENSAJES = {
    0: "Habitación estable y segura.",
    1: "Se detectaron condiciones de advertencia. Revisar la habitación.",
    2: "¡ALERTA CRÍTICA! Riesgo inminente detectado. Acción inmediata requerida."
}

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "online",
        "modelo": "ok" if modelo is not None else "error",
        "scaler": "ok" if scaler is not None else "error",
        "version": "1.0.0 - Red Neuronal"
    }), 200

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "api": "Smart Baby Room - Inferencia IA",
        "endpoints": {
            "GET /health": "Verificar estado del servidor",
            "POST /predecir": "Enviar datos de sensores y recibir predicción"
        },
        "formato_entrada": {
            "luz_lux": "float (ej: 200.5)",
            "humo_nivel": "int (ej: 110)",
            "distancia_cm": "float (ej: 40.0)",
            "vibracion": "int - 0 o 1"
        }
    }), 200

@app.route('/predecir', methods=['POST'])
def predecir():
    if modelo is None or scaler is None:
        return jsonify({"error": "Modelo no disponible en el servidor."}), 503

    try:
        datos = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "JSON inválido en el cuerpo de la solicitud."}), 400

    campos_requeridos = ['luz_lux', 'humo_nivel', 'distancia_cm', 'vibracion']
    for campo in campos_requeridos:
        if campo not in datos:
            return jsonify({"error": f"Campo requerido faltante: '{campo}'"}), 400

    try:
        luz_lux      = float(datos['luz_lux'])
        humo_nivel   = float(datos['humo_nivel'])
        distancia_cm = float(datos['distancia_cm'])
        vibracion_raw = datos['vibracion']

        if isinstance(vibracion_raw, str):
            vibracion = 1 if vibracion_raw in ("1", "Sí", "Si", "Detectado", "true") else 0
        else:
            vibracion = int(vibracion_raw)

    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Tipo de dato inválido: {str(e)}"}), 400

    try:
        entrada = np.array([[luz_lux, humo_nivel, distancia_cm, vibracion]])
        entrada_scaled = scaler.transform(entrada)
        probabilidades = modelo.predict(entrada_scaled, verbose=0)[0]
        clase_predicha = int(np.argmax(probabilidades))

        return jsonify({
            "estado_codigo":   clase_predicha,
            "estado_nombre":   ESTADOS[clase_predicha],
            "mensaje":         MENSAJES[clase_predicha],
            "confianza": {
                "seguro":      round(float(probabilidades[0]), 4),
                "advertencia": round(float(probabilidades[1]), 4),
                "peligro":     round(float(probabilidades[2]), 4)
            },
            "datos_recibidos": {
                "luz_lux":      luz_lux,
                "humo_nivel":   humo_nivel,
                "distancia_cm": distancia_cm,
                "vibracion":    vibracion
            }
        }), 200

    except Exception as e:
        return jsonify({"error": f"Error durante la inferencia: {str(e)}"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
