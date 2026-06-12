"""
Smart Baby Room - API Railway
Mensajes de respuesta alineados con la Sección 3 del reporte
"""

import os
import numpy as np
import joblib
from flask import Flask, request, jsonify
from tensorflow import keras

app = Flask(__name__)

print("🔄 Cargando modelo de Red Neuronal...")
try:
    with open('model_architecture.json', 'r') as f:
        modelo = keras.models.model_from_json(f.read())
    modelo.load_weights('smart_baby_room_model.weights.h5')
    modelo.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print("✅ Modelo cargado.")
except Exception as e:
    print(f"❌ {e}"); modelo = None

try:
    scaler = joblib.load('scaler.pkl')
    print("✅ Scaler cargado.")
except Exception as e:
    print(f"❌ {e}"); scaler = None

# ── Mensajes alineados con la tabla Sección 3 del reporte ────────────────────
ESTADOS = {0: "SEGURO", 1: "ADVERTENCIA", 2: "PELIGRO"}

def obtener_mensaje(clase, luz, humo, distancia, vibracion):
    """Devuelve un mensaje específico según la regla que disparó la clasificación."""
    if clase == 2:
        if humo > 700:
            return "¡ALERTA MÁXIMA: INCENDIO O GAS! Humo crítico detectado."
        else:  # distancia > 150 + vibracion = 1
            return "¡ALERTA: POSIBLE CAÍDA! Distancia alta con impacto detectado."
    elif clase == 1:
        if 500 < humo <= 700:
            return "AVISO: Calidad del aire degradada. Humo moderado en la habitación."
        elif luz > 450:
            return "AVISO: Luminosidad excesiva detectada. El bebé puede estar despertando."
        else:  # vibracion = 1
            return "AVISO: Bebé inquieto en la cuna. Movimiento constante detectado."
    else:
        return "Habitación estable y segura."

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "online",
        "modelo": "ok" if modelo else "error",
        "scaler": "ok" if scaler else "error",
        "version": "1.1.0 - Red Neuronal"
    }), 200

@app.route('/', methods=['GET'])
def index():
    return jsonify({"api": "Smart Baby Room", "endpoint_prediccion": "POST /predecir"}), 200

@app.route('/predecir', methods=['POST'])
def predecir():
    if modelo is None or scaler is None:
        return jsonify({"error": "Modelo no disponible."}), 503

    try:
        datos = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "JSON inválido."}), 400

    for campo in ['luz_lux', 'humo_nivel', 'distancia_cm', 'vibracion']:
        if campo not in datos:
            return jsonify({"error": f"Campo faltante: '{campo}'"}), 400

    try:
        luz_lux      = float(datos['luz_lux'])
        humo_nivel   = float(datos['humo_nivel'])
        distancia_cm = float(datos['distancia_cm'])
        v = datos['vibracion']
        vibracion = 1 if str(v) in ("1", "Sí", "Si", "Detectado", "true") else 0
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Tipo inválido: {e}"}), 400

    try:
        entrada        = np.array([[luz_lux, humo_nivel, distancia_cm, vibracion]])
        entrada_scaled = scaler.transform(entrada)
        probs          = modelo.predict(entrada_scaled, verbose=0)[0]
        clase          = int(np.argmax(probs))

        return jsonify({
            "estado_codigo":  clase,
            "estado_nombre":  ESTADOS[clase],
            "mensaje":        obtener_mensaje(clase, luz_lux, humo_nivel, distancia_cm, vibracion),
            "confianza": {
                "seguro":      round(float(probs[0]), 4),
                "advertencia": round(float(probs[1]), 4),
                "peligro":     round(float(probs[2]), 4)
            },
            "datos_recibidos": {
                "luz_lux":      luz_lux,
                "humo_nivel":   humo_nivel,
                "distancia_cm": distancia_cm,
                "vibracion":    vibracion
            }
        }), 200

    except Exception as e:
        return jsonify({"error": f"Error en inferencia: {e}"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
