from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load Model and Scaler (ensure these files exist after running the notebook)
MODEL_PATH = 'kmeans_model_tp3.pkl'
SCALER_PATH = 'scaler_tp3.pkl'

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Model and Scaler loaded successfully.")
except FileNotFoundError:
    print("Error: Model files not found. Please run the TP3 notebook to generate them.")
    model = None
    scaler = None

@app.route('/predict_cluster', methods=['POST'])
def predict_cluster():
    """
    Endpoint to predict the customer segment (cluster).
    Expected JSON input: {"features": [Annual_Income, Spending_Score]}
    """
    if not model or not scaler:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.json
        if 'features' not in data:
            return jsonify({'error': 'Missing "features" field'}), 400
        
        # Prepare data
        features = np.array(data['features']).reshape(1, -1)
        
        # Scale
        features_scaled = scaler.transform(features)
        
        # Predict
        cluster_id = model.predict(features_scaled)[0]
        
        # Option: Map cluster ID to a business label (e.g., "Big Spender")
        # This mapping depends on the analysis done in the notebook
        
        return jsonify({
            'cluster_id': int(cluster_id),
            'message': f'Customer belongs to Cluster {cluster_id}'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
