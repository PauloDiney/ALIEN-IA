"""
Aplicação Web Flask para classificar Alien vs Humano
"""

from flask import Flask, render_template, request, jsonify
import os
import cv2
import numpy as np
import pickle
from werkzeug.utils import secure_filename
import base64

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'temp_uploads'

# Criar pasta para uploads temporários
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Configurações
IMG_SIZE = 128
MODEL_PATH = 'models/best_model.pkl'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}

# Carregar modelo
print("🔄 Carregando modelo...")
try:
    with open(MODEL_PATH, 'rb') as f:
        modelo = pickle.load(f)
    print("✓ Modelo carregado com sucesso!")
except Exception as e:
    print(f"❌ Erro ao carregar modelo: {e}")
    modelo = None

def allowed_file(filename):
    """Verifica se a extensão do arquivo é permitida"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extrair_features_imagem(img):
    """Extrai features de uma imagem (array numpy)"""
    try:
        # Redimensionar
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        # Converter para diferentes espaços de cor
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Features:
        # 1. Histograma de cores RGB
        hist_r = cv2.calcHist([img], [0], None, [32], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [32], [0, 256]).flatten()
        hist_b = cv2.calcHist([img], [2], None, [32], [0, 256]).flatten()
        
        # 2. Histograma HSV
        hist_h = cv2.calcHist([img_hsv], [0], None, [32], [0, 180]).flatten()
        hist_s = cv2.calcHist([img_hsv], [1], None, [32], [0, 256]).flatten()
        hist_v = cv2.calcHist([img_hsv], [2], None, [32], [0, 256]).flatten()
        
        # 3. Textura (gradientes)
        sobelx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        hist_texture = np.histogram(magnitude, bins=32, range=(0, 255))[0]
        
        # 4. Features estatísticas
        mean_color = np.mean(img, axis=(0, 1))
        std_color = np.std(img, axis=(0, 1))
        
        # Concatenar todas as features
        features = np.concatenate([
            hist_r, hist_g, hist_b,
            hist_h, hist_s, hist_v,
            hist_texture,
            mean_color, std_color
        ])
        
        # Normalizar
        features = features / (np.linalg.norm(features) + 1e-7)
        
        return features
        
    except Exception as e:
        print(f"❌ Erro ao extrair features: {e}")
        return None

@app.route('/')
def index():
    """Página inicial"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint para fazer predição"""
    print("📥 Recebida requisição de predição")
    
    if modelo is None:
        print("❌ Modelo não carregado")
        return jsonify({
            'error': 'Modelo não carregado. Execute train_model_simple.py primeiro.'
        }), 500
    
    if 'file' not in request.files:
        print("❌ Nenhum arquivo na requisição")
        return jsonify({'error': 'Nenhum arquivo enviado'}), 400
    
    file = request.files['file']
    print(f"📄 Arquivo recebido: {file.filename}")
    
    if file.filename == '':
        print("❌ Nome de arquivo vazio")
        return jsonify({'error': 'Nenhum arquivo selecionado'}), 400
    
    if not allowed_file(file.filename):
        print(f"❌ Tipo de arquivo não permitido: {file.filename}")
        return jsonify({'error': 'Tipo de arquivo não permitido'}), 400
    
    try:
        print("🔄 Processando imagem...")
        # Ler imagem
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is None:
            print("❌ Erro ao decodificar imagem")
            return jsonify({'error': 'Erro ao processar imagem'}), 400
        
        print(f"✓ Imagem carregada: {img.shape}")
        
        # Converter para base64 para exibir no frontend
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        _, buffer = cv2.imencode('.jpg', img_rgb)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Extrair features
        print("🔄 Extraindo features...")
        features = extrair_features_imagem(img)
        
        if features is None:
            print("❌ Erro ao extrair features")
            return jsonify({'error': 'Erro ao extrair características da imagem'}), 400
        
        print(f"✓ Features extraídas: {features.shape}")
        
        # Fazer predição
        print("🔄 Fazendo predição...")
        features = features.reshape(1, -1)
        predicao = modelo.predict(features)[0]
        
        print(f"✓ Predição: {predicao}")
        
        # Obter probabilidades
        if hasattr(modelo, 'predict_proba'):
            proba = modelo.predict_proba(features)[0]
            confianca = float(proba[predicao] * 100)
            prob_alien = float(proba[0] * 100)
            prob_humano = float(proba[1] * 100)
        else:
            confianca = 100.0
            prob_alien = 100.0 if predicao == 0 else 0.0
            prob_humano = 100.0 if predicao == 1 else 0.0
        
        # Interpretar resultado
        classes = ['Alien Xenomorfo', 'Humano']
        emojis = ['👽', '👤']
        cores = ['#e74c3c', '#3498db']  # vermelho para alien, azul para humano
        
        resultado = {
            'classe': classes[predicao],
            'emoji': emojis[predicao],
            'confianca': round(confianca, 2),
            'prob_alien': round(prob_alien, 2),
            'prob_humano': round(prob_humano, 2),
            'cor': cores[predicao],
            'imagem': img_base64
        }
        
        print(f"✅ Resultado: {classes[predicao]} ({confianca:.2f}%)")
        return jsonify(resultado)
        
    except Exception as e:
        print(f"❌ Erro ao processar: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Erro ao processar: {str(e)}'}), 500

@app.route('/health')
def health():
    """Endpoint de health check"""
    return jsonify({
        'status': 'ok',
        'modelo_carregado': modelo is not None
    })

@app.route('/favicon.ico')
def favicon():
    """Retorna 204 para evitar erro de favicon"""
    return '', 204

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🌐 INICIANDO SERVIDOR WEB - ALIEN vs HUMANO")
    print("="*60)
    print("\n📍 Acesse: http://localhost:5000")
    print("⚠️  Pressione CTRL+C para parar o servidor\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
