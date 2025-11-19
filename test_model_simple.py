"""
Script para testar o modelo treinado com novas imagens
Usa scikit-learn (compatível Python 3.13)
"""

import os
import numpy as np
import cv2
import pickle
import matplotlib.pyplot as plt

# Configurações
IMG_SIZE = 128
MODEL_PATH = 'models/best_model.pkl'

def carregar_modelo():
    """Carrega o modelo treinado"""
    print("🔄 Carregando modelo...")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ERRO: Modelo não encontrado em '{MODEL_PATH}'")
        print("Execute primeiro o script train_model_simple.py")
        return None
    
    with open(MODEL_PATH, 'rb') as f:
        modelo = pickle.load(f)
    
    print("✓ Modelo carregado com sucesso!")
    return modelo

def extrair_features_imagem(caminho_img):
    """Extrai features de uma imagem"""
    try:
        # Ler imagem
        img = cv2.imread(caminho_img)
        if img is None:
            return None
        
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
        print(f"❌ Erro ao processar imagem: {e}")
        return None

def prever_imagem(modelo, caminho_imagem, mostrar=True):
    """Faz predição em uma única imagem"""
    print(f"\n🔍 Analisando: {os.path.basename(caminho_imagem)}")
    
    # Extrair features
    features = extrair_features_imagem(caminho_imagem)
    
    if features is None:
        return None
    
    # Fazer predição
    features = features.reshape(1, -1)
    predicao = modelo.predict(features)[0]
    
    # Obter probabilidades se disponível
    if hasattr(modelo, 'predict_proba'):
        proba = modelo.predict_proba(features)[0]
        confianca = proba[predicao] * 100
    else:
        confianca = 100.0
    
    # Interpretar resultado
    # 0 = Alien, 1 = Humano
    classes = ['👽 ALIEN XENOMORFO', '👤 HUMANO']
    classe = classes[predicao]
    
    print(f"   Resultado: {classe}")
    print(f"   Confiança: {confianca:.2f}%")
    
    # Mostrar imagem
    if mostrar:
        img = cv2.imread(caminho_imagem)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.title(f"{classe}\nConfiança: {confianca:.2f}%", fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    return {
        'classe': classe,
        'confianca': confianca,
        'classe_id': predicao
    }

def testar_pasta(modelo, caminho_pasta):
    """Testa todas as imagens em uma pasta"""
    print(f"\n📁 Testando imagens em: {caminho_pasta}")
    
    if not os.path.exists(caminho_pasta):
        print(f"❌ Pasta não encontrada: {caminho_pasta}")
        return
    
    extensoes = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    imagens = [f for f in os.listdir(caminho_pasta) if f.lower().endswith(extensoes)]
    
    if not imagens:
        print("❌ Nenhuma imagem encontrada na pasta")
        return
    
    print(f"✓ Encontradas {len(imagens)} imagens\n")
    
    resultados = []
    for img_nome in imagens:
        caminho = os.path.join(caminho_pasta, img_nome)
        resultado = prever_imagem(modelo, caminho, mostrar=False)
        if resultado:
            resultados.append({
                'arquivo': img_nome,
                **resultado
            })
    
    # Resumo
    print("\n" + "="*60)
    print("📊 RESUMO DOS RESULTADOS:")
    print("="*60)
    
    aliens = sum(1 for r in resultados if '👽' in r['classe'])
    humanos = sum(1 for r in resultados if '👤' in r['classe'])
    
    print(f"   Total de imagens: {len(resultados)}")
    print(f"   Classificadas como Alien: {aliens}")
    print(f"   Classificadas como Humano: {humanos}")
    print(f"   Confiança média: {np.mean([r['confianca'] for r in resultados]):.2f}%")
    
    return resultados

def modo_interativo(modelo):
    """Modo interativo para testar imagens"""
    print("\n" + "="*60)
    print("🎮 MODO INTERATIVO")
    print("="*60)
    print("Digite o caminho de uma imagem ou pasta para testar")
    print("Digite 'sair' para encerrar\n")
    
    while True:
        caminho = input("📂 Caminho: ").strip().strip('"').strip("'")
        
        if caminho.lower() in ['sair', 'exit', 'quit', 'q']:
            print("👋 Encerrando...")
            break
        
        if not os.path.exists(caminho):
            print("❌ Caminho não encontrado. Tente novamente.\n")
            continue
        
        if os.path.isfile(caminho):
            prever_imagem(modelo, caminho, mostrar=True)
        elif os.path.isdir(caminho):
            testar_pasta(modelo, caminho)
        else:
            print("❌ Caminho inválido\n")

def main():
    print("=" * 60)
    print("🔮 TESTADOR DE MODELO - ALIEN vs HUMANO")
    print("=" * 60)
    
    # Carregar modelo
    modelo = carregar_modelo()
    if modelo is None:
        return
    
    # Verificar se existem imagens de teste
    if os.path.exists('test') and os.path.isdir('test'):
        print("\n📂 Pasta 'test' encontrada!")
        resposta = input("Deseja testar as imagens da pasta 'test'? (s/n): ").strip().lower()
        
        if resposta in ['s', 'sim', 'y', 'yes']:
            if os.path.exists('test/Alien'):
                print("\n--- Testando Aliens ---")
                testar_pasta(modelo, 'test/Alien')
            
            if os.path.exists('test/No_alien'):
                print("\n--- Testando Humanos ---")
                testar_pasta(modelo, 'test/No_alien')
    
    # Modo interativo
    modo_interativo(modelo)
    
    print("\n✅ Testes concluídos!")

if __name__ == "__main__":
    main()
