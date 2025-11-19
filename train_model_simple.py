"""
Script para treinar um modelo de classificação Alien vs Humano
Usa scikit-learn com features extraídas de imagens (compatível Python 3.13)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import cv2
import pickle
import json
from tqdm import tqdm

# Configurações
IMG_SIZE = 128
N_FEATURES = 1000

def verificar_dataset():
    """Verifica se o dataset está organizado corretamente"""
    print("🔍 Verificando estrutura do dataset...")
    
    pastas_necessarias = [
        'train/Alien',
        'train/No_alien',
        'validation/Alien',
        'validation/No_alien'
    ]
    
    for pasta in pastas_necessarias:
        if not os.path.exists(pasta):
            print(f"❌ ERRO: Pasta '{pasta}' não encontrada!")
            print("Execute primeiro o script download_images.py")
            return False
        
        num_imagens = len([f for f in os.listdir(pasta) if f.endswith(('.jpg', '.png', '.jpeg', '.webp', '.bmp'))])
        print(f"   ✓ {pasta}: {num_imagens} imagens")
    
    return True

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
        print(f"⚠ Erro ao processar {caminho_img}: {e}")
        return None

def carregar_dataset(pasta, label):
    """Carrega imagens de uma pasta e extrai features"""
    features = []
    labels = []
    
    extensoes = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
    arquivos = [f for f in os.listdir(pasta) if f.lower().endswith(extensoes)]
    
    print(f"\n   Processando {len(arquivos)} imagens de {pasta}...")
    
    for arquivo in tqdm(arquivos, desc=f"   {pasta}", leave=False):
        caminho = os.path.join(pasta, arquivo)
        feat = extrair_features_imagem(caminho)
        
        if feat is not None:
            features.append(feat)
            labels.append(label)
    
    return np.array(features), np.array(labels)

def preparar_dados():
    """Prepara dados de treino e validação"""
    print("\n📊 Carregando e processando dataset...")
    
    # Carregar dados de treino
    print("\n🏋️ Dados de Treino:")
    X_train_alien, y_train_alien = carregar_dataset('train/Alien', 0)
    X_train_human, y_train_human = carregar_dataset('train/No_alien', 1)
    
    X_train = np.vstack([X_train_alien, X_train_human])
    y_train = np.concatenate([y_train_alien, y_train_human])
    
    # Carregar dados de validação
    print("\n✅ Dados de Validação:")
    X_val_alien, y_val_alien = carregar_dataset('validation/Alien', 0)
    X_val_human, y_val_human = carregar_dataset('validation/No_alien', 1)
    
    X_val = np.vstack([X_val_alien, X_val_human])
    y_val = np.concatenate([y_val_alien, y_val_human])
    
    print(f"\n✓ Treino: {X_train.shape[0]} amostras")
    print(f"✓ Validação: {X_val.shape[0]} amostras")
    print(f"✓ Features por imagem: {X_train.shape[1]}")
    
    return X_train, y_train, X_val, y_val

def treinar_modelos(X_train, y_train, X_val, y_val):
    """Treina múltiplos modelos e seleciona o melhor"""
    print("\n" + "="*60)
    print("🏋️ TREINANDO MODELOS...")
    print("="*60)
    
    modelos = {
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        'SVM': SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        'Neural Network': MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500, random_state=42, early_stopping=True)
    }
    
    resultados = {}
    melhor_acc = 0
    melhor_modelo = None
    melhor_nome = None
    
    for nome, modelo in modelos.items():
        print(f"\n📍 Treinando {nome}...")
        
        # Treinar
        modelo.fit(X_train, y_train)
        
        # Predições
        y_train_pred = modelo.predict(X_train)
        y_val_pred = modelo.predict(X_val)
        
        # Métricas
        train_acc = accuracy_score(y_train, y_train_pred) * 100
        val_acc = accuracy_score(y_val, y_val_pred) * 100
        precision = precision_score(y_val, y_val_pred, average='binary')
        recall = recall_score(y_val, y_val_pred, average='binary')
        
        print(f"   Acurácia Treino: {train_acc:.2f}%")
        print(f"   Acurácia Validação: {val_acc:.2f}%")
        print(f"   Precisão: {precision:.4f}")
        print(f"   Recall: {recall:.4f}")
        
        resultados[nome] = {
            'train_acc': train_acc,
            'val_acc': val_acc,
            'precision': precision,
            'recall': recall,
            'modelo': modelo
        }
        
        if val_acc > melhor_acc:
            melhor_acc = val_acc
            melhor_modelo = modelo
            melhor_nome = nome
    
    print(f"\n🏆 Melhor modelo: {melhor_nome} ({melhor_acc:.2f}%)")
    
    return melhor_modelo, melhor_nome, resultados

def plotar_matriz_confusao(y_true, y_pred):
    """Plota matriz de confusão"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matriz de Confusão', fontsize=14, fontweight='bold')
    plt.colorbar()
    
    classes = ['Alien', 'Humano']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, fontsize=12)
    plt.yticks(tick_marks, classes, fontsize=12)
    
    # Adicionar valores
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=16, fontweight='bold')
    
    plt.ylabel('Classe Real', fontsize=12)
    plt.xlabel('Classe Predita', fontsize=12)
    plt.tight_layout()
    
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\n✓ Matriz de confusão salva em 'results/confusion_matrix.png'")

def plotar_comparacao(resultados):
    """Plota comparação entre modelos"""
    modelos = list(resultados.keys())
    val_accs = [resultados[m]['val_acc'] for m in modelos]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(modelos, val_accs, color=['#3498db', '#e74c3c', '#2ecc71'])
    plt.title('Comparação de Acurácia - Modelos', fontsize=14, fontweight='bold')
    plt.ylabel('Acurácia de Validação (%)', fontsize=12)
    plt.ylim(0, 100)
    plt.grid(axis='y', alpha=0.3)
    
    # Adicionar valores
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Comparação de modelos salva em 'results/model_comparison.png'")

def main():
    print("=" * 60)
    print("🚀 INICIANDO TREINAMENTO - ALIEN vs HUMANO")
    print("=" * 60)
    
    # Verificar dataset
    if not verificar_dataset():
        return
    
    # Preparar dados
    X_train, y_train, X_val, y_val = preparar_dados()
    
    # Treinar modelos
    melhor_modelo, melhor_nome, resultados = treinar_modelos(X_train, y_train, X_val, y_val)
    
    # Predições finais
    y_val_pred = melhor_modelo.predict(X_val)
    
    # Plotar resultados
    print("\n📊 Gerando visualizações...")
    plotar_matriz_confusao(y_val, y_val_pred)
    plotar_comparacao(resultados)
    
    # Salvar modelo
    os.makedirs('models', exist_ok=True)
    with open('models/best_model.pkl', 'wb') as f:
        pickle.dump(melhor_modelo, f)
    print("\n✓ Modelo salvo em 'models/best_model.pkl'")
    
    # Salvar resultados
    resultados_final = {
        'melhor_modelo': melhor_nome,
        'acuracia_validacao': float(resultados[melhor_nome]['val_acc']),
        'precisao': float(resultados[melhor_nome]['precision']),
        'recall': float(resultados[melhor_nome]['recall']),
        'todos_modelos': {
            nome: {
                'train_acc': float(res['train_acc']),
                'val_acc': float(res['val_acc']),
                'precision': float(res['precision']),
                'recall': float(res['recall'])
            }
            for nome, res in resultados.items()
        }
    }
    
    with open('results/final_results.json', 'w') as f:
        json.dump(resultados_final, f, indent=4)
    print("✓ Resultados salvos em 'results/final_results.json'")
    
    # Resumo final
    print("\n" + "="*60)
    print("📈 RESULTADOS FINAIS:")
    print("="*60)
    print(f"   Melhor Modelo: {melhor_nome}")
    print(f"   Acurácia de Validação: {resultados[melhor_nome]['val_acc']:.2f}%")
    print(f"   Precisão: {resultados[melhor_nome]['precision']:.4f}")
    print(f"   Recall: {resultados[melhor_nome]['recall']:.4f}")
    print("="*60)
    
    print("\n" + "="*60)
    print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("="*60)
    print("\n📁 Arquivos gerados:")
    print("   - models/best_model.pkl (modelo treinado)")
    print("   - results/confusion_matrix.png (matriz de confusão)")
    print("   - results/model_comparison.png (comparação de modelos)")
    print("   - results/final_results.json (resultados)")
    print("\n🎯 Próximo passo: Execute 'python test_model_simple.py' para testar o modelo")

if __name__ == "__main__":
    main()
