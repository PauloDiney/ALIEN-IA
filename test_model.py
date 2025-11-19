"""
Script para testar o modelo treinado com novas imagens
Carrega o modelo salvo e faz predições em imagens individuais
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# Configurações
IMG_SIZE = 224
MODEL_PATH = 'models/best_model.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Definir a mesma arquitetura do modelo
class AlienClassifierCNN(nn.Module):
    """Modelo CNN para classificação Alien vs Humano"""
    def __init__(self):
        super(AlienClassifierCNN, self).__init__()
        
        # Bloco 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Bloco 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Bloco 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Bloco 4
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Camadas densas
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn6 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(0.5)
        
        self.fc3 = nn.Linear(256, 2)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Bloco 1
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        # Bloco 2
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        # Bloco 3
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        # Bloco 4
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Camadas densas
        x = self.dropout1(self.relu(self.bn5(self.fc1(x))))
        x = self.dropout2(self.relu(self.bn6(self.fc2(x))))
        x = self.fc3(x)
        
        return x

def carregar_modelo():
    """Carrega o modelo treinado"""
    print("🔄 Carregando modelo...")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ERRO: Modelo não encontrado em '{MODEL_PATH}'")
        print("Execute primeiro o script train_model.py")
        return None
    
    model = AlienClassifierCNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    
    print("✓ Modelo carregado com sucesso!")
    print(f"✓ Dispositivo: {DEVICE}")
    return model

def preprocessar_imagem(caminho_imagem):
    """Preprocessa uma imagem para predição"""
    try:
        # Transformações
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Carregar imagem
        img = Image.open(caminho_imagem).convert('RGB')
        img_tensor = transform(img).unsqueeze(0)
        
        return img, img_tensor
    except Exception as e:
        print(f"❌ Erro ao carregar imagem: {e}")
        return None, None

def prever_imagem(model, caminho_imagem, mostrar=True):
    """Faz predição em uma única imagem"""
    print(f"\n🔍 Analisando: {os.path.basename(caminho_imagem)}")
    
    # Carregar e preprocessar
    img_original, img_tensor = preprocessar_imagem(caminho_imagem)
    
    if img_tensor is None:
        return None
    
    # Fazer predição
    img_tensor = img_tensor.to(DEVICE)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        predicted_class = outputs.argmax(1).item()
        confidence = probabilities[0][predicted_class].item() * 100
    
    # Interpretar resultado
    # 0 = Alien, 1 = No_alien (Humano)
    classes = ['👽 ALIEN XENOMORFO', '👤 HUMANO']
    classe = classes[predicted_class]
    
    print(f"   Resultado: {classe}")
    print(f"   Confiança: {confidence:.2f}%")
    
    # Mostrar imagem
    if mostrar:
        plt.figure(figsize=(8, 6))
        plt.imshow(img_original)
        plt.title(f"{classe}\nConfiança: {confidence:.2f}%", fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    return {
        'classe': classe,
        'confianca': confidence,
        'classe_id': predicted_class
    }

def testar_pasta(model, caminho_pasta):
    """Testa todas as imagens em uma pasta"""
    print(f"\n📁 Testando imagens em: {caminho_pasta}")
    
    if not os.path.exists(caminho_pasta):
        print(f"❌ Pasta não encontrada: {caminho_pasta}")
        return
    
    extensoes = ('.jpg', '.jpeg', '.png', '.bmp')
    imagens = [f for f in os.listdir(caminho_pasta) if f.lower().endswith(extensoes)]
    
    if not imagens:
        print("❌ Nenhuma imagem encontrada na pasta")
        return
    
    print(f"✓ Encontradas {len(imagens)} imagens\n")
    
    resultados = []
    for img_nome in imagens:
        caminho = os.path.join(caminho_pasta, img_nome)
        resultado = prever_imagem(model, caminho, mostrar=False)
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

def modo_interativo(model):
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
            prever_imagem(model, caminho, mostrar=True)
        elif os.path.isdir(caminho):
            testar_pasta(model, caminho)
        else:
            print("❌ Caminho inválido\n")

def main():
    print("=" * 60)
    print("🔮 TESTADOR DE MODELO - ALIEN vs HUMANO")
    print("=" * 60)
    
    # Carregar modelo
    model = carregar_modelo()
    if model is None:
        return
    
    # Verificar se existem imagens de teste
    if os.path.exists('test') and os.path.isdir('test'):
        print("\n📂 Pasta 'test' encontrada!")
        resposta = input("Deseja testar as imagens da pasta 'test'? (s/n): ").strip().lower()
        
        if resposta in ['s', 'sim', 'y', 'yes']:
            if os.path.exists('test/Alien'):
                print("\n--- Testando Aliens ---")
                testar_pasta(model, 'test/Alien')
            
            if os.path.exists('test/No_alien'):
                print("\n--- Testando Humanos ---")
                testar_pasta(model, 'test/No_alien')
    
    # Modo interativo
    modo_interativo(model)
    
    print("\n✅ Testes concluídos!")

if __name__ == "__main__":
    main()
