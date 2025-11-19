"""
Script para treinar um modelo CNN para classificar Alien Xenomorfo vs Humano
Usa PyTorch para criar e treinar uma rede neural convolucional
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import json
from tqdm import tqdm

# Configurações
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
        
        num_imagens = len([f for f in os.listdir(pasta) if f.endswith(('.jpg', '.png', '.jpeg'))])
        print(f"   ✓ {pasta}: {num_imagens} imagens")
    
    return True

def criar_data_loaders():
    """Cria os data loaders com data augmentation"""
    print("\n📊 Criando data loaders com augmentação...")
    
    # Transformações para treino (com augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Transformações para validação (sem augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Criar datasets
    train_dataset = datasets.ImageFolder('train', transform=train_transform)
    val_dataset = datasets.ImageFolder('validation', transform=val_transform)
    
    # Criar data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"\n✓ Classes: {train_dataset.classes}")
    print(f"✓ Mapeamento: {train_dataset.class_to_idx}")
    print(f"✓ Total de imagens de treino: {len(train_dataset)}")
    print(f"✓ Total de imagens de validação: {len(val_dataset)}")
    
    return train_loader, val_loader, train_dataset.classes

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
        
        self.fc3 = nn.Linear(256, 2)  # 2 classes: Alien, No_alien
        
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

def criar_modelo():
    """Cria o modelo CNN"""
    print("\n🏗️ Construindo modelo CNN...")
    
    model = AlienClassifierCNN().to(DEVICE)
    
    # Contar parâmetros
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📋 Resumo do modelo:")
    print(f"   Dispositivo: {DEVICE}")
    print(f"   Total de parâmetros: {total_params:,}")
    print(f"   Parâmetros treináveis: {trainable_params:,}")
    
    return model

def treinar_epoca(model, loader, criterion, optimizer, device):
    """Treina uma época"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Treinando', leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{running_loss/total:.4f}', 'acc': f'{100.*correct/total:.2f}%'})
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validar_epoca(model, loader, criterion, device):
    """Valida uma época"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validando', leave=False)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': f'{running_loss/total:.4f}', 'acc': f'{100.*correct/total:.2f}%'})
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def plotar_historico(history):
    """Plota gráficos do histórico de treinamento"""
    print("\n📊 Gerando gráficos de treinamento...")
    
    # Criar pasta para resultados
    os.makedirs('results', exist_ok=True)
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    # Gráfico de acurácia e perda
    plt.figure(figsize=(14, 5))
    
    # Acurácia
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history['train_acc'], 'b-', label='Treino', linewidth=2)
    plt.plot(epochs_range, history['val_acc'], 'r-', label='Validação', linewidth=2)
    plt.title('Acurácia do Modelo', fontsize=14, fontweight='bold')
    plt.xlabel('Época')
    plt.ylabel('Acurácia (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Perda
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history['train_loss'], 'b-', label='Treino', linewidth=2)
    plt.plot(epochs_range, history['val_loss'], 'r-', label='Validação', linewidth=2)
    plt.title('Perda do Modelo', fontsize=14, fontweight='bold')
    plt.xlabel('Época')
    plt.ylabel('Perda')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
    print("✓ Gráficos salvos em 'results/training_history.png'")
    
    # Salvar histórico em JSON
    with open('results/training_history.json', 'w') as f:
        json.dump(history, f, indent=4)
    print("✓ Histórico salvo em 'results/training_history.json'")

def avaliar_modelo(model, val_loader, device):
    """Avalia o modelo no conjunto de validação"""
    print("\n🎯 Avaliando modelo...")
    
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * correct / total
    
    # Calcular precisão e recall manualmente
    true_positives = sum((p == 1 and l == 1) for p, l in zip(all_preds, all_labels))
    false_positives = sum((p == 1 and l == 0) for p, l in zip(all_preds, all_labels))
    false_negatives = sum((p == 0 and l == 1) for p, l in zip(all_preds, all_labels))
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    
    print("\n" + "="*60)
    print("📈 RESULTADOS FINAIS:")
    print("="*60)
    print(f"   Acurácia de Validação: {accuracy:.2f}%")
    print(f"   Precisão: {precision:.4f}")
    print(f"   Recall: {recall:.4f}")
    print("="*60)
    
    # Salvar resultados
    resultados = {
        'val_accuracy': accuracy,
        'val_precision': precision,
        'val_recall': recall
    }
    
    with open('results/final_results.json', 'w') as f:
        json.dump(resultados, f, indent=4)
    print("\n✓ Resultados salvos em 'results/final_results.json'")
    
    return accuracy

def main():
    print("=" * 60)
    print("🚀 INICIANDO TREINAMENTO - ALIEN vs HUMANO")
    print("=" * 60)
    
    # Verificar dataset
    if not verificar_dataset():
        return
    
    # Criar data loaders
    train_loader, val_loader, classes = criar_data_loaders()
    
    # Criar modelo
    model = criar_modelo()
    
    # Definir loss e optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    # Criar pasta para modelos
    os.makedirs('models', exist_ok=True)
    
    # Histórico de treinamento
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    patience = 10
    patience_counter = 0
    
    print("\n" + "="*60)
    print("🏋️ INICIANDO TREINAMENTO...")
    print("="*60)
    
    # Loop de treinamento
    for epoch in range(1, EPOCHS + 1):
        print(f"\n📍 Época {epoch}/{EPOCHS}")
        
        # Treinar
        train_loss, train_acc = treinar_epoca(model, train_loader, criterion, optimizer, DEVICE)
        
        # Validar
        val_loss, val_acc = validar_epoca(model, val_loader, criterion, DEVICE)
        
        # Atualizar learning rate
        scheduler.step(val_loss)
        
        # Salvar histórico
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"   Treino     - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"   Validação  - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        
        # Salvar melhor modelo
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'models/best_model.pth')
            print(f"   ✓ Melhor modelo salvo! (Acc: {best_val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n⚠ Early stopping após {patience} épocas sem melhora")
            break
    
    # Carregar melhor modelo
    model.load_state_dict(torch.load('models/best_model.pth'))
    
    # Plotar histórico
    plotar_historico(history)
    
    # Avaliar modelo
    avaliar_modelo(model, val_loader, DEVICE)
    
    # Salvar modelo final
    torch.save(model.state_dict(), 'models/final_model.pth')
    print("\n✓ Modelo final salvo em 'models/final_model.pth'")
    
    print("\n" + "="*60)
    print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("="*60)
    print("\n📁 Arquivos gerados:")
    print("   - models/best_model.pth (melhor modelo)")
    print("   - models/final_model.pth (modelo final)")
    print("   - results/training_history.png (gráficos)")
    print("   - results/training_history.json (histórico)")
    print("   - results/final_results.json (resultados)")
    print("\n🎯 Próximo passo: Execute 'python test_model.py' para testar o modelo")

if __name__ == "__main__":
    main()
