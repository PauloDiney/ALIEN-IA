"""
Script para baixar imagens de Aliens Xenomorfos e humanos da internet
Usa a biblioteca icrawler compatível com Python 3.13
"""

import os
import shutil
from pathlib import Path
from icrawler.builtin import BingImageCrawler, GoogleImageCrawler
import time

def criar_estrutura_pastas():
    """Cria a estrutura de pastas necessária"""
    pastas = [
        'temp_downloads/alien',
        'temp_downloads/human',
        'train/Alien',
        'train/No_alien',
        'validation/Alien',
        'validation/No_alien',
        'test/Alien',
        'test/No_alien'
    ]
    
    for pasta in pastas:
        os.makedirs(pasta, exist_ok=True)
        print(f"✓ Pasta criada/verificada: {pasta}")

def baixar_imagens_alien(quantidade=400):
    """Baixa imagens de Aliens Xenomorfos"""
    print("\n🔍 Baixando imagens de Aliens Xenomorfos...")
    
    termos_busca = [
        'xenomorph alien movie creature',
        'alien xenomorph ridley scott film',
        'xenomorph monster alien franchise',
        'alien creature xenomorph horror',
        'xenomorph bright light',
        'xenomorph clear image',
        'alien creature well lit',
        'xenomorph high quality photo'
    ]
    
    total_por_termo = quantidade // len(termos_busca)
    
    for i, termo in enumerate(termos_busca):
        try:
            print(f"\n   Baixando: {termo}...")
            crawler = BingImageCrawler(
                storage={'root_dir': f'temp_downloads/alien/batch_{i}'}
            )
            crawler.crawl(
                keyword=termo,
                max_num=total_por_termo,
                min_size=(200, 200),
                max_size=None
            )
            print(f"   ✓ Concluído: {termo}")
            time.sleep(2)  # Pausa entre buscas
        except Exception as e:
            print(f"   ⚠ Erro ao baixar '{termo}': {e}")

def baixar_imagens_humanos(quantidade=400):
    """Baixa imagens de humanos"""
    print("\n🔍 Baixando imagens de humanos...")
    
    termos_busca = [
        'human face portrait photo',
        'person full body photograph',
        'people portrait photography',
        'human photo realistic',
        'human face shadow',
        'human low light portrait',
        'person silhouette portrait',
        'dark portrait human',
        'dramatic lighting human face'
    ]
    
    total_por_termo = quantidade // len(termos_busca)
    
    for i, termo in enumerate(termos_busca):
        try:
            print(f"\n   Baixando: {termo}...")
            crawler = BingImageCrawler(
                storage={'root_dir': f'temp_downloads/human/batch_{i}'}
            )
            crawler.crawl(
                keyword=termo,
                max_num=total_por_termo,
                min_size=(200, 200),
                max_size=None
            )
            print(f"   ✓ Concluído: {termo}")
            time.sleep(2)  # Pausa entre buscas
        except Exception as e:
            print(f"   ⚠ Erro ao baixar '{termo}': {e}")

def coletar_imagens(pasta_base):
    """Coleta todas as imagens de uma pasta e subpastas"""
    imagens = []
    extensoes = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    
    for root, dirs, files in os.walk(pasta_base):
        for file in files:
            if file.lower().endswith(extensoes):
                imagens.append(os.path.join(root, file))
    
    return imagens

def organizar_imagens():
    """Organiza as imagens baixadas nas pastas corretas"""
    print("\n📁 Organizando imagens baixadas...")
    
    # Coletar imagens
    alien_images = coletar_imagens('temp_downloads/alien')
    human_images = coletar_imagens('temp_downloads/human')
    
    print(f"📊 Total de imagens de aliens encontradas: {len(alien_images)}")
    print(f"📊 Total de imagens de humanos encontradas: {len(human_images)}")
    
    # Distribuir imagens (70% treino, 20% validação, 10% teste)
    def distribuir_imagens(imagens, classe):
        if not imagens:
            print(f"⚠ Nenhuma imagem encontrada para {classe}")
            return
            
        total = len(imagens)
        train_count = int(total * 0.7)
        val_count = int(total * 0.2)
        
        sucesso = 0
        for i, img in enumerate(imagens):
            try:
                if i < train_count:
                    destino = f'train/{classe}'
                elif i < train_count + val_count:
                    destino = f'validation/{classe}'
                else:
                    destino = f'test/{classe}'
                
                extensao = os.path.splitext(img)[1]
                novo_nome = f'{classe}_{i:04d}{extensao}'
                dest_path = os.path.join(destino, novo_nome)
                
                shutil.copy2(img, dest_path)
                sucesso += 1
            except Exception as e:
                print(f"⚠ Erro ao copiar {os.path.basename(img)}: {e}")
        
        print(f"✓ Distribuídas {sucesso}/{len(imagens)} imagens de {classe}")
    
    distribuir_imagens(alien_images, 'Alien')
    distribuir_imagens(human_images, 'No_alien')

def limpar_temporarios():
    """Remove arquivos temporários"""
    print("\n🧹 Limpando arquivos temporários...")
    try:
        if os.path.exists('temp_downloads'):
            shutil.rmtree('temp_downloads')
            print("✓ Arquivos temporários removidos")
    except Exception as e:
        print(f"⚠ Erro ao limpar temporários: {e}")

def contar_imagens_finais():
    """Conta e exibe o total de imagens organizadas"""
    print("\n" + "="*60)
    print("📊 ESTATÍSTICAS FINAIS:")
    print("="*60)
    
    pastas = [
        'train/Alien',
        'train/No_alien',
        'validation/Alien',
        'validation/No_alien',
        'test/Alien',
        'test/No_alien'
    ]
    
    for pasta in pastas:
        if os.path.exists(pasta):
            count = len([f for f in os.listdir(pasta) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))])
            print(f"   {pasta}: {count} imagens")

def main():
    print("=" * 60)
    print("🚀 INICIANDO DOWNLOAD DE DATASET ALIEN vs HUMANO")
    print("=" * 60)
    print("\n⚠ AVISO: O download pode levar vários minutos...")
    print("⚠ Certifique-se de ter conexão estável com a internet\n")
    
    # Criar estrutura
    criar_estrutura_pastas()
    
    # Baixar imagens (agora com mais variedade!)
    baixar_imagens_alien(quantidade=400)
    baixar_imagens_humanos(quantidade=400)
    
    # Organizar
    organizar_imagens()
    
    # Estatísticas
    contar_imagens_finais()
    
    # Limpar
    limpar_temporarios()
    
    print("\n" + "="*60)
    print("✅ DOWNLOAD E ORGANIZAÇÃO CONCLUÍDOS!")
    print("="*60)
    print("\n📂 Estrutura criada:")
    print("   - train/Alien e train/No_alien (70% das imagens)")
    print("   - validation/Alien e validation/No_alien (20% das imagens)")
    print("   - test/Alien e test/No_alien (10% das imagens)")
    print("\n🎯 Próximo passo: Execute 'python train_model.py' para treinar o modelo")

if __name__ == "__main__":
    main()
