"""
Script para extrair frames de vídeos dos filmes Alien
COM REVISÃO MANUAL para separar frames com aliens de frames com humanos
"""

import cv2
import os
from pathlib import Path
import shutil
from tqdm import tqdm

# Configurações
FRAMES_PER_SECOND = 1
MIN_FRAME_SIZE = (200, 200)

def criar_estrutura():
    """Cria estrutura de pastas"""
    pastas = [
        'videos',
        'extracted_frames_review/to_classify',
        'extracted_frames_review/alien',
        'extracted_frames_review/human',
        'extracted_frames_review/mixed_or_unclear'
    ]
    
    for pasta in pastas:
        os.makedirs(pasta, exist_ok=True)
    
    print("✓ Estrutura de pastas criada")
    print("\n📂 Instruções:")
    print("   1. Coloque seus vídeos (misturados) em: videos/")
    print("   2. Execute este script para extrair frames")
    print("   3. Revise e classifique manualmente os frames")
    print("   4. Execute novamente para integrar ao dataset\n")

def extrair_frames_video(video_path, output_folder, fps=1):
    """Extrai frames de um vídeo para revisão"""
    video_name = Path(video_path).stem
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Não foi possível abrir: {video_path}")
        return 0
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    duracao = total_frames / video_fps if video_fps > 0 else 0
    
    print(f"\n🎬 Processando: {video_name}")
    print(f"   Duração: {duracao:.1f}s | FPS: {video_fps:.1f}")
    
    frame_interval = int(video_fps / fps) if video_fps > 0 else 30
    frame_count = 0
    saved_count = 0
    
    pbar = tqdm(total=total_frames, desc=f"   Extraindo frames")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            height, width = frame.shape[:2]
            
            if width >= MIN_FRAME_SIZE[0] and height >= MIN_FRAME_SIZE[1]:
                output_path = os.path.join(
                    output_folder,
                    f'{video_name}_frame_{saved_count:04d}.jpg'
                )
                cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved_count += 1
        
        frame_count += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    
    print(f"   ✓ Extraídos {saved_count} frames")
    return saved_count

def processar_videos():
    """Processa todos os vídeos da pasta"""
    extensoes = ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm')
    
    if not os.path.exists('videos'):
        print("❌ Pasta 'videos' não encontrada!")
        return 0
    
    videos = [f for f in os.listdir('videos') if f.lower().endswith(extensoes)]
    
    if not videos:
        print("\n⚠ Nenhum vídeo encontrado em: videos/")
        return 0
    
    print(f"\n📹 Encontrados {len(videos)} vídeos")
    
    total_frames = 0
    for video in videos:
        video_path = os.path.join('videos', video)
        frames = extrair_frames_video(
            video_path, 
            'extracted_frames_review/to_classify',
            FRAMES_PER_SECOND
        )
        total_frames += frames
    
    return total_frames

def classificar_frames_interativo():
    """Modo interativo para classificar frames"""
    print("\n" + "="*60)
    print("👁️  CLASSIFICAÇÃO MANUAL DE FRAMES")
    print("="*60)
    print("\nVocê verá cada frame e deve classificá-lo:")
    print("   [A] - Tem ALIEN visível")
    print("   [H] - Tem apenas HUMANO(S)")
    print("   [M] - Misturado/Ambos/Não claro")
    print("   [S] - Pular este frame")
    print("   [Q] - Sair\n")
    
    to_classify = 'extracted_frames_review/to_classify'
    frames = [f for f in os.listdir(to_classify) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not frames:
        print("⚠ Nenhum frame para classificar")
        return
    
    print(f"Total de frames para classificar: {len(frames)}\n")
    
    stats = {'alien': 0, 'human': 0, 'mixed': 0, 'skipped': 0}
    
    for i, frame in enumerate(frames):
        frame_path = os.path.join(to_classify, frame)
        
        # Mostrar frame
        img = cv2.imread(frame_path)
        cv2.imshow(f'Frame {i+1}/{len(frames)} - Pressione A/H/M/S/Q', img)
        
        print(f"\n[{i+1}/{len(frames)}] {frame}")
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('a') or key == ord('A'):
                shutil.move(frame_path, f'extracted_frames_review/alien/{frame}')
                stats['alien'] += 1
                print("   → Classificado como ALIEN")
                break
            elif key == ord('h') or key == ord('H'):
                shutil.move(frame_path, f'extracted_frames_review/human/{frame}')
                stats['human'] += 1
                print("   → Classificado como HUMANO")
                break
            elif key == ord('m') or key == ord('M'):
                shutil.move(frame_path, f'extracted_frames_review/mixed_or_unclear/{frame}')
                stats['mixed'] += 1
                print("   → Marcado como MISTURADO/NÃO CLARO")
                break
            elif key == ord('s') or key == ord('S'):
                stats['skipped'] += 1
                print("   → Pulado")
                break
            elif key == ord('q') or key == ord('Q'):
                cv2.destroyAllWindows()
                print("\n⏹️  Classificação interrompida pelo usuário")
                print_stats(stats, i+1)
                return
        
        cv2.destroyAllWindows()
    
    print("\n✅ Classificação concluída!")
    print_stats(stats, len(frames))

def print_stats(stats, total):
    """Imprime estatísticas da classificação"""
    print("\n" + "="*60)
    print("📊 ESTATÍSTICAS:")
    print("="*60)
    print(f"   Frames com ALIEN: {stats['alien']}")
    print(f"   Frames com HUMANO: {stats['human']}")
    print(f"   Frames misturados/não claros: {stats['mixed']}")
    print(f"   Frames pulados: {stats['skipped']}")
    print(f"   Total processado: {total}")

def integrar_ao_dataset():
    """Integra frames classificados ao dataset"""
    print("\n📁 Integrando frames classificados ao dataset...")
    
    def copiar_frames(origem, destino_classe):
        if not os.path.exists(origem):
            return 0
            
        frames = [f for f in os.listdir(origem) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not frames:
            return 0
        
        total = len(frames)
        train_count = int(total * 0.7)
        val_count = int(total * 0.2)
        
        sucesso = 0
        for i, frame in enumerate(frames):
            try:
                if i < train_count:
                    destino = f'train/{destino_classe}'
                elif i < train_count + val_count:
                    destino = f'validation/{destino_classe}'
                else:
                    destino = f'test/{destino_classe}'
                
                os.makedirs(destino, exist_ok=True)
                
                timestamp = int(os.path.getmtime(os.path.join(origem, frame)))
                novo_nome = f'video_{destino_classe}_{timestamp}_{i:04d}.jpg'
                
                shutil.copy2(
                    os.path.join(origem, frame),
                    os.path.join(destino, novo_nome)
                )
                sucesso += 1
            except Exception as e:
                print(f"⚠ Erro ao copiar {frame}: {e}")
        
        return sucesso
    
    alien_frames = copiar_frames('extracted_frames_review/alien', 'Alien')
    human_frames = copiar_frames('extracted_frames_review/human', 'No_alien')
    
    print(f"   ✓ {alien_frames} frames de aliens adicionados")
    print(f"   ✓ {human_frames} frames de humanos adicionados")
    
    return alien_frames, human_frames

def main():
    print("=" * 60)
    print("🎬 EXTRAÇÃO DE FRAMES COM CLASSIFICAÇÃO MANUAL")
    print("=" * 60)
    
    criar_estrutura()
    
    # Verificar se há frames para classificar
    to_classify = 'extracted_frames_review/to_classify'
    frames_pendentes = len([f for f in os.listdir(to_classify) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists(to_classify) else 0
    
    if frames_pendentes > 0:
        print(f"\n📋 Há {frames_pendentes} frames aguardando classificação")
        resposta = input("Deseja classificá-los agora? (s/n): ").strip().lower()
        
        if resposta in ['s', 'sim', 'y', 'yes']:
            classificar_frames_interativo()
    
    # Verificar se há vídeos novos para processar
    videos = [f for f in os.listdir('videos') 
              if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'))] if os.path.exists('videos') else []
    
    if videos:
        print(f"\n📹 Há {len(videos)} vídeos na pasta 'videos/'")
        resposta = input("Deseja extrair frames deles? (s/n): ").strip().lower()
        
        if resposta in ['s', 'sim', 'y', 'yes']:
            total = processar_videos()
            print(f"\n✓ {total} frames extraídos para 'extracted_frames_review/to_classify/'")
            print("\n📋 Execute este script novamente para classificá-los!")
    
    # Verificar se há frames classificados para integrar
    alien_classificados = len([f for f in os.listdir('extracted_frames_review/alien') 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists('extracted_frames_review/alien') else 0
    human_classificados = len([f for f in os.listdir('extracted_frames_review/human') 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists('extracted_frames_review/human') else 0
    
    if alien_classificados > 0 or human_classificados > 0:
        print(f"\n📊 Frames classificados: {alien_classificados} aliens, {human_classificados} humanos")
        resposta = input("Deseja integrar ao dataset? (s/n): ").strip().lower()
        
        if resposta in ['s', 'sim', 'y', 'yes']:
            integrar_ao_dataset()
            print("\n✅ Frames integrados ao dataset!")
            print("🎯 Execute 'python train_model_simple.py' para retreinar")

if __name__ == "__main__":
    main()
