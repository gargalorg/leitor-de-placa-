#!/usr/bin/env python3
# -*- coding: utf-8 -*-
 
"""
🚗 LEITOR DE PLACAS VEICULARES 🚗
 
Sistema completo de leitura de placas usando OpenCV e Tesseract OCR
 
Uso:
    python leitor_placas.py              # Usar câmera
    python leitor_placas.py imagem.jpg   # Processar imagem
 
Controles (câmera):
    q  - Sair
    s  - Salvar screenshot
"""
 
import cv2
import pytesseract
import numpy as np
import sys
import os
from datetime import datetime
 
# ============================================================================
# 🔧 CONFIGURAÇÕES
# ============================================================================
 
TAMANHO_MINIMO_PLACA = 500          # Área mínima (pixels²)
RAZAO_ASPECTO_MIN = 1.5             # Placas são alongadas
RAZAO_ASPECTO_MAX = 6.0             # Razão máxima
CONFIANCA_MINIMA = 0.5              # Confiança mínima (0-1)
 
# ============================================================================
# 📦 CLASSE PRINCIPAL
# ============================================================================
 
class LeitorDePlacas:
    """
    Classe para detectar e ler placas veiculares
    
    Atributos:
        use_camera (int): índice da câmera (0 = padrão)
        cascade (CascadeClassifier): detector de cascata
    """
    
    def __init__(self, camera_index=0):
        """
        Inicializa o leitor de placas
        
        Args:
            camera_index (int): qual câmera usar (0 = padrão)
        """
        self.camera_index = camera_index
        
        # Carregar detector de placas
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
        )
        
        # Verificar se o Tesseract está instalado
        try:
            pytesseract.pytesseract.get_tesseract_version()
        except pytesseract.TesseractNotFoundError:
            print("❌ ERRO: Tesseract OCR não está instalado!")
            print("   Veja as instruções em SETUP_COMPLETO.md")
            sys.exit(1)
    
    # ========================================================================
    # 🔍 DETECÇÃO
    # ========================================================================
    
    def preprocessar_imagem(self, imagem):
        """
        Melhora a qualidade da imagem para detecção
        
        Args:
            imagem (numpy.ndarray): imagem BGR do OpenCV
            
        Returns:
            numpy.ndarray: imagem processada em escala de cinza
        """
        # Converter para escala de cinza
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        
        # Aumentar contraste (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contraste = clahe.apply(cinza)
        
        # Reduzir ruído mantendo bordas
        denoised = cv2.bilateralFilter(contraste, 11, 17, 17)
        
        return denoised
    
    def detectar_placas_cascade(self, imagem):
        """
        Detecta placas usando Cascade Classifier
        
        Args:
            imagem (numpy.ndarray): imagem BGR
            
        Returns:
            list: lista com dicts contendo 'regiao', 'coords', 'confianca'
        """
        cinza = self.preprocessar_imagem(imagem)
        
        # Detectar
        deteccoes = self.cascade.detectMultiScale(cinza, 1.1, 4)
        
        resultados = []
        for (x, y, w, h) in deteccoes:
            regiao = imagem[y:y+h, x:x+w]
            
            resultados.append({
                'regiao': regiao,
                'coords': (x, y, w, h),
                'confianca': CONFIANCA_MINIMA
            })
        
        return resultados
    
    def detectar_placas_contornos(self, imagem):
        """
        Detecta placas analisando contornos (método alternativo)
        
        Args:
            imagem (numpy.ndarray): imagem BGR
            
        Returns:
            list: lista com dicts contendo 'regiao', 'coords', 'confianca'
        """
        cinza = self.preprocessar_imagem(imagem)
        
        # Threshold (preto e branco)
        _, limiar = cv2.threshold(cinza, 150, 255, cv2.THRESH_BINARY)
        
        # Operações morfológicas
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        fechado = cv2.morphologyEx(limiar, cv2.MORPH_CLOSE, kernel, iterations=2)
        aberto = cv2.morphologyEx(fechado, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Encontrar contornos
        contornos, _ = cv2.findContours(aberto, cv2.RETR_TREE, 
                                        cv2.CHAIN_APPROX_SIMPLE)
        
        resultados = []
        for contorno in contornos:
            x, y, w, h = cv2.boundingRect(contorno)
            
            # Filtrar por tamanho e formato de placa
            razao = w / h if h > 0 else 0
            area = w * h
            
            if RAZAO_ASPECTO_MIN < razao < RAZAO_ASPECTO_MAX \
               and area > TAMANHO_MINIMO_PLACA:
                
                regiao = imagem[y:y+h, x:x+w]
                resultados.append({
                    'regiao': regiao,
                    'coords': (x, y, w, h),
                    'confianca': 0.6
                })
        
        return resultados
    
    # ========================================================================
    # 🔤 OCR (Leitura de Texto)
    # ========================================================================
    
    def ler_placa(self, regiao_placa):
        """
        Lê o texto da placa usando OCR
        
        Args:
            regiao_placa (numpy.ndarray): região da imagem com a placa
            
        Returns:
            str: texto lido da placa
        """
        # Converter para escala de cinza
        cinza = cv2.cvtColor(regiao_placa, cv2.COLOR_BGR2GRAY)
        
        # Threshold
        _, limiar = cv2.threshold(cinza, 127, 255, cv2.THRESH_BINARY)
        
        # Redimensionar se muito pequeno
        altura = limiar.shape[0]
        if altura < 20:
            escala = 20 / altura
            largura_nova = int(limiar.shape[1] * escala)
            limiar = cv2.resize(limiar, (largura_nova, 20), 
                               interpolation=cv2.INTER_CUBIC)
        
        # Executar OCR
        # Tesseract em modo 8: reconhecer linha única de texto
        config = r'--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        
        try:
            texto = pytesseract.image_to_string(limiar, config=config)
            texto = texto.strip().upper()
            return texto
        except Exception as e:
            print(f"❌ Erro no OCR: {e}")
            return ""
    
    # ========================================================================
    # 🎬 PROCESSAMENTO DE FRAMES
    # ========================================================================
    
    def processar_frame(self, frame):
        """
        Processa um frame e retorna as placas detectadas e lidas
        
        Args:
            frame (numpy.ndarray): imagem do frame
            
        Returns:
            list: lista com dicts contendo 'placa', 'coords', 'confianca'
        """
        # Tentar detecção com cascade
        candidatos = self.detectar_placas_cascade(frame)
        
        # Se não encontrou, tentar com contornos
        if not candidatos:
            candidatos = self.detectar_placas_contornos(frame)
        
        resultados = []
        
        for candidato in candidatos:
            # Ler texto da placa
            texto = self.ler_placa(candidato['regiao'])
            
            # Validar se é uma placa real (mínimo 6 caracteres)
            if texto and len(texto) >= 6:
                resultados.append({
                    'placa': texto,
                    'coords': candidato['coords'],
                    'confianca': candidato['confianca']
                })
        
        return resultados
    
    # ========================================================================
    # 📷 MODO CÂMERA
    # ========================================================================
    
    def rodar_camera(self, mostrar_preview=True):
        """
        Executa o programa em tempo real com a câmera
        
        Args:
            mostrar_preview (bool): mostrar vídeo com detecções
            
        Returns:
            list: histórico de placas detectadas
        """
        # Abrir câmera
        cap = cv2.VideoCapture(self.camera_index)
        
        if not cap.isOpened():
            print("❌ Erro: Não foi possível abrir a câmera!")
            return []
        
        print("✅ Câmera aberta")
        print("   Pressione 'q' para sair")
        print("   Pressione 's' para salvar screenshot")
        print()
        
        historico = []
        placas_vistas = set()  # Para evitar duplicatas
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("❌ Erro ao capturar frame")
                    break
                
                # Redimensionar para processar mais rápido
                frame_pequeno = cv2.resize(frame, (640, 480))
                frame_exibicao = frame_pequeno.copy()
                
                # Processar
                resultados = self.processar_frame(frame_pequeno)
                
                # Desenhar detecções
                for resultado in resultados:
                    x, y, w, h = resultado['coords']
                    placa = resultado['placa']
                    conf = resultado['confianca']
                    
                    # Desenhar retângulo verde
                    cv2.rectangle(frame_exibicao, (x, y), (x+w, y+h), 
                                 (0, 255, 0), 2)
                    
                    # Desenhar texto
                    texto_mostrado = f"{placa} ({conf:.0%})"
                    cv2.putText(frame_exibicao, texto_mostrado, (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # Registrar no histórico
                    if placa not in placas_vistas:
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        entrada = f"[{timestamp}] {placa}"
                        historico.append(entrada)
                        placas_vistas.add(placa)
                        
                        print(f"🚗 Placa detectada: {entrada}")
                
                # Mostrar preview
                if mostrar_preview:
                    cv2.imshow("Leitor de Placas", frame_exibicao)
                
                # Processar teclas
                tecla = cv2.waitKey(1) & 0xFF
                
                if tecla == ord('q'):  # Sair
                    break
                elif tecla == ord('s') and resultados:  # Salvar
                    nome_arquivo = f"placa_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(nome_arquivo, frame_pequeno)
                    print(f"💾 Screenshot salvo: {nome_arquivo}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        return historico
    
    # ========================================================================
    # 🖼️ MODO IMAGEM
    # ========================================================================
    
    def processar_imagem(self, caminho_imagem):
        """
        Processa uma imagem e salva resultado com marcações
        
        Args:
            caminho_imagem (str): caminho para a imagem
            
        Returns:
            list: placas detectadas, ou None se erro
        """
        # Verificar se arquivo existe
        if not os.path.exists(caminho_imagem):
            print(f"❌ Erro: Arquivo não encontrado: {caminho_imagem}")
            return None
        
        # Ler imagem
        imagem = cv2.imread(caminho_imagem)
        
        if imagem is None:
            print(f"❌ Erro: Não foi possível ler: {caminho_imagem}")
            return None
        
        print(f"📷 Processando: {caminho_imagem}")
        
        # Processar
        resultados = self.processar_frame(imagem)
        
        # Desenhar resultados na imagem
        imagem_marcada = imagem.copy()
        
        for resultado in resultados:
            x, y, w, h = resultado['coords']
            placa = resultado['placa']
            
            # Desenhar retângulo
            cv2.rectangle(imagem_marcada, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Desenhar texto
            cv2.putText(imagem_marcada, placa, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Salvar imagem com marcações
        nome_saida = caminho_imagem.replace('.jpg', '_marked.jpg') \
                                    .replace('.png', '_marked.png')
        
        cv2.imwrite(nome_saida, imagem_marcada)
        print(f"💾 Imagem salva: {nome_saida}")
        
        return resultados
 
 
# ============================================================================
# 🎯 PROGRAMA PRINCIPAL
# ============================================================================
 
def main():
    """Função principal"""
    
    print("\n" + "=" * 60)
    print("🚗 LEITOR DE PLACAS VEICULARES 🚗".center(60))
    print("=" * 60 + "\n")
    
    # Criar leitor
    leitor = LeitorDePlacas(camera_index=0)
    
    # Verificar argumentos
    if len(sys.argv) > 1:
        # Modo imagem
        caminho_imagem = sys.argv[1]
        resultados = leitor.processar_imagem(caminho_imagem)
        
        if resultados:
            print(f"\n✅ {len(resultados)} placa(s) detectada(s):\n")
            for i, resultado in enumerate(resultados, 1):
                print(f"   {i}. {resultado['placa']} " 
                      f"(confiança: {resultado['confianca']:.0%})")
        else:
            print("\n⚠️  Nenhuma placa detectada na imagem")
    else:
        # Modo câmera
        print("📹 Modo câmera em tempo real")
        print("-" * 60 + "\n")
        
        historico = leitor.rodar_camera(mostrar_preview=True)
        
        # Resumo
        print("\n" + "=" * 60)
        print(f"📊 RESUMO: {len(historico)} placa(s) detectada(s)")
        print("=" * 60)
        
        if historico:
            for entrada in historico:
                print(f"  {entrada}")
 
 
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⛔ Programa interrompido pelo usuário")
    except Exception as e:
        print(f"\n❌ Erro inesperado: {e}")
        sys.exit(1)

