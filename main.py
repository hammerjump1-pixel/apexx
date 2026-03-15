"""
main.py — Orquestrador principal do Red Bull Apex Squat Analyzer.

Máquina de estados:
    WAITING → COUNTDOWN → FRONT → TRANSITION → SIDE → RESULT → WAITING

Responsabilidades:
- Inicializar câmera, MediaPipe, HUD, Scorer, Ranking e Audio
- Executar o loop principal de captura e renderização (alvo: 30fps)
- Gerenciar transições de estado com temporização
- Capturar eventos de teclado (R = reset ranking, Q/ESC = encerrar)
"""

from __future__ import annotations

import sys
import time
import threading

import cv2
import numpy as np
import pygame

from pose_detector import PoseDetector, RepCounter
from scorer       import Scorer
from hud          import HUD
from ranking      import Ranking
from audio        import Audio

# ---------------------------------------------------------------------------
# Estados da máquina
# ---------------------------------------------------------------------------
WAITING    = 'waiting'
COUNTDOWN  = 'countdown'
FRONT      = 'front'
TRANSITION = 'transition'
SIDE       = 'side'
RESULT     = 'result'

# ---------------------------------------------------------------------------
# Configurações de janela e câmera
# ---------------------------------------------------------------------------
CAM_W,  CAM_H  = 1280, 720    # DroidCam envia landscape 1280x720
# Frame após rotação CW: 720x1280 (portrait 9:16)
FRAME_W, FRAME_H = 720, 1280
TARGET_FPS       = 30

# WIN_W e WIN_H são calculados em main() após detectar resolução do monitor

# Durações em segundos
DUR_PESSOA_DETECTADA = 2.0   # tempo de presença para sair do WAITING
DUR_COUNTDOWN        = 3.0   # tela de contagem antes do FRONT
DUR_TRANSITION       = 2.0   # animação "VIRE DE LADO"
DUR_RESULT           = 5.0   # exibição do resultado normal
DUR_RESULT_APEX      = 8.0   # exibição do resultado Apex Achieved

REPS_POR_FASE = 2            # número de reps exigidas em cada fase


# ---------------------------------------------------------------------------
# Auxiliares de câmera
# ---------------------------------------------------------------------------

def abrir_camera() -> cv2.VideoCapture:
    """
    Abre o DroidCam via USB no índice 1 com CAP_MSMF (portrait 1080x1920).

    Encerra o processo com mensagem clara se a câmera não puder ser aberta.
    """
    cap = cv2.VideoCapture(1, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("ERRO: Câmera não encontrada no índice 1 (CAP_MSMF).")
        print("Verifique se o DroidCam está ativo e conectado via USB.")
        sys.exit(1)
    print("Câmera encontrada no índice 1 (CAP_MSMF).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1080)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1920)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Câmera aberta: {real_w}x{real_h}")
    return cap


# ---------------------------------------------------------------------------
# Renderização para a janela pygame
# ---------------------------------------------------------------------------

def cv2_para_pygame(frame: np.ndarray) -> pygame.Surface:
    """Converte frame BGR do OpenCV para Surface RGB do pygame."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (WIN_W, WIN_H))
    # pygame espera (width, height, channels) com eixo transposto
    surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    return surface


# ---------------------------------------------------------------------------
# Telas de estado simples (sem landmarks)
# ---------------------------------------------------------------------------

def _tela_texto(
    frame: np.ndarray,
    linhas: list[tuple[str, float, tuple]],
    fundo: tuple = (10, 10, 20),
) -> np.ndarray:
    """
    Renderiza um frame de fundo sólido com linhas de texto centralizadas.

    Parâmetros:
        frame:  frame base (apenas shape é usado; não é modificado)
        linhas: lista de (texto, escala_fonte, cor_BGR)
        fundo:  cor de fundo BGR
    """
    h, w = frame.shape[:2]
    tela = np.full_like(frame, fundo, dtype=np.uint8)
    fonte = cv2.FONT_HERSHEY_DUPLEX
    n = len(linhas)

    for i, (texto, escala, cor) in enumerate(linhas):
        (tw, th), _ = cv2.getTextSize(texto, fonte, escala, 2)
        # Distribui as linhas verticalmente ao redor do centro
        offset_y = int((i - n / 2 + 0.5) * (th + 30))
        x = (w - tw) // 2
        y = h // 2 + offset_y + th // 2
        cv2.putText(tela, texto, (x, y), fonte, escala, cor, 2, cv2.LINE_AA)

    return tela


# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------

def main() -> None:
    # ---- Inicialização ------------------------------------------------
    global WIN_W, WIN_H
    pygame.init()

    # Detecta resolução do monitor e escala o frame portrait para caber
    info = pygame.display.Info()
    MONITOR_W, MONITOR_H = info.current_w, info.current_h
    escala = min(MONITOR_W / FRAME_W, MONITOR_H / FRAME_H)
    WIN_W  = int(FRAME_W * escala)
    WIN_H  = int(FRAME_H * escala)
    print(f"Monitor: {MONITOR_W}x{MONITOR_H} → Janela: {WIN_W}x{WIN_H} (escala {escala:.2f})")

    tela_pygame = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("RED BULL APEX")

    cap      = abrir_camera()
    detector = PoseDetector(min_detection_confidence=0.7)
    scorer   = Scorer()
    hud      = HUD()
    ranking  = Ranking()
    audio    = Audio()
    contador = RepCounter()

    relogio  = pygame.time.Clock()

    # ---- Variáveis de estado ------------------------------------------
    estado           = WAITING
    t_estado         = time.time()          # timestamp de entrada no estado atual
    t_pessoa         = 0.0                  # quanto tempo pessoa está no frame
    lado_dominante   = 'right'              # atualizado na transição para SIDE
    score_resultado  = {}                   # resultado final da sessão
    frame_resultado  = None                 # melhor frame para tela de resultado
    posicao_ranking  = 0
    dt               = 1 / TARGET_FPS      # delta de tempo entre frames
    ultimo_frame     = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)

    def mudar_estado(novo: str) -> None:
        nonlocal estado, t_estado
        estado   = novo
        t_estado = time.time()

    def tempo_no_estado() -> float:
        return time.time() - t_estado

    # ---- Loop principal -----------------------------------------------
    rodando = True
    while rodando:

        # -- Eventos pygame --------------------------------------------
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                rodando = False

            elif evento.type == pygame.KEYDOWN:
                if evento.key in (pygame.K_q, pygame.K_ESCAPE):
                    rodando = False

                elif evento.key == pygame.K_r:
                    ranking.reset()
                    print("Ranking resetado.")

        # -- Captura de frame ------------------------------------------
        ret, frame_raw = cap.read()
        if not ret:
            frame_raw = ultimo_frame.copy()
        else:
            ultimo_frame = frame_raw.copy()

        frame = cv2.rotate(frame_raw, cv2.ROTATE_90_CLOCKWISE)
        frame = cv2.resize(frame, (WIN_W, WIN_H))
        frame_height, frame_width = frame.shape[:2]
        h, w = frame_height, frame_width

        # -- Detecção de pose ------------------------------------------
        landmarks = detector.process_frame(frame)

        # ==============================================================
        # Máquina de estados
        # ==============================================================

        # ---- WAITING -------------------------------------------------
        if estado == WAITING:
            # Instrução no telão
            frame = _tela_texto(frame, [
                ("RED BULL APEX",                2.0, (0, 50, 200)),
                ("POSICIONE-SE NA",              1.2, (255, 255, 255)),
                ("FRENTE DA CAMERA",             1.2, (255, 255, 255)),
                ("e aguarde o inicio",           0.7, (150, 150, 150)),
            ])

            # Exibe ranking no rodapé
            hud.draw_ranking(frame, ranking.get_ranking())

            if landmarks is not None:
                t_pessoa += dt
                if t_pessoa >= DUR_PESSOA_DETECTADA:
                    t_pessoa = 0.0
                    # Reinicia módulos para nova sessão
                    scorer.reset()
                    contador.reset()
                    mudar_estado(COUNTDOWN)
            else:
                t_pessoa = max(0.0, t_pessoa - dt)  # decaimento gradual

        # ---- COUNTDOWN -----------------------------------------------
        elif estado == COUNTDOWN:
            segundos_restantes = max(0, int(DUR_COUNTDOWN - tempo_no_estado()) + 1)
            frame = _tela_texto(frame, [
                ("PREPARE-SE!",         1.5, (0, 191, 255)),
                (str(segundos_restantes), 5.0, (255, 255, 255)),
                ("agachamentos frontais", 0.7, (150, 150, 150)),
            ])

            # Dispara countdown apenas uma vez (no primeiro frame do estado)
            if tempo_no_estado() < 0.1:
                threading.Thread(
                    target=audio.play_countdown,
                    args=(3,),
                    daemon=True,
                ).start()

            if tempo_no_estado() >= DUR_COUNTDOWN:
                mudar_estado(FRONT)

        # ---- FRONT ---------------------------------------------------
        elif estado == FRONT:
            if landmarks is not None:
                # Métricas do frame atual
                knee_angle   = detector.get_knee_angle(landmarks, 'left')
                spine_angle  = detector.get_spine_angle(landmarks)
                valgus_ratio = detector.get_valgus_ratio(landmarks)
                heel_up      = detector.is_heel_up(landmarks, 'left')

                # Score em tempo real (sem armazenar)
                live_score = scorer.score_live(
                    knee_angle, valgus_ratio, spine_angle, heel_up
                )

                # Atualiza contador de reps
                rep_count = contador.update(knee_angle, frame)

                # Beep ao completar uma rep
                if rep_count > scorer.front_rep_count:
                    audio.play_beep()
                    scorer.score_rep(
                        contador._last_min_knee, valgus_ratio, spine_angle, heel_up,
                        phase='front',
                    )

                # Renderiza esqueleto e HUD
                frame = hud.draw_skeleton(
                    frame, landmarks, side='front',
                    breakdown=live_score.as_dict(),
                )
                hud.draw_floating_labels(frame, landmarks, {
                    'KNEE':   knee_angle,
                    'SPINE':  spine_angle,
                    'VALGUS': valgus_ratio,
                })
                hud.draw_live_score(frame, live_score)

                # Apex Index em tempo real
                apex_dict = scorer.get_apex_index(knee_angle, valgus_ratio, spine_angle)
                hud.draw_apex_index(frame, apex_dict)

            hud.draw_phase_indicator(frame, 'frente')
            hud.draw_rep_counter(frame, scorer.front_rep_count, REPS_POR_FASE)
            hud.draw_ranking(frame, ranking.get_ranking())

            # 2 reps concluídas → TRANSITION
            if scorer.front_rep_count >= REPS_POR_FASE:
                mudar_estado(TRANSITION)

        # ---- TRANSITION ----------------------------------------------
        elif estado == TRANSITION:
            hud.draw_transition_arrow(frame, time.time())

            # Dispara som apenas uma vez
            if tempo_no_estado() < 0.08:
                audio.play_transition()

            if tempo_no_estado() >= DUR_TRANSITION:
                # Determina lado dominante para fase lateral
                if landmarks is not None:
                    lado_dominante = detector.get_dominant_side(landmarks)
                contador.reset()
                mudar_estado(SIDE)

        # ---- SIDE ----------------------------------------------------
        elif estado == SIDE:
            if landmarks is not None:
                knee_angle   = detector.get_knee_angle(landmarks, lado_dominante)
                spine_angle  = detector.get_spine_angle(landmarks)
                valgus_ratio = detector.get_valgus_ratio(landmarks)
                heel_up      = detector.is_heel_up(landmarks, lado_dominante)

                live_score = scorer.score_live(
                    knee_angle, valgus_ratio, spine_angle, heel_up
                )

                rep_count = contador.update(knee_angle, frame)

                if rep_count > scorer.lateral_rep_count:
                    audio.play_beep()
                    scorer.score_rep(
                        contador._last_min_knee, valgus_ratio, spine_angle, heel_up,
                        phase='lateral',
                    )

                frame = hud.draw_skeleton(
                    frame, landmarks, side=lado_dominante,
                    breakdown=live_score.as_dict(),
                )
                hud.draw_floating_labels(frame, landmarks, {
                    'KNEE':  knee_angle,
                    'SPINE': spine_angle,
                })
                hud.draw_live_score(frame, live_score)

                # Apex Index em tempo real
                apex_dict = scorer.get_apex_index(knee_angle, valgus_ratio, spine_angle)
                hud.draw_apex_index(frame, apex_dict)

            hud.draw_phase_indicator(frame, 'lateral')
            hud.draw_rep_counter(frame, scorer.lateral_rep_count, REPS_POR_FASE)
            hud.draw_ranking(frame, ranking.get_ranking())

            if scorer.lateral_rep_count >= REPS_POR_FASE:
                # Calcula resultado e prepara tela de resultado
                score_resultado = scorer.get_total_score()
                entrada         = ranking.add_score(score_resultado['total'])
                posicao_ranking = ranking.get_position(score_resultado['total'])
                frame_resultado = contador.get_best_frame()

                if score_resultado.get('is_apex') and landmarks is not None:
                    audio.play_apex()
                    hud.start_apex(landmarks)

                mudar_estado(RESULT)

        # ---- RESULT --------------------------------------------------
        elif estado == RESULT:
            duracao = DUR_RESULT_APEX if score_resultado.get('is_apex') else DUR_RESULT

            if score_resultado.get('is_apex') and hud.apex_ativo:
                # Efeito de partículas sobre o freeze do melhor frame
                base = frame_resultado if frame_resultado is not None else frame
                frame = hud.draw_apex(base.copy(), dt)
            else:
                frame = hud.draw_result(
                    frame,
                    frame_resultado,
                    score_resultado,
                    posicao_ranking,
                )

            if tempo_no_estado() >= duracao:
                # Reseta para nova sessão
                scorer.reset()
                contador.reset()
                audio.stop_all()
                mudar_estado(WAITING)

        # ==============================================================
        # Exibe frame na janela pygame
        # ==============================================================
        surface = cv2_para_pygame(frame)
        tela_pygame.blit(surface, (0, 0))
        pygame.display.flip()

        dt = relogio.tick(TARGET_FPS) / 1000.0  # segundos reais desde último tick
        dt = min(dt, 0.1)  # limita delta para evitar saltos em frames travados

    # ---- Encerramento ------------------------------------------------
    cap.release()
    detector.release()
    audio.quit()
    pygame.quit()
    print("Sistema encerrado.")


if __name__ == '__main__':
    main()
