"""
hud.py — Renderização do HUD neon sobreposto ao frame da câmera.

Responsabilidades:
- Desenhar o esqueleto neon com efeito glow (double Gaussian blur)
- Exibir caixas flutuantes com ângulos em tempo real ao lado das articulações
- Renderizar barra de progresso de repetições (1/2, 2/2)
- Exibir ranking Top 10 sempre visível na base da tela
- Exibir seta animada e texto "VIRE DE LADO" durante a fase de transição
- Renderizar tela de resultado: freeze do melhor frame + score final
- Tela especial "APEX ACHIEVED" com partículas neon
- Converter coordenadas normalizadas para pixels antes de desenhar
- Resolução alvo: 1080x1920 (portrait, telão vertical 43")
"""

from __future__ import annotations
import cv2
import numpy as np
import time
import math

# ---------------------------------------------------------------------------
# Paleta de cores (BGR — OpenCV)
# ---------------------------------------------------------------------------
COR_PADRAO  = (0xFF, 0xBF, 0x00)   # #00BFFF → azul neon
COR_ERRO    = (0x44, 0x44, 0xFF)   # #FF4444 → vermelho neon
COR_ACERTO  = (0x88, 0xFF, 0x00)   # #00FF88 → verde neon
COR_BRANCO  = (255, 255, 255)
COR_PRETO   = (0, 0, 0)
COR_AMARELO = (0, 215, 255)        # dourado para ranking #1

# ---------------------------------------------------------------------------
# Conexões do esqueleto (pares de índices MediaPipe)
# ---------------------------------------------------------------------------
# Vista frontal
CONEXOES_FRENTE = [
    (11, 12),   # ombros
    (11, 23),   # ombro esq → quadril esq
    (12, 24),   # ombro dir → quadril dir
    (23, 24),   # quadris
    (23, 25),   # quadril esq → joelho esq
    (24, 26),   # quadril dir → joelho dir
    (25, 27),   # joelho esq → tornozelo esq
    (26, 28),   # joelho dir → tornozelo dir
]

# Vista lateral (usa landmarks do lado dominante)
CONEXOES_LATERAL = {
    'left':  [(11, 23), (23, 25), (25, 27)],
    'right': [(12, 24), (24, 26), (26, 28)],
}

# Índices dos landmarks principais
IDX = {
    'L_SHOULDER': 11, 'R_SHOULDER': 12,
    'L_HIP': 23,      'R_HIP': 24,
    'L_KNEE': 25,     'R_KNEE': 26,
    'L_ANKLE': 27,    'R_ANKLE': 28,
}


# ---------------------------------------------------------------------------
# Auxiliares
# ---------------------------------------------------------------------------

def _norm_to_px(x: float, y: float, w: int, h: int) -> tuple[int, int]:
    """Converte coordenadas normalizadas (0–1) para pixels do frame."""
    return int(x * w), int(y * h)


def _cor_segmento(breakdown: dict | None, criterio: str) -> tuple[int, int, int]:
    """
    Retorna a cor neon para um segmento com base no critério biomecânico.

    Se breakdown for None ou critério não reconhecido, usa a cor padrão.
    """
    if breakdown is None:
        return COR_PADRAO

    if criterio == 'valgo':
        if breakdown.get('erro_valgo'):
            return COR_ERRO
        if breakdown.get('valgo', 0) >= 28.0:   # ≥ 93% dos 30pts
            return COR_ACERTO
    elif criterio == 'calcanhar':
        if breakdown.get('erro_calcanhar'):
            return COR_ERRO
        if breakdown.get('calcanhar', 0) >= 10.0:
            return COR_ACERTO
    elif criterio == 'coluna':
        if breakdown.get('erro_coluna'):
            return COR_ERRO
        if breakdown.get('coluna', 0) >= 18.0:   # ≥ 90% dos 20pts
            return COR_ACERTO

    return COR_PADRAO


def _linha_glow(
    camada: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    cor: tuple[int, int, int],
    espessura: int = 3,
) -> None:
    """
    Desenha uma linha com efeito glow numa camada separada.

    Técnica: linha fina (núcleo) + linha grossa (halo) que será blurrada.
    A camada é somada ao frame principal via addWeighted.
    """
    # Halo externo (mais grosso, será blurrado)
    cv2.line(camada, p1, p2, cor, espessura * 4)
    # Núcleo luminoso (mais fino e brilhante)
    cv2.line(camada, p1, p2, COR_BRANCO, espessura)


def _aplicar_glow(frame: np.ndarray, camada_glow: np.ndarray) -> np.ndarray:
    """
    Aplica double Gaussian blur na camada de glow e soma ao frame.

    Dois passes de blur simulam o halo difuso de luz neon.
    """
    blur1 = cv2.GaussianBlur(camada_glow, (15, 15), 0)
    blur2 = cv2.GaussianBlur(camada_glow, (31, 31), 0)
    halo  = cv2.addWeighted(blur1, 0.6, blur2, 0.4, 0)
    return cv2.addWeighted(frame, 1.0, halo, 0.85, 0)


def _texto_com_fundo(
    frame: np.ndarray,
    texto: str,
    pos: tuple[int, int],
    escala: float = 0.6,
    cor_texto: tuple = COR_BRANCO,
    padding: int = 6,
    alpha: float = 0.6,
) -> None:
    """
    Renderiza texto sobre caixa preta semi-transparente.

    Parâmetros:
        pos: canto superior esquerdo da caixa
    """
    fonte   = cv2.FONT_HERSHEY_SIMPLEX
    grossura = 1
    (tw, th), baseline = cv2.getTextSize(texto, fonte, escala, grossura)

    x, y = pos
    x1, y1 = x - padding, y - padding
    x2, y2 = x + tw + padding, y + th + baseline + padding

    # Overlay semi-transparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), COR_PRETO, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.putText(frame, texto, (x, y + th), fonte, escala, cor_texto, grossura, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Classe principal
# ---------------------------------------------------------------------------

class HUD:
    """
    Renderiza todos os elementos visuais neon sobre os frames da câmera.

    Instanciar uma vez; chamar os métodos draw_* a cada frame.
    """

    def __init__(self):
        self._particulas: list[dict] = []   # estado das partículas do Apex
        self._t_inicio_apex: float = 0.0    # timestamp para animação

    # ------------------------------------------------------------------
    # 1. Esqueleto neon
    # ------------------------------------------------------------------

    def draw_skeleton(
        self,
        frame: np.ndarray,
        landmarks,
        side: str = 'front',
        breakdown: dict | None = None,
    ) -> np.ndarray:
        """
        Desenha o esqueleto com efeito glow neon sobre o frame.

        Parâmetros:
            frame:     frame BGR em que será desenhado
            landmarks: lista de landmarks normalizados do PoseDetector
            side:      'front' para vista frontal, 'left'/'right' para lateral
            breakdown: dict do RepScore.as_dict() para colorir por critério

        Retorna:
            Frame com esqueleto e glow aplicados.
        """
        h, w = frame.shape[:2]
        camada = np.zeros_like(frame)

        # Seleciona conexões pela vista
        if side == 'front':
            conexoes = CONEXOES_FRENTE
        else:
            conexoes = CONEXOES_LATERAL.get(side, CONEXOES_LATERAL['right'])

        # Mapeia cada conexão para seu critério de colorização
        criterio_por_conexao = {
            (23, 25): 'valgo', (24, 26): 'valgo',   # fêmur → valgo
            (25, 27): 'calcanhar', (26, 28): 'calcanhar',  # tíbia → calcanhar
            (11, 23): 'coluna', (12, 24): 'coluna',  # tronco → coluna
        }

        for (idx_a, idx_b) in conexoes:
            lm_a = landmarks[idx_a]
            lm_b = landmarks[idx_b]

            # Ignora landmarks com baixa confiança
            if lm_a.visibility < 0.4 or lm_b.visibility < 0.4:
                continue

            p1 = _norm_to_px(lm_a.x, lm_a.y, w, h)
            p2 = _norm_to_px(lm_b.x, lm_b.y, w, h)

            criterio = criterio_por_conexao.get((idx_a, idx_b), 'padrao')
            cor = _cor_segmento(breakdown, criterio)

            _linha_glow(camada, p1, p2, cor)

        # Desenha círculos nas articulações
        articulacoes = [IDX['L_SHOULDER'], IDX['R_SHOULDER'],
                        IDX['L_HIP'],      IDX['R_HIP'],
                        IDX['L_KNEE'],     IDX['R_KNEE'],
                        IDX['L_ANKLE'],    IDX['R_ANKLE']]

        for idx in articulacoes:
            lm = landmarks[idx]
            if lm.visibility < 0.4:
                continue
            px, py = _norm_to_px(lm.x, lm.y, w, h)
            cv2.circle(camada, (px, py), 6, COR_BRANCO, -1)
            cv2.circle(camada, (px, py), 10, COR_PADRAO, 2)

        return _aplicar_glow(frame, camada)

    # ------------------------------------------------------------------
    # 2. Rótulos flutuantes com ângulos
    # ------------------------------------------------------------------

    def draw_floating_labels(
        self,
        frame: np.ndarray,
        landmarks,
        angles_dict: dict,
    ) -> None:
        """
        Exibe caixas com ângulos em tempo real ao lado das articulações.

        Parâmetros:
            frame:       frame BGR (modificado in-place)
            landmarks:   lista de landmarks normalizados
            angles_dict: ex: {'KNEE': 87.3, 'SPINE': 12.1, 'HEEL': False}
                         Chaves reconhecidas: 'KNEE', 'SPINE', 'VALGUS'
        """
        h, w = frame.shape[:2]

        # Configura posição de cada label relativo ao landmark de referência
        labels = []
        if 'KNEE' in angles_dict:
            # Usa joelho esquerdo como âncora (visível na maioria das poses)
            lm = landmarks[IDX['L_KNEE']]
            if lm.visibility >= 0.4:
                px, py = _norm_to_px(lm.x, lm.y, w, h)
                labels.append((f"KNEE: {angles_dict['KNEE']:.0f}\u00b0", (px + 14, py - 10)))

        if 'SPINE' in angles_dict:
            # Posiciona ao lado do ombro esquerdo
            lm = landmarks[IDX['L_SHOULDER']]
            if lm.visibility >= 0.4:
                px, py = _norm_to_px(lm.x, lm.y, w, h)
                labels.append((f"SPINE: {angles_dict['SPINE']:.0f}\u00b0", (px + 14, py - 10)))

        if 'VALGUS' in angles_dict:
            # Posiciona entre os joelhos
            lm_l = landmarks[IDX['L_KNEE']]
            lm_r = landmarks[IDX['R_KNEE']]
            if lm_l.visibility >= 0.4 and lm_r.visibility >= 0.4:
                mid_x = int((lm_l.x + lm_r.x) / 2 * w)
                mid_y = int((lm_l.y + lm_r.y) / 2 * h) - 30
                labels.append((f"VALGO: {angles_dict['VALGUS']:.2f}", (mid_x - 50, mid_y)))

        for texto, pos in labels:
            # Garante que o label não saia do frame
            px = max(4, min(pos[0], w - 160))
            py = max(20, min(pos[1], h - 20))
            _texto_com_fundo(frame, texto, (px, py), escala=0.55)

    # ------------------------------------------------------------------
    # 3. Contador de repetições
    # ------------------------------------------------------------------

    def draw_rep_counter(
        self,
        frame: np.ndarray,
        current_rep: int,
        total_reps: int,
    ) -> None:
        """
        Exibe contador de repetições com indicadores de círculo.

        Ex: "● ○" para 1 de 2 feitas.

        Parâmetros:
            frame:       frame BGR (modificado in-place)
            current_rep: número de reps concluídas (0, 1 ou 2)
            total_reps:  total de reps esperadas (normalmente 2)
        """
        h, w = frame.shape[:2]

        indicadores = ''
        for i in range(total_reps):
            indicadores += '\u25cf ' if i < current_rep else '\u25cb '
        indicadores = indicadores.strip()

        texto_rep = f"REPS: {current_rep}/{total_reps}  {indicadores}"
        pos_x = w // 2 - 100
        pos_y = 60

        _texto_com_fundo(frame, texto_rep, (pos_x, pos_y), escala=0.75, cor_texto=COR_PADRAO)

    # ------------------------------------------------------------------
    # 4. Indicador de fase
    # ------------------------------------------------------------------

    def draw_phase_indicator(self, frame: np.ndarray, phase: str) -> None:
        """
        Exibe o nome da fase atual no canto superior esquerdo.

        Fases:
            'calibracao' → "CALIBRANDO..."
            'frente'     → "FRONTAL"
            'transicao'  → "VIRE DE LADO"
            'lateral'    → "LATERAL"
            'resultado'  → "RESULTADO"
            'espera'     → "AGUARDANDO..."

        Parâmetros:
            frame: frame BGR (modificado in-place)
            phase: nome da fase atual
        """
        nomes = {
            'calibracao': 'CALIBRANDO...',
            'frente':     'FRONTAL',
            'transicao':  'VIRE DE LADO',
            'lateral':    'LATERAL',
            'resultado':  'RESULTADO',
            'espera':     'AGUARDANDO...',
        }
        texto = nomes.get(phase, phase.upper())
        _texto_com_fundo(frame, texto, (20, 20), escala=0.85, cor_texto=COR_PADRAO)

    # ------------------------------------------------------------------
    # 5. Seta de transição animada
    # ------------------------------------------------------------------

    def draw_transition_arrow(self, frame: np.ndarray, t: float) -> None:
        """
        Exibe seta animada e texto "VIRE DE LADO" na tela de transição.

        A seta pulsa (opacidade oscilante) para chamar atenção do atleta.

        Parâmetros:
            frame: frame BGR (modificado in-place)
            t:     tempo atual em segundos (ex: time.time()) para animação
        """
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Overlay escuro para destacar a mensagem
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        alpha_fundo = 0.45
        cv2.addWeighted(overlay, alpha_fundo, frame, 1 - alpha_fundo, 0, frame)

        # Pulsação: oscila entre 0.5 e 1.0 de opacidade
        pulso = 0.75 + 0.25 * math.sin(t * 3.5)

        # Texto principal
        fonte = cv2.FONT_HERSHEY_DUPLEX
        texto1 = "VIRE DE LADO"
        texto2 = "PREPARE-SE"
        escala1, escala2 = 2.0, 1.0

        (tw1, th1), _ = cv2.getTextSize(texto1, fonte, escala1, 2)
        (tw2, th2), _ = cv2.getTextSize(texto2, fonte, escala2, 2)

        cy = h // 2

        # Texto "VIRE DE LADO"
        cor_pulso = tuple(int(c * pulso) for c in COR_PADRAO)
        cv2.putText(frame, texto1,
                    ((w - tw1) // 2, cy - 60),
                    fonte, escala1, cor_pulso, 2, cv2.LINE_AA)

        # Texto "PREPARE-SE"
        cv2.putText(frame, texto2,
                    ((w - tw2) // 2, cy + 20),
                    fonte, escala2, COR_BRANCO, 1, cv2.LINE_AA)

        # Seta desenhada com polígono (→)
        cx = w // 2
        ay = cy + 100
        tamanho = int(60 * pulso)
        pontos = np.array([
            [cx - tamanho,     ay - tamanho // 2],
            [cx,               ay - tamanho // 2],
            [cx,               ay - tamanho],
            [cx + tamanho,     ay],
            [cx,               ay + tamanho],
            [cx,               ay + tamanho // 2],
            [cx - tamanho,     ay + tamanho // 2],
        ], dtype=np.int32)
        cv2.fillPoly(frame, [pontos], cor_pulso)

    # ------------------------------------------------------------------
    # 6. Score em tempo real (live feedback)
    # ------------------------------------------------------------------

    def draw_live_score(self, frame: np.ndarray, rep_score) -> None:
        """
        Exibe o score instantâneo no canto inferior direito durante a rep.

        Parâmetros:
            frame:     frame BGR (modificado in-place)
            rep_score: instância de RepScore ou dict com breakdown
        """
        h, w = frame.shape[:2]

        if hasattr(rep_score, 'as_dict'):
            bd = rep_score.as_dict()
        else:
            bd = rep_score

        linhas = [
            (f"PROF:  {bd.get('profundidade', 0):.1f}/40",
             COR_ACERTO if bd.get('profundidade', 0) >= 36 else COR_PADRAO),
            (f"VALGO: {bd.get('valgo', 0):.1f}/30",
             COR_ERRO if bd.get('erro_valgo') else COR_ACERTO if bd.get('valgo', 0) >= 27 else COR_PADRAO),
            (f"COL:   {bd.get('coluna', 0):.1f}/20",
             COR_ERRO if bd.get('erro_coluna') else COR_ACERTO if bd.get('coluna', 0) >= 18 else COR_PADRAO),
            (f"CALC:  {bd.get('calcanhar', 0):.0f}/10",
             COR_ERRO if bd.get('erro_calcanhar') else COR_ACERTO),
            (f"TOTAL: {bd.get('total', 0):.0f}", COR_BRANCO),
        ]

        linha_h = 28
        x_base  = w - 220
        y_base  = h - (len(linhas) * linha_h) - 160  # acima do ranking

        for i, (texto, cor) in enumerate(linhas):
            _texto_com_fundo(frame, texto, (x_base, y_base + i * linha_h),
                             escala=0.55, cor_texto=cor)

    # ------------------------------------------------------------------
    # 7. Ranking
    # ------------------------------------------------------------------

    def draw_ranking(self, frame: np.ndarray, ranking: list[dict]) -> None:
        """
        Exibe o Top 10 do ranking na base da tela.

        Parâmetros:
            frame:   frame BGR (modificado in-place)
            ranking: lista de dicts com chaves 'atleta' e 'score',
                     já ordenada (maior score primeiro)
        """
        h, w = frame.shape[:2]

        if not ranking:
            return

        linha_h  = 30
        max_itens = min(10, len(ranking))
        total_h  = linha_h * (max_itens + 1) + 20  # +1 para o cabeçalho

        x_base = 20
        y_base = h - total_h - 20

        # Fundo semi-transparente para o bloco de ranking
        overlay = frame.copy()
        cv2.rectangle(overlay, (x_base - 10, y_base - 10),
                      (x_base + 320, y_base + total_h),
                      COR_PRETO, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Cabeçalho
        cv2.putText(frame, "TOP 10", (x_base, y_base + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COR_PADRAO, 1, cv2.LINE_AA)

        for i, entrada in enumerate(ranking[:max_itens]):
            y = y_base + (i + 1) * linha_h + 18
            cor = COR_AMARELO if i == 0 else COR_BRANCO
            texto = f"{i+1:2}. {entrada['atleta']:<12} {entrada['score']:>3.0f} pts"
            cv2.putText(frame, texto, (x_base, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 8. Tela de resultado
    # ------------------------------------------------------------------

    def draw_result(
        self,
        frame: np.ndarray,
        best_frame: np.ndarray | None,
        score_total: dict,
        posicao_ranking: int,
    ) -> np.ndarray:
        """
        Renderiza a tela de resultado final da sessão.

        Exibe o freeze do melhor frame no topo, score por critério
        e a posição no ranking.

        Parâmetros:
            frame:            frame BGR de fundo (pode ser preto)
            best_frame:       melhor frame capturado pelo RepCounter
            score_total:      dict retornado por Scorer.get_total_score()
            posicao_ranking:  posição do atleta no ranking (1-based)

        Retorna:
            Frame composto com o resultado.
        """
        h, w = frame.shape[:2]
        resultado = frame.copy()

        # Fundo escuro
        cv2.rectangle(resultado, (0, 0), (w, h), (10, 10, 20), -1)

        # Miniatura do melhor frame no centro-topo
        if best_frame is not None:
            mini_h = h // 3
            mini_w = int(best_frame.shape[1] * (mini_h / best_frame.shape[0]))
            mini = cv2.resize(best_frame, (mini_w, mini_h))
            x_off = (w - mini_w) // 2
            resultado[60: 60 + mini_h, x_off: x_off + mini_w] = mini
            # Borda neon ao redor da miniatura
            cv2.rectangle(resultado, (x_off - 2, 58),
                          (x_off + mini_w + 2, 60 + mini_h + 2),
                          COR_PADRAO, 2)

        # Linha separadora
        y_sep = h // 3 + 80
        cv2.line(resultado, (40, y_sep), (w - 40, y_sep), COR_PADRAO, 1)

        # Score total centralizado
        total = score_total.get('total', 0)
        fonte_grande = cv2.FONT_HERSHEY_DUPLEX
        texto_score = f"{total:.0f}"
        escala_score = 5.0
        (tw, th), _ = cv2.getTextSize(texto_score, fonte_grande, escala_score, 3)
        cv2.putText(resultado, texto_score,
                    ((w - tw) // 2, y_sep + th + 30),
                    fonte_grande, escala_score, COR_PADRAO, 3, cv2.LINE_AA)

        cv2.putText(resultado, "PONTOS",
                    ((w - 160) // 2, y_sep + th + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COR_BRANCO, 1, cv2.LINE_AA)

        # Breakdown por critério
        y_bd = y_sep + th + 130
        criterios = [
            ('PROFUNDIDADE', score_total.get('profundidade', 0), 40),
            ('VALGO',        score_total.get('valgo', 0),        30),
            ('COLUNA',       score_total.get('coluna', 0),       20),
            ('CALCANHAR',    score_total.get('calcanhar', 0),    10),
        ]
        for label, pts, max_pts in criterios:
            pct = pts / max_pts if max_pts > 0 else 0
            cor = COR_ACERTO if pct >= 0.9 else COR_ERRO if pct < 0.5 else COR_PADRAO
            txt = f"{label:<14} {pts:>5.1f} / {max_pts}"
            cv2.putText(resultado, txt, (80, y_bd),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, cor, 1, cv2.LINE_AA)
            y_bd += 42

        # Posição no ranking
        txt_rank = f"#{posicao_ranking} NO RANKING"
        (tw2, _), _ = cv2.getTextSize(txt_rank, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1)
        cv2.putText(resultado, txt_rank,
                    ((w - tw2) // 2, y_bd + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COR_AMARELO, 1, cv2.LINE_AA)

        return resultado

    # ------------------------------------------------------------------
    # 9. Efeito APEX ACHIEVED
    # ------------------------------------------------------------------

    def start_apex(self, landmarks) -> None:
        """
        Inicializa o sistema de partículas do efeito Apex Achieved.

        Deve ser chamado uma vez quando score == 100.
        Parâmetros:
            landmarks: lista de landmarks para posicionar as partículas
                       nos ombros do atleta.
        """
        self._t_inicio_apex = time.time()
        self._particulas = []

        # Origem das partículas: ambos os ombros
        origens = [
            (landmarks[IDX['L_SHOULDER']].x, landmarks[IDX['L_SHOULDER']].y),
            (landmarks[IDX['R_SHOULDER']].x, landmarks[IDX['R_SHOULDER']].y),
        ]
        for ox, oy in origens:
            for _ in range(60):
                angulo  = np.random.uniform(0, 2 * math.pi)
                velocidade = np.random.uniform(0.002, 0.008)
                cor_base = np.random.choice([
                    COR_PADRAO, COR_ACERTO, COR_BRANCO
                ])
                self._particulas.append({
                    'x': ox, 'y': oy,
                    'vx': math.cos(angulo) * velocidade,
                    'vy': math.sin(angulo) * velocidade - 0.005,  # leve flutuação para cima
                    'vida': np.random.uniform(0.5, 2.5),
                    'cor': cor_base,
                    'raio': np.random.randint(3, 8),
                })

    def draw_apex(self, frame: np.ndarray, dt: float) -> np.ndarray:
        """
        Renderiza o efeito "APEX ACHIEVED" com partículas neon.

        Deve ser chamado a cada frame enquanto o efeito estiver ativo.

        Parâmetros:
            frame: frame BGR (modificado in-place via cópia)
            dt:    delta de tempo em segundos desde o último frame

        Retorna:
            Frame com o efeito aplicado.
        """
        h, w = frame.shape[:2]
        resultado = frame.copy()

        # Overlay preto semi-transparente
        overlay = np.zeros_like(resultado)
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, resultado, 0.45, 0, resultado)

        # Camada de glow para partículas
        camada_glow = np.zeros_like(resultado)

        # Atualiza e desenha partículas
        vivas = []
        for p in self._particulas:
            p['x']    += p['vx']
            p['y']    += p['vy']
            p['vida'] -= dt

            if p['vida'] <= 0:
                continue

            px, py = _norm_to_px(p['x'], p['y'], w, h)
            if 0 <= px < w and 0 <= py < h:
                cv2.circle(camada_glow, (px, py), p['raio'], p['cor'], -1)
            vivas.append(p)

        self._particulas = vivas
        resultado = _aplicar_glow(resultado, camada_glow)

        # Texto central
        fonte = cv2.FONT_HERSHEY_DUPLEX
        t_elapsed = time.time() - self._t_inicio_apex
        pulso = 0.85 + 0.15 * math.sin(t_elapsed * 6)

        for texto, escala, dy in [("PERFECT FORM", 1.8, -80), ("APEX ACHIEVED", 2.4, 30)]:
            (tw, th), _ = cv2.getTextSize(texto, fonte, escala, 2)
            cor = tuple(int(c * pulso) for c in COR_ACERTO)
            cv2.putText(resultado, texto,
                        ((w - tw) // 2, h // 2 + dy),
                        fonte, escala, cor, 2, cv2.LINE_AA)

        return resultado

    # ------------------------------------------------------------------
    # 10. Apex Index — Indicador de risco de lesão
    # ------------------------------------------------------------------

    def draw_apex_index(self, frame: np.ndarray, apex_dict: dict) -> None:
        """
        Desenha o Apex Index no canto superior direito com barra termômetro.

        Parâmetros:
            frame:     frame BGR (modificado in-place)
            apex_dict: dict retornado por Scorer.get_apex_index()
        """
        h, w = frame.shape[:2]

        score  = apex_dict.get('score', 0)
        nivel  = apex_dict.get('nivel', 'RISK')
        cor    = apex_dict.get('cor', COR_ERRO)

        # Posição: canto superior direito
        barra_w    = 20
        barra_h    = 180
        margem_x   = 30
        margem_y   = 70

        x_barra = w - margem_x - barra_w
        y_barra = margem_y

        # Fundo semi-transparente atrás do bloco todo
        bloco_x1 = x_barra - 80
        bloco_y1 = y_barra - 10
        bloco_x2 = x_barra + barra_w + 10
        bloco_y2 = y_barra + barra_h + 60
        overlay = frame.copy()
        cv2.rectangle(overlay, (bloco_x1, bloco_y1), (bloco_x2, bloco_y2), COR_PRETO, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Barra termômetro — fundo escuro
        cv2.rectangle(frame,
                      (x_barra, y_barra),
                      (x_barra + barra_w, y_barra + barra_h),
                      (40, 40, 40), -1)

        # Barra preenchida de baixo para cima proporcionalmente ao score
        fill_h = int(barra_h * score / 100.0)
        if fill_h > 0:
            cv2.rectangle(frame,
                          (x_barra, y_barra + barra_h - fill_h),
                          (x_barra + barra_w, y_barra + barra_h),
                          cor, -1)

        # Borda da barra
        cv2.rectangle(frame,
                      (x_barra, y_barra),
                      (x_barra + barra_w, y_barra + barra_h),
                      COR_BRANCO, 1)

        # Número grande à esquerda da barra
        fonte = cv2.FONT_HERSHEY_DUPLEX
        txt_score = f"{score:.0f}"
        (tw, th), _ = cv2.getTextSize(txt_score, fonte, 1.2, 2)
        cv2.putText(frame, txt_score,
                    (x_barra - tw - 10, y_barra + barra_h // 2 + th // 2),
                    fonte, 1.2, cor, 2, cv2.LINE_AA)

        # Texto do nível abaixo da barra
        (tw_n, _), _ = cv2.getTextSize(nivel, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(frame, nivel,
                    (x_barra + barra_w // 2 - tw_n // 2, y_barra + barra_h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 1, cv2.LINE_AA)

        # Label "APEX" acima da barra
        cv2.putText(frame, "APEX",
                    (x_barra - 5, y_barra - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COR_BRANCO, 1, cv2.LINE_AA)

        # Se RISK → borda vermelha pulsante no frame inteiro
        if nivel == 'RISK':
            pulso = 0.4 + 0.6 * abs(math.sin(time.time() * 4))
            cor_borda = tuple(int(c * pulso) for c in COR_ERRO)
            espessura = 6
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), cor_borda, espessura)

    @property
    def apex_ativo(self) -> bool:
        """True enquanto o efeito apex ainda deve ser exibido (até 3 segundos)."""
        return (time.time() - self._t_inicio_apex) < 3.0
