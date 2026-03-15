"""
pose_detector.py — Captura de câmera, estimativa de pose e cálculo de ângulos.

Responsabilidades:
- Processar frames com MediaPipe Pose para extração de landmarks
- Calcular ângulos articulares em graus (joelho, quadril, tornozelo, coluna)
- Determinar o lado dominante na vista lateral (maior confiança de visibilidade)
- Detectar início e fim de cada repetição de agachamento
- Identificar e expor o melhor frame de cada rep (menor ângulo de joelho)
- Retornar coordenadas sempre normalizadas (0.0–1.0)

Constantes de landmarks MediaPipe utilizadas:
    Frente:  LEFT/RIGHT HIP (23/24), KNEE (25/26), ANKLE (27/28), SHOULDER (11/12)
    Lateral: lado dominante — SHOULDER, HIP, KNEE, ANKLE
"""

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------------------------
# Índices de landmarks MediaPipe Pose (conforme CLAUDE.md)
# ---------------------------------------------------------------------------
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12
LEFT_HIP       = 23
RIGHT_HIP      = 24
LEFT_KNEE      = 25
RIGHT_KNEE     = 26
LEFT_ANKLE     = 27
RIGHT_ANKLE    = 28

# Limites de ângulo para detecção de fase do agachamento
ANGULO_EM_PE       = 160.0   # acima disso → standing
ANGULO_PONTO_BAIXO = 100.0   # abaixo disso → bottom
ANGULO_SUBINDO     = 150.0   # acima disso (após bottom) → rep contada


class PoseDetector:
    """Detecta pose humana via MediaPipe e calcula métricas biomecânicas."""

    def __init__(self, min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    # ------------------------------------------------------------------
    # Processamento de frame
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray):
        """
        Processa um frame BGR e retorna os landmarks normalizados (0.0–1.0).

        Parâmetros:
            frame: frame BGR capturado pelo OpenCV

        Retorna:
            lista de landmarks do MediaPipe ou None se pose não detectada
        """
        # MediaPipe requer RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        resultado = self._pose.process(rgb)

        if resultado.pose_landmarks is None:
            return None

        return resultado.pose_landmarks.landmark

    # ------------------------------------------------------------------
    # Cálculo de ângulos
    # ------------------------------------------------------------------

    def get_angle(self, landmarks, a: int, b: int, c: int) -> float:
        """
        Calcula o ângulo em graus no ponto B formado pelos pontos A–B–C.

        Os índices a, b, c correspondem aos índices de landmarks MediaPipe.
        Coordenadas usadas: x, y (normalizadas). Eixo z ignorado para
        compatibilidade com câmera 2D.

        Parâmetros:
            landmarks: lista de landmarks retornada por process_frame()
            a, b, c:   índices dos três landmarks (ex: HIP, KNEE, ANKLE)

        Retorna:
            Ângulo em graus (float) entre 0 e 180.
        """
        pa = np.array([landmarks[a].x, landmarks[a].y])
        pb = np.array([landmarks[b].x, landmarks[b].y])
        pc = np.array([landmarks[c].x, landmarks[c].y])

        vetor_ba = pa - pb
        vetor_bc = pc - pb

        # Evita divisão por zero em vetores de comprimento zero
        norma_ba = np.linalg.norm(vetor_ba)
        norma_bc = np.linalg.norm(vetor_bc)
        if norma_ba == 0 or norma_bc == 0:
            return 0.0

        cos_angulo = np.dot(vetor_ba, vetor_bc) / (norma_ba * norma_bc)
        # Clamp para [-1, 1] por segurança numérica
        cos_angulo = np.clip(cos_angulo, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angulo)))

    def get_knee_angle(self, landmarks, side: str) -> float:
        """
        Retorna o ângulo hip-knee-ankle para o lado especificado.

        Parâmetros:
            landmarks: lista de landmarks
            side:      'left' ou 'right'

        Retorna:
            Ângulo em graus (float). 180° = perna estendida, ~90° = agachado.
        """
        if side == 'left':
            return self.get_angle(landmarks, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
        return self.get_angle(landmarks, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)

    def get_spine_angle(self, landmarks) -> float:
        """
        Retorna o ângulo de inclinação da coluna em relação à vertical.

        Calcula usando o ponto médio dos ombros e o ponto médio dos quadris.
        Ângulo zero = coluna perfeitamente vertical. Ângulo 45°+ = inclinada.

        Retorna:
            Ângulo em graus (float).
        """
        # Ponto médio dos ombros
        ombro_mid_x = (landmarks[LEFT_SHOULDER].x + landmarks[RIGHT_SHOULDER].x) / 2
        ombro_mid_y = (landmarks[LEFT_SHOULDER].y + landmarks[RIGHT_SHOULDER].y) / 2

        # Ponto médio dos quadris
        quadril_mid_x = (landmarks[LEFT_HIP].x + landmarks[RIGHT_HIP].x) / 2
        quadril_mid_y = (landmarks[LEFT_HIP].y + landmarks[RIGHT_HIP].y) / 2

        # Vetor coluna (quadril → ombro) e vetor vertical (para cima)
        vetor_coluna  = np.array([ombro_mid_x - quadril_mid_x,
                                   ombro_mid_y - quadril_mid_y])
        vetor_vertical = np.array([0.0, -1.0])  # y cresce para baixo no OpenCV

        norma = np.linalg.norm(vetor_coluna)
        if norma == 0:
            return 0.0

        cos_angulo = np.dot(vetor_coluna, vetor_vertical) / norma
        cos_angulo = np.clip(cos_angulo, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angulo)))

    def get_valgus_ratio(self, landmarks) -> float:
        """
        Calcula a razão entre a distância horizontal dos joelhos e dos tornozelos.

        Razão ≥ 1.0 = joelhos mais afastados que os tornozelos (bom alinhamento).
        Razão < 1.0 = joelhos colapsando para dentro (valgo dinâmico).

        Retorna:
            Razão (float). Usado pelo scorer para pontuar valgo.
        """
        dist_joelhos    = abs(landmarks[LEFT_KNEE].x  - landmarks[RIGHT_KNEE].x)
        dist_tornozelos = abs(landmarks[LEFT_ANKLE].x - landmarks[RIGHT_ANKLE].x)

        if dist_tornozelos < 1e-6:
            return 1.0  # Sem dados suficientes → assume alinhamento neutro

        return dist_joelhos / dist_tornozelos

    def is_heel_up(self, landmarks, side: str) -> bool:
        """
        Detecta se o calcanhar está levantado comparando .y do ankle com .y do knee.

        Em coordenadas normalizadas do MediaPipe, Y cresce para baixo (y=0 no topo).
        Posição normal (calcanhar no chão): ankle.y > knee.y (tornozelo mais baixo).
        Calcanhar levantado: ankle.y ≤ knee.y (tornozelo sobe acima ou ao nível do joelho).

        Usa threshold de 0.05 para tolerar imprecisão do modelo em frames ruidosos.

        Parâmetros:
            landmarks: lista de landmarks
            side:      'left' ou 'right'

        Retorna:
            True se calcanhar estiver levantado.
        """
        if side == 'left':
            joelho    = landmarks[LEFT_KNEE]
            tornozelo = landmarks[LEFT_ANKLE]
        else:
            joelho    = landmarks[RIGHT_KNEE]
            tornozelo = landmarks[RIGHT_ANKLE]

        # ankle.y < knee.y + 0.05 → tornozelo subiu ao nível do joelho → calcanhar levantado
        return tornozelo.y < joelho.y + 0.05

    def get_dominant_side(self, landmarks) -> str:
        """
        Determina o lado com maior visibilidade para a vista lateral.

        Usa a média de visibilidade dos landmarks de cada lado para escolher
        qual perfil (esquerdo ou direito) está mais voltado para a câmera.

        Retorna:
            'left' ou 'right'
        """
        vis_esquerdo = (
            landmarks[LEFT_SHOULDER].visibility +
            landmarks[LEFT_HIP].visibility +
            landmarks[LEFT_KNEE].visibility +
            landmarks[LEFT_ANKLE].visibility
        )
        vis_direito = (
            landmarks[RIGHT_SHOULDER].visibility +
            landmarks[RIGHT_HIP].visibility +
            landmarks[RIGHT_KNEE].visibility +
            landmarks[RIGHT_ANKLE].visibility
        )
        return 'left' if vis_esquerdo >= vis_direito else 'right'

    # ------------------------------------------------------------------
    # Detecção de fase
    # ------------------------------------------------------------------

    def detect_squat_phase(self, knee_angle: float) -> str:
        """
        Mapeia o ângulo atual do joelho para a fase do agachamento.

        Fases:
            'standing'   — joelho > 160° (posição ereta)
            'descending' — joelho entre 100° e 160° (descendo)
            'bottom'     — joelho < 100° (ponto mais baixo)
            'ascending'  — joelho entre 100° e 150° (subindo, após bottom)

        Nota: 'ascending' não pode ser determinado apenas pelo ângulo —
        o RepCounter usa estado interno para distinguir descida de subida.
        Este método retorna 'descending' para ângulos intermediários;
        o RepCounter é responsável por promover para 'ascending'.

        Parâmetros:
            knee_angle: ângulo hip-knee-ankle em graus

        Retorna:
            String com nome da fase.
        """
        if knee_angle >= ANGULO_EM_PE:
            return 'standing'
        if knee_angle <= ANGULO_PONTO_BAIXO:
            return 'bottom'
        return 'descending'

    def release(self):
        """Libera recursos do MediaPipe."""
        self._pose.close()


# ---------------------------------------------------------------------------
# Contador de repetições
# ---------------------------------------------------------------------------

class RepCounter:
    """
    Conta repetições de agachamento e armazena o melhor frame de cada rep.

    Ciclo válido de uma rep:
        standing → (descending) → bottom → (ascending) → standing

    O melhor frame é aquele com o menor ângulo de joelho registrado
    durante a descida/ponto mais baixo da rep atual.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reinicia o contador para uma nova sessão."""
        self._contagem       = 0
        self._atingiu_bottom = False   # True se joelho passou abaixo de 100°
        self._melhor_angulo  = 999.0   # Menor ângulo visto na rep atual
        self._melhor_frame   = None    # Frame correspondente ao menor ângulo
        self._fase_anterior  = 'standing'
        self.min_knee_angle  = 180.0   # Menor ângulo da rep atual (para o scorer)
        self._last_min_knee  = 180.0   # Menor ângulo da última rep confirmada

    def update(self, knee_angle: float, frame: np.ndarray) -> int:
        """
        Atualiza o estado do contador com o ângulo atual e o frame corrente.

        Lógica de detecção:
            1. Quando joelho cai abaixo de ANGULO_PONTO_BAIXO, marca bottom.
            2. Quando joelho sobe acima de ANGULO_SUBINDO após ter atingido
               bottom, incrementa a contagem e salva o melhor frame da rep.
            3. Reinicia rastreamento do melhor frame para a próxima rep.

        Parâmetros:
            knee_angle: ângulo hip-knee-ankle em graus do frame atual
            frame:      frame BGR atual (para captura do melhor momento)

        Retorna:
            Número total de reps contadas até o momento (int).
        """
        # Rastreia o menor ângulo (ponto mais fundo) da rep atual
        if knee_angle < self._melhor_angulo:
            self._melhor_angulo = knee_angle
            self._melhor_frame  = frame.copy()

        # Rastreia min_knee_angle para o scorer (profundidade real)
        self.min_knee_angle = min(self.min_knee_angle, knee_angle)

        # Marca que atingiu o ponto mais baixo
        if knee_angle <= ANGULO_PONTO_BAIXO:
            self._atingiu_bottom = True

        # Confirmação de rep: subiu de volta à posição quase ereta após o bottom
        if self._atingiu_bottom and knee_angle >= ANGULO_SUBINDO:
            self._contagem      += 1
            self._atingiu_bottom = False
            # Salva o menor ângulo da rep concluída antes de resetar
            self._last_min_knee  = self.min_knee_angle
            # Reinicia rastreamento para a próxima rep
            self._melhor_angulo  = 999.0
            self.min_knee_angle  = 180.0

        return self._contagem

    def get_best_frame(self) -> np.ndarray | None:
        """
        Retorna o frame com o menor ângulo de joelho da última rep completa.

        Retorna None se nenhuma rep tiver sido concluída ainda.
        """
        return self._melhor_frame

    @property
    def count(self) -> int:
        """Número de reps contadas."""
        return self._contagem
