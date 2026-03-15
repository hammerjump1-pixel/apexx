"""
scorer.py — Lógica de pontuação por critério biomecânico.

Responsabilidades:
- Receber métricas do PoseDetector e calcular score proporcional por critério
- Acumular o melhor score entre as 2 reps de cada fase (frente e lateral)
- Combinar frente + lateral em score final de 0–100 pts
- Retornar breakdown detalhado por critério para exibição no HUD
- Calcular Apex Index de risco de lesão (0–100, quanto maior mais seguro)
- Sinalizar quais critérios estão em erro (para colorização neon)

Critérios e pesos (scoring exigente):
    Profundidade  — 40 pts  (knee_angle:  ≤88°=40, 100°=20, ≥115°=0)
    Valgo         — 30 pts  (valgus_ratio: ≥1.0=30, 0.85=15, <0.85=0)
    Coluna        — 20 pts  (spine_angle:  ≤15°=20, 35°=10, ≥45°=0)
    Calcanhar     — 10 pts  (heel_down=10, heel_up=-5 penalidade)
"""

from __future__ import annotations
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Limites de pontuação por critério (scoring exigente)
# ---------------------------------------------------------------------------

# Profundidade: ângulo hip-knee-ankle
PROFUNDIDADE_MAX_PTS  = 40.0
PROFUNDIDADE_IDEAL    = 88.0   # ≤ 88° → 40 pts (agachamento profundo perfeito)
PROFUNDIDADE_ZERO     = 115.0  # ≥ 115° → 0 pts (agachamento raso)

# Valgo: razão dist_joelhos / dist_tornozelos
VALGO_MAX_PTS  = 30.0
VALGO_IDEAL    = 1.0   # ≥ 1.0 → 30 pts (joelhos alinhados)
VALGO_ZERO     = 0.85  # ≤ 0.85 → 0 pts (fechamento penaliza)

# Coluna: ângulo shoulder-hip em relação à vertical
COLUNA_MAX_PTS = 20.0
COLUNA_IDEAL   = 15.0  # ≤ 15° → 20 pts (quase vertical)
COLUNA_ZERO    = 45.0  # ≥ 45° → 0 pts (inclinação excessiva)

# Calcanhar: binário com penalidade
CALCANHAR_MAX_PTS     = 10.0
CALCANHAR_PENALIDADE  = -5.0   # calcanhar levantado → penalidade extra

# ---------------------------------------------------------------------------
# Cores do Apex Index (BGR)
# ---------------------------------------------------------------------------
COR_SAFE    = (0x88, 0xFF, 0x00)   # #00FF88 verde
COR_CAUTION = (0x00, 0xD7, 0xFF)   # #FFD700 dourado/amarelo
COR_RISK    = (0x44, 0x44, 0xFF)   # #FF4444 vermelho


# ---------------------------------------------------------------------------
# Estrutura de resultado de uma rep
# ---------------------------------------------------------------------------

@dataclass
class RepScore:
    """Score detalhado de uma única repetição."""
    profundidade: float = 0.0   # 0–40 pts
    valgo:        float = 0.0   # 0–30 pts
    coluna:       float = 0.0   # 0–20 pts
    calcanhar:    float = 0.0   # -5 a 10 pts

    # Sinalizadores de erro para colorização no HUD
    erro_valgo:     bool = False
    erro_coluna:    bool = False
    erro_calcanhar: bool = False

    @property
    def total(self) -> float:
        """Score total da rep (mínimo 0, máximo 100)."""
        return max(0.0, self.profundidade + self.valgo + self.coluna + self.calcanhar)

    def as_dict(self) -> dict:
        """Serializa para exibição no HUD."""
        return {
            'profundidade': self.profundidade,
            'valgo':        self.valgo,
            'coluna':       self.coluna,
            'calcanhar':    self.calcanhar,
            'total':        self.total,
            'erro_valgo':     self.erro_valgo,
            'erro_coluna':    self.erro_coluna,
            'erro_calcanhar': self.erro_calcanhar,
        }


@dataclass
class PhaseScore:
    """Melhor score entre as reps de uma fase (frente ou lateral)."""
    reps: list[RepScore] = field(default_factory=list)

    @property
    def best(self) -> RepScore | None:
        """Rep com maior score total. None se nenhuma rep registrada."""
        if not self.reps:
            return None
        return max(self.reps, key=lambda r: r.total)

    @property
    def best_total(self) -> float:
        return self.best.total if self.best else 0.0


# ---------------------------------------------------------------------------
# Scorer principal
# ---------------------------------------------------------------------------

class Scorer:
    """
    Calcula e acumula scores biomecânicos ao longo das fases da sessão.

    Uso típico pelo main.py:
        scorer = Scorer()
        # A cada rep confirmada:
        rep_score = scorer.score_rep(min_knee_angle, valgus_ratio,
                                     spine_angle, heel_up, phase='front')
        # Em tempo real:
        live = scorer.score_live(knee_angle, valgus_ratio, spine_angle, heel_up)
        apex = scorer.get_apex_index(knee_angle, valgus_ratio, spine_angle)
        # Ao final:
        resultado = scorer.get_total_score()
    """

    def __init__(self):
        self._frente  = PhaseScore()
        self._lateral = PhaseScore()

    def reset(self):
        """Reinicia todos os scores para uma nova sessão."""
        self._frente  = PhaseScore()
        self._lateral = PhaseScore()

    # ------------------------------------------------------------------
    # Pontuação por critério (métodos estáticos, reutilizáveis pelo HUD)
    # ------------------------------------------------------------------

    @staticmethod
    def calc_profundidade(knee_angle: float) -> float:
        """
        Pontuação proporcional de profundidade (0–40 pts).

        ≤ 88°  → 40 pts (agachamento profundo perfeito)
        = 100° → ~22 pts
        ≥ 115° → 0 pts  (agachamento raso)
        """
        if knee_angle <= PROFUNDIDADE_IDEAL:
            return PROFUNDIDADE_MAX_PTS
        if knee_angle >= PROFUNDIDADE_ZERO:
            return 0.0
        proporcao = (PROFUNDIDADE_ZERO - knee_angle) / (PROFUNDIDADE_ZERO - PROFUNDIDADE_IDEAL)
        return PROFUNDIDADE_MAX_PTS * proporcao

    @staticmethod
    def calc_valgo(valgus_ratio: float) -> tuple[float, bool]:
        """
        Pontuação proporcional de alinhamento de joelhos (0–30 pts).

        ≥ 1.0  → 30 pts (sem valgo)
        = 0.85 → 0 pts  (qualquer fechamento penaliza)
        """
        em_erro = valgus_ratio < VALGO_IDEAL
        if valgus_ratio >= VALGO_IDEAL:
            return VALGO_MAX_PTS, False
        if valgus_ratio <= VALGO_ZERO:
            return 0.0, True
        proporcao = (valgus_ratio - VALGO_ZERO) / (VALGO_IDEAL - VALGO_ZERO)
        return VALGO_MAX_PTS * proporcao, em_erro

    @staticmethod
    def calc_coluna(spine_angle: float) -> tuple[float, bool]:
        """
        Pontuação proporcional de inclinação da coluna (0–20 pts).

        ≤ 15° → 20 pts (quase vertical)
        = 35° → ~6.7 pts
        ≥ 45° → 0 pts  (inclinação excessiva)
        """
        em_erro = spine_angle > COLUNA_IDEAL
        if spine_angle <= COLUNA_IDEAL:
            return COLUNA_MAX_PTS, False
        if spine_angle >= COLUNA_ZERO:
            return 0.0, True
        proporcao = (COLUNA_ZERO - spine_angle) / (COLUNA_ZERO - COLUNA_IDEAL)
        return COLUNA_MAX_PTS * proporcao, em_erro

    @staticmethod
    def calc_calcanhar(heel_up: bool) -> tuple[float, bool]:
        """
        Pontuação de calcanhar com penalidade.

        heel_down → +10 pts
        heel_up   → -5 pts (penalidade — pode reduzir score total)
        """
        if heel_up:
            return CALCANHAR_PENALIDADE, True
        return CALCANHAR_MAX_PTS, False

    # ------------------------------------------------------------------
    # Pontuação de uma rep completa
    # ------------------------------------------------------------------

    def score_rep(
        self,
        knee_angle:    float,
        valgus_ratio:  float,
        spine_angle:   float,
        heel_up:       bool,
        phase:         str,   # 'front' ou 'lateral'
    ) -> RepScore:
        """
        Calcula o score de uma rep e armazena na fase correspondente.

        Parâmetros:
            knee_angle:   ângulo mínimo hip-knee-ankle da rep (ponto mais baixo)
            valgus_ratio: razão dist_joelhos/dist_tornozelos
            spine_angle:  ângulo coluna vs vertical em graus
            heel_up:      True se calcanhar estava levantado
            phase:        'front' para fase frontal, 'lateral' para fase lateral

        Retorna:
            RepScore com breakdown completo.
        """
        pts_profundidade                  = self.calc_profundidade(knee_angle)
        pts_valgo,     erro_valgo         = self.calc_valgo(valgus_ratio)
        pts_coluna,    erro_coluna        = self.calc_coluna(spine_angle)
        pts_calcanhar, erro_calcanhar     = self.calc_calcanhar(heel_up)

        rep = RepScore(
            profundidade    = pts_profundidade,
            valgo           = pts_valgo,
            coluna          = pts_coluna,
            calcanhar       = pts_calcanhar,
            erro_valgo      = erro_valgo,
            erro_coluna     = erro_coluna,
            erro_calcanhar  = erro_calcanhar,
        )

        if phase == 'front':
            self._frente.reps.append(rep)
        else:
            self._lateral.reps.append(rep)

        return rep

    # ------------------------------------------------------------------
    # Score em tempo real (para exibição contínua no HUD durante a rep)
    # ------------------------------------------------------------------

    def score_live(
        self,
        knee_angle:   float,
        valgus_ratio: float,
        spine_angle:  float,
        heel_up:      bool,
    ) -> RepScore:
        """
        Calcula o score instantâneo sem armazenar.

        Usado pelo HUD para exibir feedback em tempo real a cada frame.
        """
        pts_profundidade              = self.calc_profundidade(knee_angle)
        pts_valgo,    erro_valgo      = self.calc_valgo(valgus_ratio)
        pts_coluna,   erro_coluna     = self.calc_coluna(spine_angle)
        pts_calcanhar, erro_calcanhar = self.calc_calcanhar(heel_up)

        return RepScore(
            profundidade   = pts_profundidade,
            valgo          = pts_valgo,
            coluna         = pts_coluna,
            calcanhar      = pts_calcanhar,
            erro_valgo     = erro_valgo,
            erro_coluna    = erro_coluna,
            erro_calcanhar = erro_calcanhar,
        )

    # ------------------------------------------------------------------
    # Apex Index — Índice de risco de lesão
    # ------------------------------------------------------------------

    @staticmethod
    def get_apex_index(
        knee_angle:   float,
        valgus_ratio: float,
        spine_angle:  float,
    ) -> dict:
        """
        Calcula o Apex Index de segurança biomecânica (0–100).

        Quanto MAIOR, mais seguro o movimento.

        Componentes:
            Valgo         — 50% (fator #1 de lesão de LCA)
            Profundidade  — 30%
            Coluna        — 20%

        Níveis:
            SAFE    → ≥ 80  (verde  #00FF88)
            CAUTION → 50–79 (amarelo #FFD700)
            RISK    → < 50  (vermelho #FF4444)

        Retorna:
            {
                'score':   float (0–100),
                'nivel':   str ('SAFE' | 'CAUTION' | 'RISK'),
                'cor':     tuple BGR,
                'fatores': {
                    'valgo':        float (0–50),
                    'profundidade': float (0–30),
                    'coluna':       float (0–20),
                },
            }
        """
        # Valgo (50 pts) — peso maior por ser fator #1 de lesão
        if valgus_ratio >= 1.0:
            pts_valgo = 50.0
        elif valgus_ratio <= 0.70:
            pts_valgo = 0.0
        else:
            pts_valgo = 50.0 * (valgus_ratio - 0.70) / (1.0 - 0.70)

        # Profundidade (30 pts) — agachamento seguro = profundo e controlado
        if knee_angle <= 100.0:
            pts_prof = 30.0
        elif knee_angle >= 130.0:
            pts_prof = 0.0
        else:
            pts_prof = 30.0 * (130.0 - knee_angle) / (130.0 - 100.0)

        # Coluna (20 pts)
        if spine_angle <= 20.0:
            pts_coluna = 20.0
        elif spine_angle >= 50.0:
            pts_coluna = 0.0
        else:
            pts_coluna = 20.0 * (50.0 - spine_angle) / (50.0 - 20.0)

        score = pts_valgo + pts_prof + pts_coluna
        score = max(0.0, min(100.0, score))

        # Determina nível e cor
        if score >= 80:
            nivel, cor = 'SAFE', COR_SAFE
        elif score >= 50:
            nivel, cor = 'CAUTION', COR_CAUTION
        else:
            nivel, cor = 'RISK', COR_RISK

        return {
            'score':   score,
            'nivel':   nivel,
            'cor':     cor,
            'fatores': {
                'valgo':        pts_valgo,
                'profundidade': pts_prof,
                'coluna':       pts_coluna,
            },
        }

    # ------------------------------------------------------------------
    # Score final da sessão
    # ------------------------------------------------------------------

    def get_total_score(self) -> dict:
        """
        Combina os melhores scores de frente e lateral em resultado final.

        Estratégia de combinação:
            - Profundidade: frente 40% + lateral 60%
            - Valgo:        frente 70% + lateral 30%
            - Coluna:       melhor entre as duas fases
            - Calcanhar:    pior entre as duas fases (conservador)

        Retorna dicionário com breakdown + total + is_apex.
        """
        melhor_frente  = self._frente.best
        melhor_lateral = self._lateral.best

        if melhor_frente is None and melhor_lateral is None:
            return {
                'total': 0.0, 'frente': None, 'lateral': None,
                'profundidade': 0.0, 'valgo': 0.0,
                'coluna': 0.0, 'calcanhar': 0.0,
                'is_apex': False,
            }

        f = melhor_frente  or melhor_lateral
        l = melhor_lateral or melhor_frente

        pts_profundidade = f.profundidade * 0.4 + l.profundidade * 0.6
        pts_valgo        = f.valgo * 0.7 + l.valgo * 0.3
        pts_coluna       = max(f.coluna, l.coluna)
        pts_calcanhar    = min(f.calcanhar, l.calcanhar)

        total = pts_profundidade + pts_valgo + pts_coluna + pts_calcanhar
        total = max(0.0, min(total, 100.0))

        return {
            'total':          total,
            'frente':         melhor_frente.as_dict()  if melhor_frente  else None,
            'lateral':        melhor_lateral.as_dict() if melhor_lateral else None,
            'profundidade':   pts_profundidade,
            'valgo':          pts_valgo,
            'coluna':         pts_coluna,
            'calcanhar':      pts_calcanhar,
            'is_apex':        total >= 100.0,
        }

    # ------------------------------------------------------------------
    # Acesso rápido para o HUD
    # ------------------------------------------------------------------

    @property
    def best_front_score(self) -> float:
        return self._frente.best_total

    @property
    def best_lateral_score(self) -> float:
        return self._lateral.best_total

    @property
    def front_rep_count(self) -> int:
        return len(self._frente.reps)

    @property
    def lateral_rep_count(self) -> int:
        return len(self._lateral.reps)
