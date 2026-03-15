"""
audio.py — Reprodução de sons de transição e eventos especiais.

Responsabilidades:
- Inicializar o mixer do Pygame para reprodução de áudio
- Carregar sons de assets/sounds/: beep.wav, transition.wav, apex.wav
- Gerar beep sintético com numpy quando o arquivo .wav não existir
  (garante operação sem assets — resiliência em evento ao vivo)
- Expor play_beep(), play_transition(), play_apex(), play_countdown()
"""

from __future__ import annotations
import os
import math
import numpy as np
import pygame

# Caminho da pasta de sons relativo a este módulo
_DIR        = os.path.dirname(os.path.abspath(__file__))
SOUNDS_DIR  = os.path.join(_DIR, 'assets', 'sounds')

# Parâmetros do mixer
SAMPLE_RATE = 44100
CHANNELS    = 2      # estéreo
BIT_DEPTH   = -16   # 16-bit signed (formato pygame)


def _gerar_tom(
    frequencia: float,
    duracao: float,
    volume: float = 0.5,
    fade_pct: float = 0.1,
) -> pygame.sndarray.make_sound:
    """
    Gera um tom senoidal puro como pygame.Sound via numpy.

    Aplica fade-in e fade-out proporcional para evitar clique de início/fim.

    Parâmetros:
        frequencia: Hz do tom (ex: 440 = lá)
        duracao:    duração em segundos
        volume:     amplitude 0.0–1.0
        fade_pct:   porcentagem de fade nas bordas (0.0–0.5)

    Retorna:
        Instância de pygame.Sound pronta para .play()
    """
    n_amostras = int(SAMPLE_RATE * duracao)
    t = np.linspace(0, duracao, n_amostras, endpoint=False)

    # Tom senoidal
    onda = np.sin(2 * math.pi * frequencia * t) * volume

    # Envelope de fade para eliminar cliques
    fade_amostras = max(1, int(n_amostras * fade_pct))
    envelope = np.ones(n_amostras)
    envelope[:fade_amostras]  = np.linspace(0, 1, fade_amostras)
    envelope[-fade_amostras:] = np.linspace(1, 0, fade_amostras)
    onda *= envelope

    # Converte para int16 e duplica para estéreo
    amostras_int16 = (onda * 32767).astype(np.int16)
    estereo = np.column_stack([amostras_int16, amostras_int16])

    return pygame.sndarray.make_sound(estereo)


def _gerar_acorde(
    frequencias: list[float],
    duracao: float,
    volume: float = 0.4,
) -> pygame.sndarray.make_sound:
    """
    Gera um acorde (soma de senoides) como pygame.Sound.

    Parâmetros:
        frequencias: lista de Hz (ex: [261, 329, 392] = Dó maior)
        duracao:     duração em segundos
        volume:      amplitude total 0.0–1.0
    """
    n_amostras = int(SAMPLE_RATE * duracao)
    t = np.linspace(0, duracao, n_amostras, endpoint=False)

    onda = np.zeros(n_amostras)
    for freq in frequencias:
        onda += np.sin(2 * math.pi * freq * t)

    # Normaliza para evitar clipping
    max_amp = np.max(np.abs(onda))
    if max_amp > 0:
        onda = onda / max_amp * volume

    # Fade rápido nas bordas
    fade = max(1, int(n_amostras * 0.05))
    onda[:fade]  *= np.linspace(0, 1, fade)
    onda[-fade:] *= np.linspace(1, 0, fade)

    amostras_int16 = (onda * 32767).astype(np.int16)
    estereo = np.column_stack([amostras_int16, amostras_int16])
    return pygame.sndarray.make_sound(estereo)


def _carregar_ou_sintetizar(
    nome_arquivo: str,
    gerador,
) -> pygame.mixer.Sound | None:
    """
    Tenta carregar o arquivo WAV; se ausente, usa o gerador sintético.

    Parâmetros:
        nome_arquivo: nome do arquivo em assets/sounds/ (ex: 'beep.wav')
        gerador:      callable sem argumentos que retorna pygame.Sound

    Retorna:
        pygame.Sound ou None em caso de falha total (mixer não iniciado).
    """
    caminho = os.path.join(SOUNDS_DIR, nome_arquivo)
    if os.path.isfile(caminho):
        try:
            return pygame.mixer.Sound(caminho)
        except pygame.error:
            pass  # Arquivo inválido → cai no sintético

    # Fallback sintético
    try:
        return gerador()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Classe principal
# ---------------------------------------------------------------------------

class Audio:
    """
    Gerencia a reprodução de todos os sons do sistema.

    Uso:
        audio = Audio()
        audio.play_beep()
        audio.play_countdown()   # antes de iniciar
        audio.play_transition()  # ao mudar para fase lateral
        audio.play_apex()        # score == 100
    """

    def __init__(self):
        self._iniciado = False
        self._sons: dict[str, pygame.mixer.Sound | None] = {}
        self._inicializar_mixer()
        self._carregar_sons()

    # ------------------------------------------------------------------
    # Inicialização
    # ------------------------------------------------------------------

    def _inicializar_mixer(self) -> None:
        """
        Inicializa o mixer do Pygame com parâmetros de áudio padrão.

        Tolerante a ambientes sem dispositivo de áudio (headless / evento).
        """
        try:
            if not pygame.get_init():
                pygame.init()
            pygame.mixer.pre_init(
                frequency=SAMPLE_RATE,
                size=BIT_DEPTH,
                channels=CHANNELS,
                buffer=512,
            )
            pygame.mixer.init()
            self._iniciado = True
        except pygame.error:
            # Sem saída de áudio disponível — ignora silenciosamente
            self._iniciado = False

    def _carregar_sons(self) -> None:
        """
        Carrega (ou sintetiza) cada som necessário.

        Dicionário resultante:
            'beep'       → confirmação de rep
            'transition' → transição frente→lateral
            'apex'       → Apex Achieved (impacto grave)
            'countdown'  → tom de contagem regressiva (curto)
        """
        if not self._iniciado:
            return

        # beep.wav — tom médio-agudo curto (880 Hz, 0.12s)
        self._sons['beep'] = _carregar_ou_sintetizar(
            'beep.wav',
            lambda: _gerar_tom(880, 0.12, volume=0.55),
        )

        # transition.wav — acorde ascendente (500ms)
        self._sons['transition'] = _carregar_ou_sintetizar(
            'transition.wav',
            lambda: _gerar_acorde([523, 659, 784], 0.5, volume=0.5),
        )

        # apex.wav — acorde poderoso grave + agudo (1.2s)
        self._sons['apex'] = _carregar_ou_sintetizar(
            'apex.wav',
            lambda: _gerar_acorde([130, 261, 523, 1046], 1.2, volume=0.65),
        )

        # countdown (sintético sempre — sem arquivo correspondente)
        self._sons['countdown'] = (
            _gerar_tom(660, 0.08, volume=0.4) if self._iniciado else None
        )

    # ------------------------------------------------------------------
    # Interface pública
    # ------------------------------------------------------------------

    def _tocar(self, chave: str) -> None:
        """Toca o som identificado por chave, se disponível."""
        som = self._sons.get(chave)
        if som is not None:
            try:
                som.play()
            except pygame.error:
                pass

    def play_beep(self) -> None:
        """Toca o beep de confirmação ao completar uma rep válida."""
        self._tocar('beep')

    def play_transition(self) -> None:
        """Toca o som de transição ao mudar de fase frente → lateral."""
        self._tocar('transition')

    def play_apex(self) -> None:
        """Toca o som de impacto ao atingir Apex Achieved (score 100)."""
        self._tocar('apex')

    def play_countdown(self, n: int = 3) -> None:
        """
        Toca n beeps curtos em sequência para contagem regressiva.

        Usa pygame.time.delay entre cada beep para garantir a sequência.
        Deve ser chamado em thread separada ou antes do loop principal
        para não bloquear o vídeo.

        Parâmetros:
            n: número de beeps (padrão: 3)
        """
        som = self._sons.get('countdown')
        if som is None:
            return

        for i in range(n):
            try:
                som.play()
                # Aguarda o som terminar antes do próximo
                pygame.time.delay(int(som.get_length() * 1000) + 180)
            except pygame.error:
                break

    def stop_all(self) -> None:
        """Para todos os sons em reprodução (útil no reset de sessão)."""
        if self._iniciado:
            try:
                pygame.mixer.stop()
            except pygame.error:
                pass

    def quit(self) -> None:
        """Libera o mixer ao encerrar o sistema."""
        if self._iniciado:
            try:
                pygame.mixer.quit()
            except pygame.error:
                pass
