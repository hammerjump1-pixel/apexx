# Red Bull Apex — Real-Time Squat Analyzer

## Contexto do Projeto
Demo para campeonato nacional Red Bull. Sistema de análise de agachamento
em tempo real com visão computacional. Telão vertical 43" (1080x1920).
Público geral, sessão de 20-30 segundos por pessoa, alto volume.

## Stack
- Python 3.11+
- MediaPipe (pose estimation)
- OpenCV (captura + rendering)
- Pygame (áudio + partículas)
- JSON (ranking persistido localmente)

## Estrutura do Projeto
```
redbull-apex/
├── main.py              # Orquestrador do fluxo principal
├── pose_detector.py     # Câmera, MediaPipe, cálculo de ângulos
├── scorer.py            # Lógica de pontuação por critério
├── hud.py               # Rendering do HUD neon no frame
├── ranking.py           # Top 10, persistência, exibição
├── audio.py             # Sons de transição e Apex
├── assets/
│   ├── sounds/          # beep.wav, apex.wav, transition.wav
│   └── fonts/           # Fonte monoespaçada futurista
├── data/
│   └── ranking.json     # Ranking persistido entre sessões
├── requirements.txt
└── CLAUDE.md
```

## Fluxo da Sessão
1. **CALIBRAÇÃO** — pessoa entra no frame, sistema detecta esqueleto
2. **FRENTE** — 2 agachamentos frontais
   - Detecta início/fim do agachamento por ângulo do joelho
   - Captura o melhor frame (menor ângulo de joelho)
3. **TRANSIÇÃO** — som + seta animada "VIRE DE LADO" na tela
4. **LATERAL** — 2 agachamentos de perfil
   - Detecta início/fim do agachamento
   - Captura o melhor frame
5. **RESULTADO** — freeze do melhor frame, score, ranking atualizado
6. **RESET** — 3 segundos e volta para tela de espera

## Sistema de Scoring (100 pts total)
| Critério | Pontos | Como medir |
|---|---|---|
| Profundidade (joelho ≤ 90°) | 40 pts | Ângulo hip-knee-ankle < 90° |
| Valgo dinâmico (joelhos alinhados) | 30 pts | Distância horizontal joelhos vs tornozelos |
| Coluna neutra (inclinação < 45°) | 20 pts | Ângulo shoulder-hip vertical |
| Calcanhar no chão | 10 pts | Posição Y do ankle vs hip |

Scoring é proporcional — ex: joelho em 95° = ~38/40 pts, não zero.

## HUD Visual
- **Esqueleto neon**: linhas desenhadas com double Gaussian blur para efeito glow
- **Cor padrão**: azul #00BFFF
- **Cor de erro**: vermelho #FF4444 (valgo ou calcanhar levantado)
- **Cor de acerto**: verde #00FF88 (critério perfeito)
- **Caixas flutuantes**: ângulos em tempo real ao lado das articulações
  - Formato: `KNEE: 87°` / `SPINE: 12°`
- **Ranking**: sempre visível na base da tela, Top 10
- **Barra de progresso**: contador de agachamentos (1/2, 2/2)

## Apex Achieved (nota = 100)
- Tela escurece (overlay preto semi-transparente)
- Som de impacto (`apex.wav`)
- Partículas neon surgem das costas do esqueleto (shoulder landmarks)
- Texto central: `PERFECT FORM` / `APEX ACHIEVED`
- Duração: 3 segundos antes do ranking aparecer

## Articulações Monitoradas (MediaPipe Pose)
```python
# Frente
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12

# Lateral (usar lado com maior visibilidade/confiança)
SHOULDER, HIP, KNEE, ANKLE = lado dominante
```

## Detecção de Agachamento
- **Posição em pé**: ângulo joelho > 160°
- **Ponto mais baixo**: ângulo joelho < 100°
- Um rep é contado quando: desce abaixo de 100° E sobe acima de 150°
- Melhor frame = frame com menor ângulo de joelho durante a descida

## Constraints Importantes
- Roda 100% offline (sem internet no evento)
- Câmera única RGB, sem depth sensor
- Resolução alvo: 1080x1920 (portrait)
- Windows 11
- Performance: mínimo 30fps com HUD ativo
- Não pedir nome — ranking usa número sequencial (Atleta #1, #2...)
- Ranking reseta manualmente via tecla `R`

## Convenções de Código
- Funções de cálculo de ângulo retornam sempre em graus (float)
- Coordenadas sempre normalizadas (0.0 a 1.0) até o momento do draw
- Cada módulo tem seu próprio loop de estado interno
- Sem dependências externas além das listadas no requirements.txt
- Comentários em português