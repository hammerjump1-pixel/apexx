"""
ranking.py — Gerenciamento do ranking de atletas e persistência local.

Responsabilidades:
- Carregar o ranking persistido de data/ranking.json ao iniciar
- Manter os Top 10 scores em memória durante a sessão
- Inserir novo resultado ao fim de cada sessão (id sequencial, sem nome)
- Salvar o ranking atualizado em data/ranking.json após cada inserção
- Fornecer lista ordenada (maior score primeiro) para exibição no HUD
- Suportar reset manual via tecla R no main.py
"""

from __future__ import annotations
import json
import os
from datetime import datetime

# Caminho do arquivo de persistência relativo a este módulo
_DIR      = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(_DIR, 'data', 'ranking.json')

# Número máximo de entradas mantidas
TOP_N = 10


class Ranking:
    """
    Gerencia o ranking persistido localmente em JSON.

    Estrutura de cada entrada:
        {
            "id":        1,                       # sequencial global, nunca reseta
            "atleta":    "Atleta #1",             # exibido no HUD
            "score":     87.5,                    # float 0–100
            "timestamp": "2026-03-14T15:30:00"   # ISO 8601 local
        }

    O campo "id" é baseado no total histórico de atletas — nunca repete,
    mesmo após reset. O próximo_id é salvo separadamente no JSON.
    """

    def __init__(self):
        self._ranking:    list[dict] = []
        self._proximo_id: int        = 1
        self._carregar()

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def _carregar(self) -> None:
        """
        Lê data/ranking.json e popula o estado interno.

        Tolerante a arquivo ausente, corrompido ou estrutura inválida.
        """
        try:
            with open(JSON_PATH, 'r', encoding='utf-8') as f:
                dados = json.load(f)
            self._ranking     = dados.get('ranking', [])
            self._proximo_id  = dados.get('proximo_id', self._proximo_id)
        except FileNotFoundError:
            self._ranking    = []
            self._proximo_id = 1
        except (json.JSONDecodeError, KeyError):
            # Arquivo corrompido → inicia do zero sem perder a sessão
            self._ranking    = []
            self._proximo_id = 1

        # Garante ordem correta na memória após carga
        self._ordenar()

    def _salvar(self) -> None:
        """
        Persiste o estado atual em data/ranking.json.

        Cria o diretório data/ se não existir.
        Silencioso em caso de erro de I/O (evento ao vivo).
        """
        try:
            os.makedirs(os.path.dirname(JSON_PATH), exist_ok=True)
            dados = {
                'proximo_id': self._proximo_id,
                'ranking':    self._ranking,
            }
            with open(JSON_PATH, 'w', encoding='utf-8') as f:
                json.dump(dados, f, ensure_ascii=False, indent=2)
        except OSError:
            pass  # Falha silenciosa — não interrompe o fluxo do evento

    def _ordenar(self) -> None:
        """Ordena a lista em memória: maior score primeiro."""
        self._ranking.sort(key=lambda e: e.get('score', 0), reverse=True)

    # ------------------------------------------------------------------
    # Interface pública
    # ------------------------------------------------------------------

    def add_score(self, score: float) -> dict:
        """
        Registra um novo score, mantém Top 10 e persiste.

        Parâmetros:
            score: pontuação final da sessão (float 0–100)

        Retorna:
            A entrada criada (dict), útil para obter o id/atleta atribuído.
        """
        entrada = {
            'id':        self._proximo_id,
            'atleta':    f'Atleta #{self._proximo_id}',
            'score':     round(score, 1),
            'timestamp': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        }
        self._proximo_id += 1
        self._ranking.append(entrada)
        self._ordenar()

        # Mantém apenas os Top N
        if len(self._ranking) > TOP_N:
            self._ranking = self._ranking[:TOP_N]

        self._salvar()
        return entrada

    def get_ranking(self) -> list[dict]:
        """
        Retorna cópia da lista ordenada (maior score primeiro).

        A cópia evita mutações externas no estado interno.
        """
        return list(self._ranking)

    def get_position(self, score: float) -> int:
        """
        Retorna a posição que o score ocuparia no ranking atual (1-based).

        Se o score for menor que todos os Top 10, retorna TOP_N + 1
        (indicando que ficou fora do ranking).

        Parâmetros:
            score: pontuação a consultar (float)

        Retorna:
            Posição inteira ≥ 1.
        """
        for i, entrada in enumerate(self._ranking):
            if score >= entrada.get('score', 0):
                return i + 1
        # Score menor que todos os presentes no ranking
        return len(self._ranking) + 1

    def reset(self) -> None:
        """
        Limpa o ranking em memória e sobrescreve o arquivo JSON.

        O proximo_id NÃO é resetado — ids de atletas permanecem únicos
        ao longo de toda a operação do equipamento.
        """
        self._ranking = []
        self._salvar()

    def __len__(self) -> int:
        return len(self._ranking)
