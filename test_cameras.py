"""
test_cameras.py — Detecta e exibe câmeras disponíveis nos índices 0 a 5.

Uso: python test_cameras.py

Executa dois passes:
  1. cv2.CAP_DSHOW  (DirectShow — padrão Windows)
  2. cv2.CAP_MSMF   (Media Foundation — detecta câmeras virtuais como DroidCam)

Para cada índice que abrir: exibe o frame ao vivo por 2 segundos.
"""

import time
import cv2

INDICES      = range(6)
DURACAO_EXIB = 2.0   # segundos de exibição por câmera


def _testar_backend(backend: int, nome: str) -> list[int]:
    """
    Testa todos os índices de INDICES com o backend especificado.

    Parâmetros:
        backend: cv2.CAP_DSHOW ou cv2.CAP_MSMF
        nome:    nome legível do backend para impressão

    Retorna:
        Lista de índices que funcionaram.
    """
    print(f"\n{'=' * 40}")
    print(f"Backend: {nome}")
    print(f"{'=' * 40}")

    abertas = []

    for indice in INDICES:
        print(f"  Índice {indice}... ", end='', flush=True)

        cap = cv2.VideoCapture(indice, backend)

        if not cap.isOpened():
            print("não encontrada.")
            cap.release()
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            print("abriu mas não retornou frame.")
            cap.release()
            continue

        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"OK  [{w}x{h} @ {fps:.0f}fps]")
        abertas.append(indice)

        # Exibe ao vivo por DURACAO_EXIB segundos
        titulo = f"[{nome}] Camera {indice} - {w}x{h} - Q para pular"
        t_inicio = time.time()

        while time.time() - t_inicio < DURACAO_EXIB:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.putText(frame, f"{nome}  indice:{indice}  {w}x{h}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)

            restante = DURACAO_EXIB - (time.time() - t_inicio)
            cv2.putText(frame, f"Fechando em {restante:.1f}s  (Q = pular)",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(titulo, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyWindow(titulo)

    # Resumo do backend
    print()
    if abertas:
        print(f"  Funcionando ({nome}): índices {abertas}")
    else:
        print(f"  Nenhuma câmera encontrada com {nome}.")

    return abertas


def testar_cameras() -> None:
    resultados_dshow = _testar_backend(cv2.CAP_DSHOW, "CAP_DSHOW")
    resultados_msmf  = _testar_backend(cv2.CAP_MSMF,  "CAP_MSMF")

    # Resumo final comparativo
    print(f"\n{'=' * 40}")
    print("RESUMO")
    print(f"{'=' * 40}")
    print(f"  CAP_DSHOW : {resultados_dshow if resultados_dshow else 'nenhuma'}")
    print(f"  CAP_MSMF  : {resultados_msmf  if resultados_msmf  else 'nenhuma'}")
    print(f"{'=' * 40}")


if __name__ == '__main__':
    testar_cameras()
