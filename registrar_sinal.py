"""
Gravador de Sinais Brutos IMU (Laboratório) — captura bruta a 400 Hz com marcas manuais.

Uso:
  python Projeto/registrar_sinal.py --porta COM10
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import threading
import time
from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from imu_pipeline import PASTA_DADOS_BRUTOS, AmostraIMU, LeitorSerialIMU, desativar_atalhos_matplotlib

desativar_atalhos_matplotlib(mpl)

PORTA_PADRAO = "COM10"
JANELA = 800
FPS_PLOT = 30.0
PASTA_SAIDA = PASTA_DADOS_BRUTOS


def proximo_caminho(rotulo: str) -> str:
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    nums = [
        int(partes[1])
        for p in glob.glob(os.path.join(PASTA_SAIDA, f"{rotulo}_*.csv"))
        if len(partes := os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)) == 2 and partes[1].isdigit()
    ]
    return os.path.join(PASTA_SAIDA, f"{rotulo}_{(max(nums) + 1) if nums else 1:03d}.csv")


def salvar_csv(caminho: str, linhas: list[tuple[float, float, float, float, float, float, float, int]]) -> None:
    t0 = linhas[0][0]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ax", "ay", "az", "gx", "gy", "gz", "marca"])
        for t, ax, ay, az, gx, gy, gz, marca in linhas:
            w.writerow([f"{t - t0:.6f}", f"{ax:.4f}", f"{ay:.4f}", f"{az:.4f}", f"{gx:.2f}", f"{gy:.2f}", f"{gz:.2f}", marca])


def main() -> None:
    parser = argparse.ArgumentParser(description="Gravador de sinais brutos IMU")
    parser.add_argument("--porta", default=PORTA_PADRAO)
    args = parser.parse_args()

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    leitor = LeitorSerialIMU(args.porta)
    leitor.iniciar()

    try:
        print(f"Conectando em {args.porta}...")
        leitor.aguardar_primeira_amostra(timeout=8.0)
        leitor.limpar_buffers()

        dados = {k: deque([0.0] * JANELA, maxlen=JANELA) for k in ("ax", "ay", "az", "gx", "gy", "gz", "std_ax")}
        buf_lock = threading.Lock()
        estado = {"rotulo": "A", "gravando": False, "buffer": [], "marcar": False, "ultimo": None}

        def on_amostra(am: AmostraIMU) -> None:
            with buf_lock:
                if estado["gravando"]:
                    marca = 1 if estado["marcar"] else 0
                    estado["marcar"] = False
                    estado["buffer"].append((am.t_s, am.ax, am.ay, am.az, am.gx, am.gy, am.gz, marca))

        leitor.definir_callback(on_amostra)

        plt.ion()
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        fig.canvas.manager.set_window_title("Gravador de Sinais Brutos IMU")

        linhas_acc = {k: ax1.plot(dados[k], label=k, lw=1.2)[0] for k in ("ax", "ay", "az")}
        ax1.set_ylim(-2.5, 2.5); ax1.set_ylabel("Acel. (g)"); ax1.grid(True, alpha=0.3); ax1.legend(loc="upper right")

        linhas_gyr = {k: ax2.plot(dados[k], label=k, lw=1.2)[0] for k in ("gx", "gy", "gz")}
        ax2.set_ylim(-300, 300); ax2.set_ylabel("Giro. (dps)"); ax2.grid(True, alpha=0.3); ax2.legend(loc="upper right")

        (linha_std,) = ax3.plot(dados["std_ax"], color="#d93025", lw=1.4, label="std(ax)")
        ax3.set_ylim(0.0, 0.35); ax3.set_ylabel("Instab. ax (g)"); ax3.set_xlabel("Amostras"); ax3.grid(True, alpha=0.3); ax3.legend(loc="upper right")

        def atualizar_titulo(extra: str = "") -> None:
            hz = leitor.taxa_hz_estimada
            if estado["gravando"]:
                status, cor = f"● GRAVANDO [{estado['rotulo']}] ({hz:.0f} Hz) — ESPAÇO salva | ENTER marca | ESC cancela", "#c5221f"
            else:
                status, cor = f"PRONTO [{estado['rotulo']}] ({hz:.0f} Hz) | ESPAÇO: gravar | A-Z | F1:AR F2:PAPEL F3:TOQUE", "#1a73e8"
            ax1.set_title(status + (f"  |  {extra}" if extra else ""), color=cor, fontsize=9.5)

        def on_key(event) -> None:
            k = event.key
            if not k:
                return
            if k == " ":
                if not estado["gravando"]:
                    with buf_lock:
                        estado["buffer"], estado["marcar"], estado["gravando"] = [], False, True
                    atualizar_titulo()
                else:
                    with buf_lock:
                        estado["gravando"] = False
                        buf = list(estado["buffer"])
                    if len(buf) < 10:
                        atualizar_titulo("Muito curto, descartado")
                        return
                    caminho = proximo_caminho(estado["rotulo"])
                    salvar_csv(caminho, buf)
                    estado["ultimo"] = caminho
                    dur = buf[-1][0] - buf[0][0]
                    fs = (len(buf) - 1) / max(dur, 1e-3)
                    atualizar_titulo(f"Salvo {os.path.basename(caminho)} ({len(buf)} pts, {dur:.2f}s, {fs:.0f} Hz)")
            elif k == "enter" and estado["gravando"]:
                with buf_lock:
                    estado["marcar"] = True
            elif k == "escape" and estado["gravando"]:
                with buf_lock:
                    estado["gravando"], estado["buffer"] = False, []
                atualizar_titulo("Cancelado")
            elif k == "backspace" and not estado["gravando"] and estado["ultimo"] and os.path.exists(estado["ultimo"]):
                os.remove(estado["ultimo"])
                atualizar_titulo(f"Removido {os.path.basename(estado['ultimo'])}")
                estado["ultimo"] = None
            elif not estado["gravando"]:
                if k in ("f1", "f2", "f3"):
                    estado["rotulo"] = {"f1": "AR", "f2": "PAPEL", "f3": "TOQUE"}[k]
                    atualizar_titulo()
                elif len(k) == 1 and k.isalnum():
                    estado["rotulo"] = k.upper()
                    atualizar_titulo()

        fig.canvas.mpl_connect("key_press_event", on_key)
        atualizar_titulo()

        ultimo_plot = ultimo_titulo = 0.0
        janela_std = deque([0.0] * 40, maxlen=40)

        while plt.fignum_exists(fig.number):
            lote = leitor.drenar()
            for am in lote:
                dados["ax"].append(am.ax); dados["ay"].append(am.ay); dados["az"].append(am.az)
                dados["gx"].append(am.gx); dados["gy"].append(am.gy); dados["gz"].append(am.gz)
                janela_std.append(am.ax)
                dados["std_ax"].append(float(np.std(janela_std)))

            agora = time.perf_counter()
            if agora - ultimo_plot >= 1.0 / FPS_PLOT:
                if lote:
                    for k, ln in (*linhas_acc.items(), *linhas_gyr.items()):
                        ln.set_ydata(dados[k])
                    linha_std.set_ydata(dados["std_ax"])
                if agora - ultimo_titulo >= 0.5:
                    atualizar_titulo()
                    ultimo_titulo = agora
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                ultimo_plot = agora
            else:
                time.sleep(0.002)

    except KeyboardInterrupt:
        pass
    finally:
        leitor.definir_callback(None)
        leitor.fechar()
        plt.close("all")


if __name__ == "__main__":
    main()
