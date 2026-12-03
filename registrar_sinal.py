"""
Gravador de Sinais Brutos IMU (Laboratório) — usa LeitorSerialIMU em thread dedicada
e timestamps reais `t:<micros>` do Arduino para gravar CSVs sem perda de amostras.
"""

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

from imu_pipeline import PASTA_DADOS_BRUTOS, AmostraIMU, LeitorSerialIMU

# Desativa atalhos padrão do Matplotlib para liberar A-Z sem fechar a janela
for _k in (
    "keymap.quit",
    "keymap.quit_all",
    "keymap.save",
    "keymap.fullscreen",
    "keymap.grid",
    "keymap.grid_minor",
    "keymap.xscale",
    "keymap.yscale",
    "keymap.pan",
    "keymap.zoom",
    "keymap.home",
    "keymap.back",
    "keymap.forward",
    "keymap.all_axes",
    "keymap.copy",
    "keymap.help",
):
    if _k in mpl.rcParams:
        mpl.rcParams[_k] = []

PORTA_PADRAO = "COM10"
BAUD_PADRAO = 115200
JANELA = 800            # ~2 segundos a 400 Hz
FPS_PLOT = 30.0
PASTA_SAIDA = PASTA_DADOS_BRUTOS


def proximo_caminho(rotulo: str) -> str:
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    existentes = glob.glob(os.path.join(PASTA_SAIDA, f"{rotulo}_*.csv"))
    nums = []
    for p in existentes:
        base = os.path.splitext(os.path.basename(p))[0]
        partes = base.rsplit("_", 1)
        if len(partes) == 2 and partes[1].isdigit():
            nums.append(int(partes[1]))
    prox = (max(nums) + 1) if nums else 1
    return os.path.join(PASTA_SAIDA, f"{rotulo}_{prox:03d}.csv")


def salvar_csv(caminho: str, linhas: list[tuple[float, float, float, float, float, float, float, int]]) -> None:
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    t0 = linhas[0][0]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ax", "ay", "az", "gx", "gy", "gz", "marca"])
        for t, ax, ay, az, gx, gy, gz, marca in linhas:
            w.writerow([f"{t - t0:.6f}", f"{ax:.4f}", f"{ay:.4f}", f"{az:.4f}", f"{gx:.2f}", f"{gy:.2f}", f"{gz:.2f}", marca])


def contar_gravacoes() -> dict[str, int]:
    if not os.path.isdir(PASTA_SAIDA):
        return {}
    contagem: dict[str, int] = {}
    for p in sorted(glob.glob(os.path.join(PASTA_SAIDA, "*.csv"))):
        base = os.path.splitext(os.path.basename(p))[0]
        rotulo = base.rsplit("_", 1)[0]
        contagem[rotulo] = contagem.get(rotulo, 0) + 1
    return contagem


def main() -> None:
    parser = argparse.ArgumentParser(description="Gravador de sinais brutos IMU (400 Hz sem bloqueio)")
    parser.add_argument("--porta", default=PORTA_PADRAO)
    parser.add_argument("--baud", type=int, default=BAUD_PADRAO)
    args = parser.parse_args()

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    leitor = LeitorSerialIMU(args.porta, args.baud)
    leitor.iniciar()

    try:
        print(f"Aguardando dados do Arduino em {args.porta}...")
        leitor.aguardar_primeira_amostra(timeout=8.0)
        leitor.limpar_buffers()
        ts_modo = "MCU micros()" if leitor.usa_timestamp_mcu else "PC fallback"
        print(f"Conectado! (ts: {ts_modo}) Os arquivos brutos serão salvos em:\n  {PASTA_SAIDA}\n")

        dados = {k: deque([0.0] * JANELA, maxlen=JANELA) for k in ("ax", "ay", "az", "gx", "gy", "gz", "std_ax")}
        buf_lock = threading.Lock()

        estado = {
            "rotulo": "A",
            "gravando": False,
            "buffer": [],
            "marcar_prox": False,
            "ultimo_arquivo": None,
        }

        def on_amostra_serial(am: AmostraIMU) -> None:
            with buf_lock:
                if estado["gravando"]:
                    marca = 1 if estado["marcar_prox"] else 0
                    estado["marcar_prox"] = False
                    estado["buffer"].append((am.t_s, am.ax, am.ay, am.az, am.gx, am.gy, am.gz, marca))

        leitor.definir_callback(on_amostra_serial)

        plt.ion()
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        fig.canvas.manager.set_window_title("Gravador de Sinais Brutos IMU (Thread 400Hz)")

        linhas_acc = {k: ax1.plot(dados[k], label=k, lw=1.2)[0] for k in ("ax", "ay", "az")}
        ax1.set_ylim(-2.5, 2.5)
        ax1.set_ylabel("Acel. (g)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right")

        linhas_gyr = {k: ax2.plot(dados[k], label=k, lw=1.2)[0] for k in ("gx", "gy", "gz")}
        ax2.set_ylim(-300, 300)
        ax2.set_ylabel("Giro. (dps)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right")

        (linha_std_ax,) = ax3.plot(dados["std_ax"], color="#d93025", lw=1.4, label="std(ax) janela 40 amostras")
        ax3.set_ylim(0.0, 0.35)
        ax3.set_ylabel("Instab. ax (g)")
        ax3.set_xlabel("Amostras recentes")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="upper right")

        def atualizar_titulo(extra: str = "") -> None:
            cont = contar_gravacoes()
            resumo = " ".join(f"{k}:{v}" for k, v in sorted(cont.items())) or "nenhum arquivo ainda"
            fs_now = leitor.taxa_hz_estimada
            ts_tag = "MCU" if leitor.usa_timestamp_mcu else "PC!"
            if estado["gravando"]:
                status = f"● GRAVANDO [{estado['rotulo']}] ({fs_now:.0f} Hz {ts_tag}) — ESPAÇO salva | ENTER marca | ESC cancela"
                cor = "#c5221f"
            else:
                status = f"PRONTO [{estado['rotulo']}] ({fs_now:.0f} Hz {ts_tag}) | ESPAÇO: gravar | A-Z | F1:AR F2:PAPEL F3:TOQUE"
                cor = "#1a73e8"
            ax1.set_title(f"{status}\nSalvos: {resumo}" + (f"  |  {extra}" if extra else ""), color=cor, fontsize=9.5)

        def on_key(event) -> None:
            k = event.key
            if k is None:
                return

            if k == " ":
                if not estado["gravando"]:
                    with buf_lock:
                        estado["buffer"] = []
                        estado["marcar_prox"] = False
                        estado["gravando"] = True
                    atualizar_titulo()
                    print(f">> Gravando [{estado['rotulo']}]...")
                else:
                    with buf_lock:
                        estado["gravando"] = False
                        buf = list(estado["buffer"])
                    if len(buf) < 10:
                        atualizar_titulo("Muito curto, descartado")
                        print("<< Descartado (poucas amostras).")
                        return
                    caminho = proximo_caminho(estado["rotulo"])
                    salvar_csv(caminho, buf)
                    estado["ultimo_arquivo"] = caminho
                    dur = buf[-1][0] - buf[0][0]
                    fs = (len(buf) - 1) / dur if dur > 1e-3 else 0.0
                    nome = os.path.basename(caminho)
                    atualizar_titulo(f"Salvo {nome} ({len(buf)} pts, {dur:.2f}s, {fs:.0f} Hz)")
                    print(f"<< Salvo {nome} | {len(buf)} amostras | {dur:.2f}s | {fs:.1f} Hz")

            elif k == "enter" and estado["gravando"]:
                with buf_lock:
                    estado["marcar_prox"] = True
                print("   [MARCA registrada]")

            elif k == "escape" and estado["gravando"]:
                with buf_lock:
                    estado["gravando"] = False
                    estado["buffer"] = []
                atualizar_titulo("Gravação cancelada")
                print("<< Gravação cancelada.")

            elif k == "backspace" and not estado["gravando"]:
                ult = estado["ultimo_arquivo"]
                if ult and os.path.exists(ult):
                    os.remove(ult)
                    nome = os.path.basename(ult)
                    estado["ultimo_arquivo"] = None
                    atualizar_titulo(f"Removido {nome}")
                    print(f"Arquivo removido: {nome}")

            elif not estado["gravando"]:
                if k == "f1":
                    estado["rotulo"] = "AR"
                    atualizar_titulo()
                elif k == "f2":
                    estado["rotulo"] = "PAPEL"
                    atualizar_titulo()
                elif k == "f3":
                    estado["rotulo"] = "TOQUE"
                    atualizar_titulo()
                elif len(k) == 1 and k.isalnum():
                    estado["rotulo"] = k.upper()
                    atualizar_titulo()

        fig.canvas.mpl_connect("key_press_event", on_key)
        atualizar_titulo()

        print("Controles (clique na janela do gráfico):")
        print("  F1/F2/F3  -> rótulos AR / PAPEL / TOQUE")
        print("  A-Z / 0-9 -> rótulo da letra")
        print("  ESPAÇO    -> iniciar / parar e salvar CSV bruto")
        print("  BACKSPACE -> apagar último CSV salvo | ESC -> cancelar\n")

        ultimo_plot = 0.0
        intervalo_plot = 1.0 / FPS_PLOT
        ultimo_titulo = 0.0
        janela_std = deque([0.0] * 40, maxlen=40)

        while plt.fignum_exists(fig.number):
            lote = leitor.drenar()
            novos = bool(lote)
            for am in lote:
                dados["ax"].append(am.ax)
                dados["ay"].append(am.ay)
                dados["az"].append(am.az)
                dados["gx"].append(am.gx)
                dados["gy"].append(am.gy)
                dados["gz"].append(am.gz)
                janela_std.append(am.ax)
                dados["std_ax"].append(float(np.std(janela_std)))

            agora = time.perf_counter()
            if agora - ultimo_plot >= intervalo_plot:
                if novos:
                    for k, ln in linhas_acc.items():
                        ln.set_ydata(dados[k])
                    for k, ln in linhas_gyr.items():
                        ln.set_ydata(dados[k])
                    linha_std_ax.set_ydata(dados["std_ax"])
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
