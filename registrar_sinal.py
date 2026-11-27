import csv
import glob
import os
import time
from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import serial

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

PORTA = "COM10"
BAUD = 115200
JANELA = 800            # ~2 segundos a 400 Hz
FPS_PLOT = 30.0
PASTA_SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados", "brutos")


def ler_amostra(linha: str) -> tuple[float, float, float, float, float, float] | None:
    if "ax:" not in linha or "gx:" not in linha:
        return None
    try:
        pares = dict(item.split(":") for item in linha.split("\t"))
        return (
            float(pares["ax"]),
            float(pares["ay"]),
            float(pares["az"]),
            float(pares["gx"]),
            float(pares["gy"]),
            float(pares["gz"]),
        )
    except (ValueError, KeyError):
        return None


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
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ax", "ay", "az", "gx", "gy", "gz", "marca"])
        for t, ax, ay, az, gx, gy, gz, marca in linhas:
            w.writerow([f"{t:.6f}", f"{ax:.4f}", f"{ay:.4f}", f"{az:.4f}", f"{gx:.2f}", f"{gy:.2f}", f"{gz:.2f}", marca])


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
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    ser = serial.Serial(PORTA, BAUD, timeout=0.05)

    try:
        print("Aguardando dados do Arduino...")
        t_wait = time.perf_counter()
        while time.perf_counter() - t_wait < 8.0:
            if ser.in_waiting:
                linha = ser.readline().decode("utf-8", errors="ignore").strip()
                if ler_amostra(linha) is not None:
                    break
            else:
                time.sleep(0.01)
        ser.reset_input_buffer()
        print(f"Conectado! Os arquivos brutos serão salvos em:\n  {PASTA_SAIDA}\n")

        dados = {k: deque([0.0] * JANELA, maxlen=JANELA) for k in ("ax", "ay", "az", "gx", "gy", "gz", "std_ax")}

        estado = {
            "rotulo": "A",
            "gravando": False,
            "t_ini": 0.0,
            "buffer": [],
            "marcar_prox": False,
            "ultimo_arquivo": None,
        }

        plt.ion()
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        fig.canvas.manager.set_window_title("Gravador de Sinais Brutos IMU (Laboratório)")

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
            if estado["gravando"]:
                status = f"● GRAVANDO [{estado['rotulo']}] — ESPAÇO para salvar | ENTER marca evento | ESC cancela"
                cor = "#c5221f"
            else:
                status = f"PRONTO — Rótulo atual: [{estado['rotulo']}] | ESPAÇO: gravar | A-Z: letra | F1:AR F2:PAPEL F3:TOQUE"
                cor = "#1a73e8"
            ax1.set_title(f"{status}\nSalvos: {resumo}" + (f"  |  {extra}" if extra else ""), color=cor, fontsize=9.5)

        def on_key(event) -> None:
            k = event.key
            if k is None:
                return

            if k == " ":
                if not estado["gravando"]:
                    estado["buffer"] = []
                    estado["t_ini"] = time.perf_counter()
                    estado["gravando"] = True
                    estado["marcar_prox"] = False
                    atualizar_titulo()
                    print(f">> Gravando [{estado['rotulo']}]...")
                else:
                    estado["gravando"] = False
                    buf = estado["buffer"]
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
                estado["marcar_prox"] = True
                print("   [MARCA registrada]")

            elif k == "escape" and estado["gravando"]:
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
                    print("Rótulo: AR (caneta no ar)")
                elif k == "f2":
                    estado["rotulo"] = "PAPEL"
                    atualizar_titulo()
                    print("Rótulo: PAPEL (caneta encostada no papel)")
                elif k == "f3":
                    estado["rotulo"] = "TOQUE"
                    atualizar_titulo()
                    print("Rótulo: TOQUE (ar -> encosta -> escreve -> levanta)")
                elif len(k) == 1 and k.isalnum():
                    estado["rotulo"] = k.upper()
                    atualizar_titulo()
                    print(f"Rótulo: {estado['rotulo']}")

        fig.canvas.mpl_connect("key_press_event", on_key)
        atualizar_titulo()

        print("Controles (clique na janela do gráfico):")
        print("  F1        -> rótulo AR (testar caneta no ar)")
        print("  F2        -> rótulo PAPEL (testar caneta apoiada/parada no papel)")
        print("  F3        -> rótulo TOQUE (ar -> encosta -> escreve -> levanta; use ENTER para marcar toques)")
        print("  A-Z / 0-9 -> rótulo da letra (ex.: A, B, C, O)")
        print("  ESPAÇO    -> iniciar / parar e salvar CSV bruto")
        print("  BACKSPACE -> apagar o último CSV salvo")
        print("  ESC       -> cancelar gravação atual\n")

        ultimo_plot = 0.0
        intervalo_plot = 1.0 / FPS_PLOT
        janela_std = deque([0.0] * 40, maxlen=40)

        while plt.fignum_exists(fig.number):
            novos = False
            while ser.in_waiting:
                linha = ser.readline().decode("utf-8", errors="ignore").strip()
                vals = ler_amostra(linha)
                if vals is None:
                    continue
                t_now = time.perf_counter()
                ax, ay, az, gx, gy, gz = vals
                novos = True

                dados["ax"].append(ax)
                dados["ay"].append(ay)
                dados["az"].append(az)
                dados["gx"].append(gx)
                dados["gy"].append(gy)
                dados["gz"].append(gz)

                janela_std.append(ax)
                dados["std_ax"].append(float(np.std(janela_std)))

                if estado["gravando"]:
                    marca = 1 if estado["marcar_prox"] else 0
                    estado["marcar_prox"] = False
                    estado["buffer"].append((t_now - estado["t_ini"], ax, ay, az, gx, gy, gz, marca))

            agora = time.perf_counter()
            if agora - ultimo_plot >= intervalo_plot:
                if novos:
                    for k, ln in linhas_acc.items():
                        ln.set_ydata(dados[k])
                    for k, ln in linhas_gyr.items():
                        ln.set_ydata(dados[k])
                    linha_std_ax.set_ydata(dados["std_ax"])
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                ultimo_plot = agora
            else:
                time.sleep(0.002)

    except KeyboardInterrupt:
        pass
    finally:
        if ser.is_open:
            ser.close()
        plt.close("all")


if __name__ == "__main__":
    main()
