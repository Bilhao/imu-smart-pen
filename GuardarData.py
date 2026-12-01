"""Captura, visualização e exportação dos seis sinais da IMU da caneta."""

from __future__ import annotations

import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import serial
from matplotlib.widgets import Button, CheckButtons
from matplotlib.ticker import MultipleLocator


PORTA = "COM10"
BAUD = 115200
TEMPO_JANELA_AO_VIVO = 10.0
FREQUENCIA_PLOT = 30.0
TEMPO_ESPERA_INICIAL = 8.0
FREQUENCIA_AMOSTRAGEM_ESTIMADA = 400
PASTA_SAIDA = Path(__file__).resolve().parent / "dados" / "gravacoes"
VARIAVEIS = ("ax", "ay", "az", "gx", "gy", "gz")
COLUNAS = ("t_s", *VARIAVEIS)


def ler_amostra(linha: str) -> tuple[float, float, float, float, float, float] | None:
    """Interpreta uma linha serial no formato enviado por caneta_imu.ino."""
    try:
        pares = dict(item.split(":", 1) for item in linha.split("\t"))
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


def aguardar_dados(ser: serial.Serial) -> None:
    inicio = time.perf_counter()
    while time.perf_counter() - inicio < TEMPO_ESPERA_INICIAL:
        if ser.in_waiting:
            linha = ser.readline().decode("utf-8", errors="ignore").strip()
            if ler_amostra(linha) is not None:
                ser.reset_input_buffer()
                return
        else:
            time.sleep(0.01)
    raise TimeoutError(
        f"Nenhuma amostra válida recebida na porta {PORTA} em "
        f"{TEMPO_ESPERA_INICIAL:.0f} segundos."
    )


def proximo_caminho() -> Path:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    base = datetime.now().strftime("imu_%Y%m%d_%H%M%S")
    caminho = PASTA_SAIDA / f"{base}.csv"
    sufixo = 1
    while caminho.exists():
        caminho = PASTA_SAIDA / f"{base}_{sufixo:03d}.csv"
        sufixo += 1
    return caminho


def salvar_csv(caminho: Path, amostras: list[tuple[float, ...]]) -> None:
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(COLUNAS)
        escritor.writerows(
            (f"{amostra[0]:.6f}", *(f"{valor:.4f}" for valor in amostra[1:]))
            for amostra in amostras
        )


def carregar_csv(caminho: Path) -> list[tuple[float, ...]]:
    """Lê gravações deste script e os CSVs brutos já usados no projeto."""
    with caminho.open("r", newline="", encoding="utf-8-sig") as arquivo:
        leitor = csv.DictReader(arquivo)
        nomes = leitor.fieldnames or []
        coluna_tempo = next((nome for nome in ("t_s", "tempo_s") if nome in nomes), None)
        faltantes = [nome for nome in VARIAVEIS if nome not in nomes]
        if coluna_tempo is None or faltantes:
            raise ValueError(
                "CSV incompatível: esperadas as colunas t_s/tempo_s e "
                + ", ".join(VARIAVEIS)
                + "."
            )
        return [
            tuple(float(linha[coluna]) for coluna in (coluna_tempo, *VARIAVEIS))
            for linha in leitor
        ]


def criar_grafico(
    amostras: list[tuple[float, ...]],
    variaveis_visiveis: set[str],
    titulo: str,
):
    figura, (ax_acc, ax_gyr) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    figura.suptitle(titulo)
    tempos = [amostra[0] for amostra in amostras]

    for indice, nome in enumerate(VARIAVEIS):
        eixo = ax_acc if indice < 3 else ax_gyr
        valores = [amostra[indice + 1] for amostra in amostras]
        eixo.plot(tempos, valores, label=nome, linewidth=0.9, visible=nome in variaveis_visiveis)

    ax_acc.set_ylabel("Aceleração (g)")
    ax_acc.set_title("Acelerómetro")
    ax_gyr.set_ylabel("Velocidade angular (°/s)")
    ax_gyr.set_title("Giroscópio")
    ax_gyr.set_xlabel("Tempo (s)")
    for eixo in (ax_acc, ax_gyr):
        eixo.grid(True, alpha=0.3)
        eixo.legend(loc="upper right", ncol=3)
        eixo.xaxis.set_major_locator(MultipleLocator(10))
    if tempos:
        ax_gyr.set_xlim(0, max(10, tempos[-1]))
    figura.tight_layout()
    return figura


def main() -> None:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    ser = serial.Serial(PORTA, BAUD, timeout=0.05)
    captura: list[tuple[float, ...]] = []
    gravando = False
    inicio_captura: float | None = None
    inicio_fluxo: float | None = None
    ultimo_tempo = 0.0
    ultimo_arquivo: Path | None = None
    canais_visiveis = set(VARIAVEIS)

    try:
        print(f"Aguardando dados do Arduino na porta {PORTA}...")
        aguardar_dados(ser)
        print(f"Conectado. Gravações serão guardadas em:\n  {PASTA_SAIDA}")

        tamanho_janela = int(TEMPO_JANELA_AO_VIVO * FREQUENCIA_AMOSTRAGEM_ESTIMADA)
        tempos_ao_vivo: deque[float] = deque(maxlen=tamanho_janela)
        dados_ao_vivo = {
            nome: deque(maxlen=tamanho_janela) for nome in VARIAVEIS
        }

        plt.ion()
        figura, (ax_acc, ax_gyr) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        figura.canvas.manager.set_window_title("Guardar dados da IMU")
        figura.subplots_adjust(right=0.82, bottom=0.17, hspace=0.35)
        linhas = {}
        for indice, nome in enumerate(VARIAVEIS):
            eixo = ax_acc if indice < 3 else ax_gyr
            linhas[nome] = eixo.plot([], [], label=nome, linewidth=1.0)[0]

        ax_acc.set_title("Acelerómetro ao vivo (g)")
        ax_acc.set_ylabel("Aceleração (g)")
        ax_acc.set_ylim(-2.5, 2.5)
        ax_gyr.set_title("Giroscópio ao vivo (°/s)")
        ax_gyr.set_ylabel("Velocidade angular (°/s)")
        ax_gyr.set_ylim(-300, 300)
        ax_gyr.set_xlabel("Tempo (s) — últimos 10 segundos")
        for eixo in (ax_acc, ax_gyr):
            eixo.grid(True, alpha=0.3)
            eixo.legend(loc="upper right", ncol=3)

        ax_check = figura.add_axes((0.85, 0.42, 0.12, 0.34))
        checks = CheckButtons(ax_check, VARIAVEIS, [True] * len(VARIAVEIS))
        ax_check.set_title("Mostrar eixos", fontsize=9)

        ax_gravar = figura.add_axes((0.10, 0.05, 0.18, 0.07))
        botao_gravar = Button(ax_gravar, "Iniciar gravação")
        ax_abrir = figura.add_axes((0.32, 0.05, 0.18, 0.07))
        botao_abrir = Button(ax_abrir, "Abrir gravação")
        ax_ultimo = figura.add_axes((0.54, 0.05, 0.18, 0.07))
        botao_ultimo = Button(ax_ultimo, "Mostrar último")
        texto_estado = figura.text(0.10, 0.135, "Ao vivo — pronto para gravar", color="#1a73e8")

        def alternar_canal(nome: str) -> None:
            if nome in canais_visiveis:
                canais_visiveis.remove(nome)
            else:
                canais_visiveis.add(nome)
            linhas[nome].set_visible(nome in canais_visiveis)
            figura.canvas.draw_idle()

        def mostrar_gravacao(caminho: Path) -> None:
            amostras = carregar_csv(caminho)
            if not amostras:
                raise ValueError(f"O ficheiro não contém amostras: {caminho}")
            grafico = criar_grafico(
                amostras, canais_visiveis, f"Gravação: {caminho.stem}"
            )
            grafico.show()

        def alternar_gravacao(_: object) -> None:
            nonlocal gravando, inicio_captura, captura, ultimo_arquivo
            if not gravando:
                captura = []
                inicio_captura = None
                gravando = True
                botao_gravar.label.set_text("Parar e guardar")
                texto_estado.set_text("A GRAVAR — todos os seis eixos serão guardados")
                texto_estado.set_color("#c5221f")
                print("Gravação iniciada.")
                return

            gravando = False
            botao_gravar.label.set_text("Iniciar gravação")
            if not captura:
                texto_estado.set_text("Nenhuma amostra capturada; gravação não guardada")
                texto_estado.set_color("#e37400")
                print("Nenhuma amostra foi capturada.")
                return

            caminho_csv = proximo_caminho()
            salvar_csv(caminho_csv, captura)
            caminho_png = caminho_csv.with_suffix(".png")
            grafico = criar_grafico(
                captura, canais_visiveis, f"Gravação: {caminho_csv.stem}"
            )
            grafico.savefig(caminho_png, dpi=160, bbox_inches="tight")
            grafico.show()
            ultimo_arquivo = caminho_csv
            duracao = captura[-1][0]
            texto_estado.set_text(
                f"Guardado: {caminho_csv.name} e {caminho_png.name} "
                f"({len(captura)} amostras, {duracao:.1f} s)"
            )
            texto_estado.set_color("#188038")
            print(
                f"Gravação guardada: {caminho_csv}\n"
                f"Gráfico guardado: {caminho_png}\n"
                f"{len(captura)} amostras, {duracao:.2f} s."
            )

        def abrir_gravacao(_: object) -> None:
            import tkinter as tk
            from tkinter import filedialog

            raiz = tk.Tk()
            raiz.withdraw()
            try:
                selecionado = filedialog.askopenfilename(
                    title="Abrir dados gravados",
                    initialdir=str(PASTA_SAIDA.parent),
                    filetypes=(("Ficheiros CSV", "*.csv"), ("Todos os ficheiros", "*.*")),
                )
            finally:
                raiz.destroy()
            if selecionado:
                mostrar_gravacao(Path(selecionado))

        def mostrar_ultimo(_: object) -> None:
            if ultimo_arquivo is None:
                print("Ainda não há uma gravação nesta sessão.")
                texto_estado.set_text("Ainda não há uma gravação guardada nesta sessão")
                return
            mostrar_gravacao(ultimo_arquivo)

        checks.on_clicked(alternar_canal)
        botao_gravar.on_clicked(alternar_gravacao)
        botao_abrir.on_clicked(abrir_gravacao)
        botao_ultimo.on_clicked(mostrar_ultimo)

        print("Use os botões na janela para gravar, abrir um CSV ou rever a última gravação.")
        ultimo_plot = 0.0
        intervalo_plot = 1.0 / FREQUENCIA_PLOT

        while plt.fignum_exists(figura.number):
            novos_dados = False
            while ser.in_waiting:
                linha = ser.readline().decode("utf-8", errors="ignore").strip()
                valores = ler_amostra(linha)
                if valores is None:
                    continue
                agora = time.perf_counter()
                if inicio_fluxo is None:
                    inicio_fluxo = agora
                tempo_fluxo = agora - inicio_fluxo
                tempos_ao_vivo.append(tempo_fluxo)
                for nome, valor in zip(VARIAVEIS, valores):
                    dados_ao_vivo[nome].append(valor)
                if gravando:
                    if inicio_captura is None:
                        inicio_captura = agora
                    captura.append((agora - inicio_captura, *valores))
                ultimo_tempo = tempo_fluxo
                novos_dados = True

            agora = time.perf_counter()
            if agora - ultimo_plot >= intervalo_plot:
                if novos_dados and tempos_ao_vivo:
                    for nome, linha in linhas.items():
                        linha.set_data(tempos_ao_vivo, dados_ao_vivo[nome])
                    ax_gyr.set_xlim(
                        max(0.0, ultimo_tempo - TEMPO_JANELA_AO_VIVO),
                        max(TEMPO_JANELA_AO_VIVO, ultimo_tempo),
                    )
                figura.canvas.draw_idle()
                figura.canvas.flush_events()
                ultimo_plot = agora
            else:
                time.sleep(0.002)

    except KeyboardInterrupt:
        print("\nCaptura interrompida.")
    finally:
        if gravando and captura:
            caminho_csv = proximo_caminho()
            salvar_csv(caminho_csv, captura)
            caminho_png = caminho_csv.with_suffix(".png")
            grafico = criar_grafico(
                captura, canais_visiveis, f"Gravação: {caminho_csv.stem}"
            )
            grafico.savefig(caminho_png, dpi=160, bbox_inches="tight")
            print(
                f"Gravação em curso guardada ao fechar: {caminho_csv}\n"
                f"Gráfico guardado: {caminho_png}"
            )
        if ser.is_open:
            ser.close()
        plt.close("all")


if __name__ == "__main__":
    main()