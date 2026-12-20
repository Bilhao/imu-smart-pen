# Gravador de treino: captura letras (ESPAÇO) em dados/brutos/<usuario>/letras/.
# Uso: python Projeto/treino.py --usuario rafael

from __future__ import annotations

import argparse
import os
import threading
import time
from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from imu_pipeline import (
    N_PONTOS,
    AmostraIMU,
    LeitorSerialIMU,
    carregar_base_bruta,
    desativar_atalhos_matplotlib,
    estimar_bias_local,
    listar_usuarios_brutos,
    preprocessar_bruto,
    resolver_caminhos_usuario,
    resumo_base,
    salvar_bruto_letra,
)

desativar_atalhos_matplotlib(mpl)

JANELA = 400
TEMPO_CALIBRACAO = 1.5
FPS_PLOT = 25.0


def escolher_usuario() -> str:
    disponiveis = listar_usuarios_brutos()
    opcoes = ", ".join(disponiveis) if disponiveis else "ex.: rafael"
    while True:
        nome = input(f"Nome do utilizador ({opcoes}) ou novo nome: ").strip()
        if nome and nome.lower() not in ("todos", "all"):
            return nome
        print("Indique o nome de uma pessoa (não 'todos').")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gravação de amostras de treino A-Z")
    parser.add_argument("--usuario", default=None, help="Pasta do utilizador em dados/brutos/<usuario>/")
    args = parser.parse_args()

    usuario = args.usuario if args.usuario and args.usuario.lower() not in ("todos", "all") else escolher_usuario()
    usuario_ativo, pastas_leitura, pasta_escrita, cache_sig, _ = resolver_caminhos_usuario(usuario)
    print(f"Utilizador: {usuario_ativo} | Pasta: {pasta_escrita}")

    templates, arquivos_por_letra = carregar_base_bruta(pastas_leitura, caminho_cache=cache_sig)
    print(resumo_base(templates))

    leitor = LeitorSerialIMU()
    leitor.iniciar()

    try:
        print(f"Conectando em {leitor.porta}... mantenha a caneta parada ({TEMPO_CALIBRACAO:.1f}s)...")
        if not leitor.aguardar_primeira_amostra(timeout=8.0):
            print("Aviso: nenhuma amostra recebida em 8s. Verifique o cabo USB.")
        _, bias_g, fs_cal = leitor.calibrar(TEMPO_CALIBRACAO)
        print(f"Calibração OK (~{fs_cal:.0f} Hz) | offset giro = {np.round(bias_g, 2)} deg/s")

        dados = {k: deque([0.0] * JANELA, maxlen=JANELA) for k in ("ax", "ay", "az", "gx", "gy", "gz")}
        x_idx = np.arange(JANELA, dtype=float)
        recentes_gyr: deque[list[float]] = deque(maxlen=160)

        estado = {
            "letra": "A",
            "gravando": False,
            "recalibrar": False,
            "bias_g": bias_g,
            "bias_g_local": bias_g.copy(),
            "seg_t": [],
            "seg_a": [],
            "seg_g": [],
            "historico": [],
        }
        seg_lock = threading.Lock()

        def on_amostra(am: AmostraIMU) -> None:
            with seg_lock:
                if estado["gravando"]:
                    estado["seg_t"].append(am.t_s)
                    estado["seg_a"].append([am.ax, am.ay, am.az])
                    estado["seg_g"].append([am.gx, am.gy, am.gz])

        leitor.definir_callback(on_amostra)

        plt.ion()
        fig = plt.figure(figsize=(13.2, 7.2))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], wspace=0.24, hspace=0.34)
        ax_acc = fig.add_subplot(gs[0, 0])
        ax_gyr = fig.add_subplot(gs[1, 0], sharex=ax_acc)
        ax_res = fig.add_subplot(gs[0, 1])
        ax_sig = fig.add_subplot(gs[1, 1])

        linhas_acc = {k: ax_acc.plot(x_idx, dados[k], label=k, lw=1.25)[0] for k in ("ax", "ay", "az")}
        ax_acc.set_title("Aceleração ao vivo (g)")
        ax_acc.set_xlim(0, JANELA - 1)
        ax_acc.set_ylim(-2.5, 2.5)
        ax_acc.grid(True, alpha=0.3)
        ax_acc.legend(loc="upper right", ncol=3, fontsize=8)

        linhas_gyr = {k: ax_gyr.plot(x_idx, dados[k], label=k, lw=1.25)[0] for k in ("gx", "gy", "gz")}
        ax_gyr.set_title("Rotação ao vivo (deg/s)")
        ax_gyr.set_xlim(0, JANELA - 1)
        ax_gyr.set_ylim(-250, 250)
        ax_gyr.set_xlabel("Amostras recentes")
        ax_gyr.grid(True, alpha=0.3)
        ax_gyr.legend(loc="upper right", ncol=3, fontsize=8)

        for ln in (*linhas_acc.values(), *linhas_gyr.values()):
            ln.set_animated(True)

        ax_res.set_xlim(0, 1)
        ax_res.set_ylim(0, 1)
        ax_res.axis("off")
        txt_modo = ax_res.text(
            0.5, 0.94, "", ha="center", va="top", fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef7e0", edgecolor="#f9ab00"),
        )
        txt_letra = ax_res.text(0.5, 0.53, "A", ha="center", va="center", fontsize=82, fontweight="bold", color="#1a73e8")
        txt_detalhe = ax_res.text(0.5, 0.20, "", ha="center", va="center", fontsize=9.5, color="#3c4043")
        txt_base = ax_res.text(0.5, 0.02, "", ha="center", va="bottom", fontsize=8, color="#5f6368")

        blit = {"bg_acc": None, "bg_gyr": None, "full": True}

        def desenhar_blit() -> None:
            if blit["bg_acc"] is None or blit["bg_gyr"] is None:
                redesenhar_completo()
                return
            for ax, key, linhas in ((ax_acc, "bg_acc", linhas_acc), (ax_gyr, "bg_gyr", linhas_gyr)):
                fig.canvas.restore_region(blit[key])
                for ln in linhas.values():
                    ax.draw_artist(ln)
                fig.canvas.blit(ax.bbox)

        def redesenhar_completo() -> None:
            blit["full"] = False
            fig.canvas.draw()
            blit["bg_acc"] = fig.canvas.copy_from_bbox(ax_acc.bbox)
            blit["bg_gyr"] = fig.canvas.copy_from_bbox(ax_gyr.bbox)
            desenhar_blit()

        fig.canvas.mpl_connect("resize_event", lambda _e: blit.update(bg_acc=None, bg_gyr=None, full=True))

        def atualizar_painel(letra_grande: str | None = None, cor: str = "#1a73e8", detalhe: str | None = None) -> None:
            patch = txt_modo.get_bbox_patch()
            qtd = len(templates.get(estado["letra"], []))
            if estado["gravando"]:
                txt_modo.set_text(f"GRAVANDO '{estado['letra']}' — carregue ESPAÇO para guardar")
                if patch:
                    patch.set_facecolor("#fce8e6")
                    patch.set_edgecolor("#d93025")
                ax_acc.set_title("Aceleração ao vivo (g) [GRAVANDO]", color="#c5221f", fontweight="bold")
            else:
                txt_modo.set_text(f"TREINO [{usuario_ativo}] — Letra [ {estado['letra']} ] ({qtd} exemplos)")
                if patch:
                    patch.set_facecolor("#fef7e0")
                    patch.set_edgecolor("#f9ab00")
                ax_acc.set_title("Aceleração ao vivo (g)", color="#202124", fontweight="normal")

            if letra_grande is not None:
                txt_letra.set_text(letra_grande)
                txt_letra.set_color(cor)
            if detalhe is not None:
                txt_detalhe.set_text(detalhe)
            txt_base.set_text(resumo_base(templates, quebrar_linha=True))
            blit["full"] = True

        def desenhar_sinal_salvo(assinatura: np.ndarray | None, letra: str = "", qtd: int = 0) -> None:
            ax_sig.clear()
            if assinatura is None:
                ax_sig.set_title("Sinal filtrado da última letra")
                ax_sig.text(0.5, 0.5, "ESPAÇO inicia e guarda cada letra", ha="center", va="center", color="#5f6368", transform=ax_sig.transAxes)
                ax_sig.set_xticks([])
                ax_sig.set_yticks([])
                blit["full"] = True
                return
            t_norm = np.linspace(0.0, 1.0, len(assinatura))
            for idx, nome in enumerate(("ax", "ay", "az", "gx", "gy", "gz")):
                ax_sig.plot(t_norm, assinatura[:, idx], label=nome, lw=1.2)
            ax_sig.set_title(f"Sinal filtrado da letra '{letra}' (#{qtd})")
            ax_sig.set_xlabel("Tempo normalizado (0 a 1)")
            ax_sig.set_ylabel("Amplitude normalizada")
            ax_sig.grid(True, alpha=0.3)
            ax_sig.legend(loc="upper right", ncol=3, fontsize=7.5)
            blit["full"] = True

        def on_key(event) -> None:
            tecla = event.key
            if not tecla:
                return

            if tecla == " ":
                if not estado["gravando"]:
                    estado["bias_g_local"] = estimar_bias_local(recentes_gyr, estado["bias_g"])
                    with seg_lock:
                        estado["seg_t"], estado["seg_a"], estado["seg_g"] = [], [], []
                        estado["gravando"] = True
                    atualizar_painel(letra_grande="*", cor="#d93025", detalhe=f"Escreva '{estado['letra']}' e carregue ESPAÇO")
                    return

                with seg_lock:
                    estado["gravando"] = False
                    seg_t, seg_a, seg_g = list(estado["seg_t"]), list(estado["seg_a"]), list(estado["seg_g"])

                n_pts = len(seg_t)
                if n_pts < 16:
                    atualizar_painel(letra_grande="!", cor="#e37400", detalhe=f"Muito curto ({n_pts} amostras). Tente de novo.")
                    return

                t_arr, a_arr, g_arr = np.asarray(seg_t, float), np.asarray(seg_a, float), np.asarray(seg_g, float)
                dur = float(t_arr[-1] - t_arr[0])
                fs_seg = (n_pts - 1) / max(dur, 1e-3)
                letra = estado["letra"]

                caminho_csv = salvar_bruto_letra(letra, t_arr, a_arr, g_arr, bias_g=estado["bias_g_local"], pasta=pasta_escrita)
                assinatura = preprocessar_bruto(t_arr, a_arr, g_arr, bias_g_local=estado["bias_g_local"], n_pontos=N_PONTOS)
                arquivos_por_letra.setdefault(letra, []).append(caminho_csv)
                templates.setdefault(letra, []).append(assinatura)
                estado["historico"].append((letra, caminho_csv))
                qtd = len(templates[letra])

                atualizar_painel(letra_grande=letra, cor="#1a73e8", detalhe=f"Exemplo #{qtd} guardado ({dur:.2f}s, {fs_seg:.0f} Hz) | BACKSPACE desfaz")
                desenhar_sinal_salvo(assinatura, letra, qtd)
                print(f"Guardado '{letra}' (#{qtd}) em {os.path.basename(caminho_csv)} ({dur:.2f}s, {fs_seg:.0f} Hz)")

            elif tecla == "escape":
                with seg_lock:
                    estado["gravando"] = False
                atualizar_painel(letra_grande=estado["letra"], cor="#1a73e8", detalhe="Gravação cancelada.")

            elif tecla == "backspace" and estado["historico"]:
                ultima, caminho_csv = estado["historico"].pop()
                if ultima in templates and templates[ultima]:
                    templates[ultima].pop()
                    if not templates[ultima]:
                        del templates[ultima]
                if caminho_csv and os.path.exists(caminho_csv):
                    os.remove(caminho_csv)
                    if ultima in arquivos_por_letra and caminho_csv in arquivos_por_letra[ultima]:
                        arquivos_por_letra[ultima].remove(caminho_csv)
                atualizar_painel(letra_grande=estado["letra"], cor="#1a73e8", detalhe=f"Último exemplo de '{ultima}' removido.")
                print(f"Removido último exemplo de '{ultima}'.")

            elif tecla == "delete" and not estado["gravando"]:
                letra = estado["letra"]
                if letra in templates:
                    del templates[letra]
                    for p in arquivos_por_letra.pop(letra, []):
                        if os.path.exists(p):
                            os.remove(p)
                    atualizar_painel(letra_grande=letra, cor="#e37400", detalhe=f"Todos os exemplos de '{letra}' foram apagados.")
                    print(f"Exemplos de '{letra}' apagados.")

            elif tecla == "f2":
                with seg_lock:
                    estado["gravando"] = False
                estado["recalibrar"] = True

            elif not estado["gravando"] and len(tecla) == 1 and tecla.isalnum():
                estado["letra"] = tecla.upper()
                qtd = len(templates.get(estado["letra"], []))
                atualizar_painel(letra_grande=estado["letra"], cor="#1a73e8", detalhe=f"Letra '{estado['letra']}' ({qtd} ex.) | ESPAÇO grava | DEL apaga.")

        fig.canvas.mpl_connect("key_press_event", on_key)
        atualizar_painel(letra_grande="A", cor="#1a73e8", detalhe="A-Z muda a letra | ESPAÇO grava | BACKSPACE desfaz | DEL limpa")
        desenhar_sinal_salvo(None)
        redesenhar_completo()

        print("\nTeclas: A-Z letra | ESPAÇO gravar/guardar | BACKSPACE desfaz último | DEL apaga letra | F2 recalibra | ESC cancela\n")

        ultimo_plot = ultimo_titulo = 0.0
        ultimo_hz = -1
        intervalo = 1.0 / FPS_PLOT

        while plt.fignum_exists(fig.number):
            if estado["recalibrar"]:
                estado["recalibrar"] = False
                _, estado["bias_g"], fs_n = leitor.calibrar(TEMPO_CALIBRACAO)
                atualizar_painel(detalhe=f"Sensor recalibrado (~{fs_n:.0f} Hz).")

            lote = leitor.drenar()
            b0, b1, b2 = float(estado["bias_g"][0]), float(estado["bias_g"][1]), float(estado["bias_g"][2])
            for am in lote:
                recentes_gyr.append([am.gx, am.gy, am.gz])
                dados["ax"].append(am.ax); dados["ay"].append(am.ay); dados["az"].append(am.az)
                dados["gx"].append(am.gx - b0); dados["gy"].append(am.gy - b1); dados["gz"].append(am.gz - b2)

            agora = time.perf_counter()
            if agora - ultimo_titulo >= 2.0:
                hz = int(round(leitor.taxa_hz_estimada))
                if abs(hz - ultimo_hz) >= 3:
                    fig.canvas.manager.set_window_title(f"Treino Caneta IMU [{usuario_ativo}] ({hz} Hz)")
                    ultimo_hz = hz
                ultimo_titulo = agora

            if blit["full"] or (agora - ultimo_plot >= intervalo and lote):
                for k, ln in (*linhas_acc.items(), *linhas_gyr.items()):
                    ln.set_ydata(np.fromiter(dados[k], dtype=float, count=JANELA))
                if blit["full"]:
                    redesenhar_completo()
                else:
                    desenhar_blit()
                fig.canvas.flush_events()
                ultimo_plot = agora
            else:
                fig.canvas.flush_events()
                time.sleep(0.004)

    except KeyboardInterrupt:
        pass
    finally:
        leitor.definir_callback(None)
        leitor.fechar()
        plt.close("all")


if __name__ == "__main__":
    main()
