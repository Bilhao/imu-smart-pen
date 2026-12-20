"""
Caneta IMU — Treino manual (ESPAÇO) e Reconhecimento de Letras em Tempo Real.

Uso:
  python Projeto/caneta.py --usuario goncalo
  python Projeto/caneta.py --usuario rafael --porta COM10
"""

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
    LIMIAR_CONFIANCA_DIST,
    N_PONTOS,
    AmostraIMU,
    ClassificadorCaneta,
    LeitorSerialIMU,
    carregar_base_bruta,
    desativar_atalhos_matplotlib,
    estimar_bias_local,
    imprimir_relatorio_loocv,
    listar_usuarios_brutos,
    preprocessar_bruto,
    resolver_caminhos_usuario,
    resumo_base,
    salvar_bruto_letra,
)

desativar_atalhos_matplotlib(mpl)

PORTA_PADRAO = "COM10"
JANELA = 400
TEMPO_CALIBRACAO = 1.5
FPS_PLOT = 25.0


def selecionar_usuario_interativo() -> str:
    disponiveis = listar_usuarios_brutos()
    opcoes = ", ".join(disponiveis + ["todos"]) if disponiveis else "todos"
    padrao = disponiveis[0] if len(disponiveis) == 1 else "todos"
    try:
        resp = input(f"Usuário [{opcoes}] ou novo nome (Enter = {padrao}): ").strip()
    except EOFError:
        resp = ""
    return resp or padrao


def main() -> None:
    parser = argparse.ArgumentParser(description="Caneta IMU — Treino e Reconhecimento")
    parser.add_argument("--usuario", default=None, help="Usuário em dados/brutos/<usuario>/ (ou 'todos')")
    parser.add_argument("--porta", default=PORTA_PADRAO, help=f"Porta serial (padrão: {PORTA_PADRAO})")
    args = parser.parse_args()

    usuario_escolhido = args.usuario if args.usuario is not None else selecionar_usuario_interativo()
    usuario_ativo, pastas_leitura, pasta_escrita, cache_sig, cache_dtw = resolver_caminhos_usuario(usuario_escolhido)
    print(f"Usuário: [{usuario_ativo}] | Gravação: {pasta_escrita or '(somente leitura)'}")

    leitor = LeitorSerialIMU(args.porta)
    leitor.iniciar()

    try:
        print(f"Conectando em {args.porta}... mantenha a caneta PARADA ({TEMPO_CALIBRACAO:.1f}s)...")
        if not leitor.aguardar_primeira_amostra(timeout=8.0):
            print("Aviso: nenhuma amostra recebida em 8s. Verifique a porta serial.")
        g0, bias_g, fs_cal = leitor.calibrar(TEMPO_CALIBRACAO)
        print(f"Calibração OK (~{fs_cal:.0f} Hz) | |g|={np.linalg.norm(g0):.3f}g | bias_g={np.round(bias_g, 2)} dps")

        t0 = time.perf_counter()
        templates, arquivos_por_letra = carregar_base_bruta(pastas_leitura, caminho_cache=cache_sig)
        if templates:
            print(f"Base [{usuario_ativo}] carregada em {time.perf_counter() - t0:.2f}s | {resumo_base(templates)}")
        else:
            print(f"Base [{usuario_ativo}] vazia. Iniciando em MODO TREINO (ESPAÇO grava cada letra).")

        modelo = ClassificadorCaneta(usar_augmentation=True)
        info_loocv = ""
        if templates:
            t_fit = time.perf_counter()
            modelo.ajustar(templates, usar_cache=True, caminho_cache=cache_dtw)
            print(f"Modelo pronto em {time.perf_counter() - t_fit:.2f}s ({len(modelo.y)} sequências).")
            info_loocv = imprimir_relatorio_loocv(modelo)

        dados = {k: deque([0.0] * JANELA, maxlen=JANELA) for k in ("ax", "ay", "az", "gx", "gy", "gz")}
        x_idx = np.arange(JANELA, dtype=float)
        recentes_gyr: deque[list[float]] = deque(maxlen=160)

        estado = {
            "modo": "reconhecer" if templates else "treino",
            "letra_treino": "A",
            "gravando": False,
            "recalibrar": False,
            "g0": g0,
            "bias_g": bias_g,
            "bias_g_local": bias_g.copy(),
            "seg_t": [],
            "seg_a": [],
            "seg_g": [],
            "historico": [],
            "info_loocv": info_loocv,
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
        fig = plt.figure(figsize=(13.6, 7.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], wspace=0.24, hspace=0.34)
        ax_acc = fig.add_subplot(gs[0, 0])
        ax_gyr = fig.add_subplot(gs[1, 0], sharex=ax_acc)
        ax_res = fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[1, 1])

        linhas_acc = {k: ax_acc.plot(x_idx, dados[k], label=k, lw=1.25)[0] for k in ("ax", "ay", "az")}
        ax_acc.set_title("Acelerômetro ao vivo (g)")
        ax_acc.set_xlim(0, JANELA - 1); ax_acc.set_ylim(-2.5, 2.5)
        ax_acc.grid(True, alpha=0.3); ax_acc.legend(loc="upper right")

        linhas_gyr = {k: ax_gyr.plot(x_idx, dados[k], label=k, lw=1.25)[0] for k in ("gx", "gy", "gz")}
        ax_gyr.set_title("Giroscópio ao vivo sem bias (dps)")
        ax_gyr.set_xlim(0, JANELA - 1); ax_gyr.set_ylim(-250, 250)
        ax_gyr.set_xlabel("Amostras recentes")
        ax_gyr.grid(True, alpha=0.3); ax_gyr.legend(loc="upper right")

        for ln in (*linhas_acc.values(), *linhas_gyr.values()):
            ln.set_animated(True)

        ax_res.set_xlim(0, 1); ax_res.set_ylim(0, 1); ax_res.axis("off")
        txt_modo = ax_res.text(0.5, 0.95, "", ha="center", va="top", fontsize=9.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.35", facecolor="#e8f0fe", edgecolor="#1a73e8"))
        txt_letra = ax_res.text(0.5, 0.53, "—", ha="center", va="center", fontsize=82, fontweight="bold", color="#202124")
        txt_detalhe = ax_res.text(0.5, 0.19, "", ha="center", va="center", fontsize=9.3, color="#3c4043")
        txt_base = ax_res.text(0.5, 0.01, "", ha="center", va="bottom", fontsize=7.8, color="#5f6368")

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

        def atualizar_painel(letra_grande: str | None = None, cor: str = "#202124", detalhe: str | None = None) -> None:
            patch = txt_modo.get_bbox_patch()
            if estado["gravando"]:
                lbl = f"● GRAVANDO '{estado['letra_treino']}' (ESPAÇO salva)" if estado["modo"] == "treino" else "● GRAVANDO... (ESPAÇO reconhece)"
                txt_modo.set_text(lbl)
                if patch:
                    patch.set_facecolor("#fce8e6"); patch.set_edgecolor("#d93025")
                ax_acc.set_title("Acelerômetro ao vivo (g)  [● GRAVANDO]", color="#c5221f", fontweight="bold")
            else:
                ax_acc.set_title("Acelerômetro ao vivo (g)", color="#202124", fontweight="normal")
                if estado["modo"] == "treino":
                    qtd = len(templates.get(estado["letra_treino"], []))
                    txt_modo.set_text(f"MODO TREINO [{usuario_ativo}] — Letra: [ {estado['letra_treino']} ] ({qtd} ex.) | A-Z muda | DEL limpa | TAB: reconhecer")
                    if patch:
                        patch.set_facecolor("#fef7e0"); patch.set_edgecolor("#f9ab00")
                else:
                    txt_modo.set_text(f"MODO RECONHECER [{usuario_ativo}] | ESPAÇO: gravar | TAB: treinar | F2: calib | F3: LOOCV")
                    if patch:
                        patch.set_facecolor("#e6f4ea"); patch.set_edgecolor("#1e8e3e")

            if letra_grande is not None:
                txt_letra.set_text(letra_grande); txt_letra.set_color(cor)
            if detalhe is not None:
                txt_detalhe.set_text(detalhe)
            rodape = resumo_base(templates, quebrar_linha=True)
            txt_base.set_text(f"{estado['info_loocv']}   |   {rodape}" if estado["info_loocv"] else rodape)
            blit["full"] = True

        def desenhar_ranking(ranking: list[tuple[str, float, float]]) -> None:
            ax_bar.clear()
            if not ranking:
                ax_bar.set_title("Ranking de Confiança (DTW-KRR)")
                ax_bar.text(0.5, 0.5, "ESPAÇO inicia/para gravação | TAB alterna Modo Treino", ha="center", va="center", color="#5f6368", transform=ax_bar.transAxes)
                ax_bar.set_xticks([]); ax_bar.set_yticks([])
                blit["full"] = True
                return
            top = ranking[:6]
            letras = [r[0] for r in top][::-1]
            probs = [r[1] for r in top][::-1]
            dists = [r[2] for r in top][::-1]
            cores = ["#9aa0a6"] * (len(top) - 1) + ["#1e8e3e" if probs[-1] >= 60 else "#f9ab00"]
            barras = ax_bar.barh(letras, probs, color=cores, height=0.6)
            ax_bar.set_xlim(0, 118); ax_bar.set_xlabel("Confiança (%)"); ax_bar.set_title("Top candidatas (DTW-KRR)"); ax_bar.grid(True, axis="x", alpha=0.3)
            for barra, p, d in zip(barras, probs, dists):
                ax_bar.text(min(p + 2.0, 102.0), barra.get_y() + barra.get_height() / 2, f"{p:.0f}% (d={d:.2f})", va="center", fontsize=9)
            blit["full"] = True

        def desenhar_assinatura(assinatura: np.ndarray, letra: str, qtd: int) -> None:
            ax_bar.clear()
            for idx, nome in enumerate(("ax_w", "ay_w", "az_w", "gx_w", "gy_w", "gz_w")):
                ax_bar.plot(assinatura[:, idx], label=nome, lw=1.15)
            ax_bar.set_title(f"Assinatura World-6D salva: '{letra}' (#{qtd})")
            ax_bar.set_xlabel("Tempo normalizado"); ax_bar.grid(True, alpha=0.3); ax_bar.legend(loc="upper right", ncol=3, fontsize=7.5)
            blit["full"] = True

        def reajustar_modelo(letra_nova: str | None = None, sig_nova: np.ndarray | None = None) -> None:
            if letra_nova is not None and sig_nova is not None:
                modelo.adicionar_exemplo_incremental(letra_nova, sig_nova)
            else:
                modelo.ajustar(templates, usar_cache=False, caminho_cache=cache_dtw)
            modelo.salvar_cache(templates, cache_dtw)
            if len(modelo.labels) >= 2:
                acc, hits, total, _, _ = modelo.avaliar_loocv()
                estado["info_loocv"] = f"LOOCV: {acc:.1f}% ({hits}/{total})"
            else:
                estado["info_loocv"] = ""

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
                    atualizar_painel(
                        letra_grande="●", cor="#d93025",
                        detalhe=f"Escreva '{estado['letra_treino']}' e aperte ESPAÇO" if estado["modo"] == "treino" else "Escreva a letra e aperte ESPAÇO",
                    )
                    return

                with seg_lock:
                    estado["gravando"] = False
                    seg_t, seg_a, seg_g = list(estado["seg_t"]), list(estado["seg_a"]), list(estado["seg_g"])

                n_pts = len(seg_t)
                if n_pts < 16:
                    atualizar_painel(letra_grande="!", cor="#f9ab00", detalhe=f"Muito curto ({n_pts} pts). Tente novamente.")
                    return

                t_arr, a_arr, g_arr = np.asarray(seg_t, float), np.asarray(seg_a, float), np.asarray(seg_g, float)
                dur = float(t_arr[-1] - t_arr[0])
                fs_seg = (n_pts - 1) / max(dur, 1e-3)
                t_proc = time.perf_counter()
                assinatura = preprocessar_bruto(t_arr, a_arr, g_arr, bias_g_local=estado["bias_g_local"], n_pontos=N_PONTOS)

                if estado["modo"] == "treino":
                    if not pasta_escrita:
                        atualizar_painel(letra_grande="!", cor="#f9ab00", detalhe="Modo 'todos' é somente leitura. Use --usuario <nome>.")
                        return
                    letra = estado["letra_treino"]
                    caminho_csv = salvar_bruto_letra(letra, t_arr, a_arr, g_arr, bias_g=estado["bias_g_local"], pasta=pasta_escrita)
                    arquivos_por_letra.setdefault(letra, []).append(caminho_csv)
                    templates.setdefault(letra, []).append(assinatura)
                    estado["historico"].append((letra, caminho_csv))
                    reajustar_modelo(letra, assinatura)
                    qtd = len(templates[letra])
                    atualizar_painel(letra_grande=letra, cor="#1a73e8", detalhe=f"Exemplo #{qtd} salvo ({n_pts} pts, {dur:.2f}s, {fs_seg:.0f} Hz) | BACKSPACE desfaz")
                    desenhar_assinatura(assinatura, letra, qtd)
                    print(f"<< Salvo '{letra}' (#{qtd}) em {os.path.basename(caminho_csv)} ({fs_seg:.0f} Hz) | {estado['info_loocv']}")
                else:
                    if not modelo.labels:
                        atualizar_painel(letra_grande="?", cor="#5f6368", detalhe="Base vazia. Aperte TAB para treinar.")
                        desenhar_ranking([])
                        return
                    letra, conf, ranking, dist = modelo.classificar(assinatura)
                    ms = (time.perf_counter() - t_proc) * 1e3
                    exibir = f"{letra}?" if (dist > LIMIAR_CONFIANCA_DIST and conf < 40.0) else letra
                    cor = "#5f6368" if exibir.endswith("?") else ("#1e8e3e" if conf >= 65.0 else "#e37400")
                    atualizar_painel(letra_grande=exibir, cor=cor, detalhe=f"Confiança: {conf:.1f}% | Dist: {dist:.2f} | {dur:.2f}s ({ms:.0f} ms)")
                    desenhar_ranking(ranking)
                    print(f"<< Reconhecido: {exibir} ({conf:.1f}%, {ms:.0f} ms) | " + " | ".join(f"{l}:{p:.0f}%" for l, p, _ in ranking[:4]))

            elif tecla == "tab":
                with seg_lock:
                    estado["gravando"] = False
                estado["modo"] = "treino" if estado["modo"] == "reconhecer" else "reconhecer"
                if estado["modo"] == "treino":
                    atualizar_painel(letra_grande=estado["letra_treino"], cor="#1a73e8", detalhe="A-Z seleciona letra | ESPAÇO grava.")
                else:
                    atualizar_painel(letra_grande="—", cor="#202124", detalhe="ESPAÇO inicia e finaliza o reconhecimento.")
                    desenhar_ranking([])

            elif tecla == "escape":
                with seg_lock:
                    estado["gravando"] = False
                atualizar_painel(letra_grande="—", cor="#202124", detalhe="Gravação cancelada.")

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
                reajustar_modelo()
                atualizar_painel(detalhe=f"Último exemplo de '{ultima}' removido.")

            elif tecla == "delete" and estado["modo"] == "treino" and not estado["gravando"]:
                letra = estado["letra_treino"]
                if letra in templates:
                    del templates[letra]
                    for p in arquivos_por_letra.pop(letra, []):
                        if os.path.exists(p):
                            os.remove(p)
                    reajustar_modelo()
                    atualizar_painel(letra_grande=letra, cor="#e37400", detalhe=f"Exemplos de '{letra}' apagados.")

            elif tecla == "f2":
                with seg_lock:
                    estado["gravando"] = False
                estado["recalibrar"] = True

            elif tecla == "f3":
                estado["info_loocv"] = imprimir_relatorio_loocv(modelo)
                atualizar_painel(detalhe=f"Relatório LOOCV no terminal | {estado['info_loocv']}")

            elif tecla == "f4" and not estado["gravando"]:
                templates.clear(); arquivos_por_letra.clear()
                novos_t, novos_a = carregar_base_bruta(pastas_leitura, caminho_cache=cache_sig)
                templates.update(novos_t); arquivos_por_letra.update(novos_a)
                modelo.ajustar(templates, usar_cache=True, caminho_cache=cache_dtw)
                if len(modelo.labels) >= 2:
                    acc, hits, total, _, _ = modelo.avaliar_loocv()
                    estado["info_loocv"] = f"LOOCV: {acc:.1f}% ({hits}/{total})"
                else:
                    estado["info_loocv"] = ""
                atualizar_painel(letra_grande="—" if templates else estado["letra_treino"], cor="#1e8e3e" if templates else "#1a73e8", detalhe=f"Base [{usuario_ativo}] recarregada")

            elif estado["modo"] == "treino" and not estado["gravando"] and len(tecla) == 1 and tecla.isalnum():
                estado["letra_treino"] = tecla.upper()
                qtd = len(templates.get(estado["letra_treino"], []))
                atualizar_painel(letra_grande=estado["letra_treino"], cor="#1a73e8", detalhe=f"Letra '{estado['letra_treino']}' ({qtd} ex.) | ESPAÇO grava | DEL limpa.")

        fig.canvas.mpl_connect("key_press_event", on_key)
        atualizar_painel(
            letra_grande=estado["letra_treino"] if estado["modo"] == "treino" else "—",
            cor="#1a73e8" if estado["modo"] == "treino" else "#202124",
            detalhe="A-Z seleciona letra | ESPAÇO grava." if estado["modo"] == "treino" else "ESPAÇO inicia e finaliza o reconhecimento.",
        )
        desenhar_ranking([])
        redesenhar_completo()

        print("\nControles: ESPAÇO gravar/parar | TAB treino/reconhecer | A-Z letra | BACKSPACE desfaz | DEL limpa | F2 calib | F3 LOOCV | F4 recarrega | ESC cancela\n")

        ultimo_plot = ultimo_titulo = 0.0
        ultimo_hz = -1
        intervalo = 1.0 / FPS_PLOT

        while plt.fignum_exists(fig.number):
            if estado["recalibrar"]:
                estado["recalibrar"] = False
                estado["g0"], estado["bias_g"], fs_n = leitor.calibrar(TEMPO_CALIBRACAO)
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
                    fig.canvas.manager.set_window_title(f"Caneta IMU [{usuario_ativo}] ({hz} Hz)")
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
