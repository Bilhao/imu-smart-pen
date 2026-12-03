"""
Caneta IMU — Treino manual (ESPAÇO) e Reconhecimento de Letras em Tempo Real.

Otimizações de desempenho para 26 letras (A-Z):
- Renderização por Blitting (`animated=True` + `copy_from_bbox` + `blit`): atualiza apenas as
  6 curvas da IMU (~1-2 ms por quadro) sem redesenhar textos/barras/grades da janela inteira.
- Cache incremental em disco (`modelos/cache_assinaturas_world6d.npz` e `cache_dtw_world6d.npz`):
  abertura em fração de segundo mesmo com centenas de arquivos no Google Drive.
- LOOCV analítico em bloco (Woodbury) + DTW BLAS: validação cruzada e classificação instantâneas.
"""

import argparse
import csv
import os
import threading
import time
from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from imu_pipeline import (
    ARQUIVO_TEMPLATES_LEGADO,
    LIMIAR_CONFIANCA_DIST,
    N_PONTOS,
    PASTA_DADOS_LETRAS,
    AmostraIMU,
    ClassificadorCaneta,
    LeitorSerialIMU,
    carregar_base_bruta,
    carregar_templates_json,
    imprimir_relatorio_loocv,
    preprocessar_bruto,
    resumo_base,
    salvar_bruto_letra,
    salvar_templates_json,
)

# Desativa atalhos padrão do Matplotlib para liberar A-Z no modo de treino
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
JANELA = 400                    # ~2.4 s a 162 Hz / 1.0 s a 400 Hz (leve e responsivo)
SALVAR_CSV_FLUXO = False
TEMPO_CALIBRACAO = 1.5
FPS_PLOT = 25.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Caneta IMU - Treino manual e Reconhecimento")
    parser.add_argument("--porta", default=PORTA_PADRAO, help=f"Porta serial (padrão: {PORTA_PADRAO})")
    parser.add_argument("--baud", type=int, default=BAUD_PADRAO, help=f"Baud rate (padrão: {BAUD_PADRAO})")
    parser.add_argument("--sem-aug", action="store_true", help="Desativa data augmentation físico")
    parser.add_argument("--legado", action="store_true", help="Força carregar modelos/templates_letras.json")
    args = parser.parse_args()

    leitor = LeitorSerialIMU(args.porta, args.baud)
    leitor.iniciar()

    csv_file = None
    csv_writer = None

    try:
        print(f"Conectando em {args.porta}... aguardando dados da placa...")
        if not leitor.aguardar_primeira_amostra(timeout=8.0):
            print("Aviso: nenhuma amostra recebida em 8s. Verifique a porta serial e o Arduino.")

        print(f"Calibrando ({TEMPO_CALIBRACAO:.1f}s)... mantenha a caneta PARADA.")
        g0, bias_g, fs_cal = leitor.calibrar(TEMPO_CALIBRACAO)
        origem_ts = "MCU micros()" if leitor.usa_timestamp_mcu else "PC fallback"
        print(
            f"Calibração OK (~{fs_cal:.0f} Hz | ts: {origem_ts}) | "
            f"|g|={np.linalg.norm(g0):.3f}g | bias_g={np.round(bias_g, 2)} dps"
        )

        t_ini_load = time.perf_counter()
        arquivos_por_letra: dict[str, list[str]] = {}
        modo_legado_6d = False
        if not args.legado:
            templates, arquivos_por_letra = carregar_base_bruta(PASTA_DADOS_LETRAS)
        else:
            templates = {}

        if not templates:
            leg = carregar_templates_json(ARQUIVO_TEMPLATES_LEGADO)
            if leg:
                templates = leg
                modo_legado_6d = True
                print(f"Base legada carregada de {ARQUIVO_TEMPLATES_LEGADO} | {resumo_base(templates)}")
            else:
                print("Nenhum dado salvo ainda. Iniciando em MODO TREINO (ESPAÇO grava cada letra).")
        else:
            dt_load = time.perf_counter() - t_ini_load
            print(f"Base World-6D carregada em {dt_load:.2f}s | {resumo_base(templates)}")

        modelo = ClassificadorCaneta(usar_augmentation=(not args.sem_aug and not modo_legado_6d))
        info_loocv = ""
        if templates:
            t_ini_fit = time.perf_counter()
            modelo.ajustar(templates, usar_cache=not modo_legado_6d)
            dt_fit = time.perf_counter() - t_ini_fit
            print(f"Modelo DTW-KRR pronto em {dt_fit:.2f}s ({len(modelo.y)} sequências).")
            info_loocv = imprimir_relatorio_loocv(modelo)

        dados = {
            k: deque([0.0] * JANELA, maxlen=JANELA)
            for k in ("ax", "ay", "az", "gx", "gy", "gz")
        }
        x_idx = np.arange(JANELA, dtype=float)
        recentes_gyr: deque[list[float]] = deque(maxlen=160)

        if SALVAR_CSV_FLUXO:
            nome_arquivo = f"escrita_{int(time.time())}.csv"
            csv_file = open(nome_arquivo, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["t_s", "ax", "ay", "az", "gx", "gy", "gz"])

        estado = {
            "modo": "reconhecer" if templates else "treino",
            "modo_legado_6d": modo_legado_6d,
            "letra_treino": "A",
            "gravando": False,
            "recalibrar": False,
            "g0": g0,
            "bias_g": bias_g,
            "bias_g_local": bias_g.copy(),
            "seg_t": [],
            "seg_a": [],
            "seg_g": [],
            "historico_treino": [],
            "info_loocv": info_loocv,
        }

        seg_lock = threading.Lock()

        def on_amostra_serial(am: AmostraIMU) -> None:
            with seg_lock:
                if estado["gravando"]:
                    estado["seg_t"].append(am.t_s)
                    estado["seg_a"].append([am.ax, am.ay, am.az])
                    estado["seg_g"].append([am.gx, am.gy, am.gz])

        leitor.definir_callback(on_amostra_serial)

        plt.ion()
        fig = plt.figure(figsize=(13.6, 7.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0], wspace=0.24, hspace=0.34)
        ax_acc = fig.add_subplot(gs[0, 0])
        ax_gyr = fig.add_subplot(gs[1, 0], sharex=ax_acc)
        ax_res = fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[1, 1])

        linhas_acc = {k: ax_acc.plot(x_idx, dados[k], label=k, lw=1.25)[0] for k in ("ax", "ay", "az")}
        ax_acc.set_title("Acelerômetro ao vivo (g)")
        ax_acc.set_xlim(0, JANELA - 1)
        ax_acc.set_ylim(-2.5, 2.5)
        ax_acc.grid(True, alpha=0.3)
        ax_acc.legend(loc="upper right")

        linhas_gyr = {k: ax_gyr.plot(x_idx, dados[k], label=k, lw=1.25)[0] for k in ("gx", "gy", "gz")}
        ax_gyr.set_title("Giroscópio ao vivo sem bias (dps)")
        ax_gyr.set_xlim(0, JANELA - 1)
        ax_gyr.set_ylim(-250, 250)
        ax_gyr.set_xlabel("Amostras recentes")
        ax_gyr.grid(True, alpha=0.3)
        ax_gyr.legend(loc="upper right")

        # Marca as 6 linhas como animadas APÓS criar as legendas (habilita Blitting ultrarrápido!)
        for ln in linhas_acc.values():
            ln.set_animated(True)
        for ln in linhas_gyr.values():
            ln.set_animated(True)

        ax_res.set_xlim(0, 1)
        ax_res.set_ylim(0, 1)
        ax_res.axis("off")
        txt_modo = ax_res.text(
            0.5, 0.95, "", ha="center", va="top", fontsize=9.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#e8f0fe", edgecolor="#1a73e8"),
        )
        txt_letra = ax_res.text(
            0.5, 0.53, "—", ha="center", va="center", fontsize=82, fontweight="bold", color="#202124",
        )
        txt_detalhe = ax_res.text(
            0.5, 0.19, "", ha="center", va="center", fontsize=9.3, color="#3c4043",
        )
        txt_base = ax_res.text(
            0.5, 0.01, "", ha="center", va="bottom", fontsize=7.8, color="#5f6368",
        )

        blit_state = {
            "bg_acc": None,
            "bg_gyr": None,
            "precisa_full_draw": True,
        }

        def desenhar_curvas_blit() -> None:
            if blit_state["bg_acc"] is None or blit_state["bg_gyr"] is None:
                redesenhar_completo()
                return
            fig.canvas.restore_region(blit_state["bg_acc"])
            for ln in linhas_acc.values():
                ax_acc.draw_artist(ln)
            fig.canvas.blit(ax_acc.bbox)

            fig.canvas.restore_region(blit_state["bg_gyr"])
            for ln in linhas_gyr.values():
                ax_gyr.draw_artist(ln)
            fig.canvas.blit(ax_gyr.bbox)

        def redesenhar_completo() -> None:
            blit_state["precisa_full_draw"] = False
            fig.canvas.draw()
            blit_state["bg_acc"] = fig.canvas.copy_from_bbox(ax_acc.bbox)
            blit_state["bg_gyr"] = fig.canvas.copy_from_bbox(ax_gyr.bbox)
            desenhar_curvas_blit()

        def on_resize(_event) -> None:
            blit_state["bg_acc"] = None
            blit_state["bg_gyr"] = None
            blit_state["precisa_full_draw"] = True

        fig.canvas.mpl_connect("resize_event", on_resize)

        def atualizar_painel_modo(
            letra_grande: str | None = None,
            cor: str = "#202124",
            detalhe: str | None = None,
        ) -> None:
            patch = txt_modo.get_bbox_patch()
            if estado["gravando"]:
                if estado["modo"] == "treino":
                    label_modo = f"● GRAVANDO LETRA '{estado['letra_treino']}' (ESPAÇO para salvar)"
                else:
                    label_modo = "● GRAVANDO LETRA... (ESPAÇO para reconhecer)"
                txt_modo.set_text(label_modo)
                if patch is not None:
                    patch.set_facecolor("#fce8e6")
                    patch.set_edgecolor("#d93025")
                ax_acc.set_title("Acelerômetro ao vivo (g)  [● GRAVANDO]", color="#c5221f", fontweight="bold")
            else:
                ax_acc.set_title("Acelerômetro ao vivo (g)", color="#202124", fontweight="normal")
                if estado["modo"] == "treino":
                    qtd = len(templates.get(estado["letra_treino"], []))
                    txt_modo.set_text(
                        f"MODO TREINO — Letra: [ {estado['letra_treino']} ] ({qtd} ex.) | A-Z muda | DEL limpa | TAB: reconhecer"
                    )
                    if patch is not None:
                        patch.set_facecolor("#fef7e0")
                        patch.set_edgecolor("#f9ab00")
                else:
                    txt_modo.set_text("MODO RECONHECER | ESPAÇO: gravar | TAB: treinar | F2: calib | F3: LOOCV")
                    if patch is not None:
                        patch.set_facecolor("#e6f4ea")
                        patch.set_edgecolor("#1e8e3e")

            if letra_grande is not None:
                txt_letra.set_text(letra_grande)
                txt_letra.set_color(cor)
            if detalhe is not None:
                txt_detalhe.set_text(detalhe)

            rodape = resumo_base(templates, quebrar_linha=True)
            if estado["info_loocv"]:
                rodape = f"{estado['info_loocv']}   |   {rodape}"
            txt_base.set_text(rodape)
            blit_state["precisa_full_draw"] = True

        def desenhar_ranking(ranking: list[tuple[str, float, float]]) -> None:
            ax_bar.clear()
            if not ranking:
                ax_bar.set_title("Ranking de Confiança (DTW-KRR)")
                ax_bar.text(
                    0.5, 0.5,
                    "Aperte ESPAÇO, escreva uma letra e aperte ESPAÇO novamente\n(TAB alterna para o Modo Treino)",
                    ha="center", va="center", color="#5f6368", transform=ax_bar.transAxes,
                )
                ax_bar.set_xticks([])
                ax_bar.set_yticks([])
                blit_state["precisa_full_draw"] = True
                return

            top = ranking[:6]
            letras = [item[0] for item in top][::-1]
            probs = [item[1] for item in top][::-1]
            dists = [item[2] for item in top][::-1]
            cores = ["#9aa0a6"] * (len(top) - 1) + ["#1e8e3e" if probs[-1] >= 60 else "#f9ab00"]

            barras = ax_bar.barh(letras, probs, color=cores, height=0.6)
            ax_bar.set_xlim(0, 118)
            ax_bar.set_xlabel("Confiança estimada (%)")
            ax_bar.set_title("Top candidatas (DTW-KRR balanceado)")
            ax_bar.grid(True, axis="x", alpha=0.3)
            for barra, p, d in zip(barras, probs, dists):
                ax_bar.text(
                    min(p + 2.0, 102.0),
                    barra.get_y() + barra.get_height() / 2,
                    f"{p:.0f}% (d={d:.2f})",
                    va="center",
                    fontsize=9,
                )
            blit_state["precisa_full_draw"] = True

        def desenhar_assinatura_salva(assinatura: np.ndarray, letra: str, qtd: int) -> None:
            ax_bar.clear()
            nomes = ("ax_w", "ay_w", "az_w", "gx_w", "gy_w", "gz_w")
            for idx, nome in enumerate(nomes[: assinatura.shape[1]]):
                ax_bar.plot(assinatura[:, idx], label=nome, lw=1.15)
            ax_bar.set_title(f"Assinatura World-6D salva: '{letra}' (#{qtd})")
            ax_bar.set_xlabel("Tempo normalizado (0 -> fim da letra)")
            ax_bar.grid(True, alpha=0.3)
            ax_bar.legend(loc="upper right", ncol=3, fontsize=7.5)
            blit_state["precisa_full_draw"] = True

        def reajustar_modelo(letra_nova: str | None = None, sig_nova: np.ndarray | None = None) -> None:
            if letra_nova is not None and sig_nova is not None:
                modelo.adicionar_exemplo_incremental(letra_nova, sig_nova)
            else:
                modelo.ajustar(templates, usar_cache=False)

            if not estado["modo_legado_6d"]:
                modelo.salvar_cache(templates)

            if len(modelo.labels) >= 2:
                acc, hits, total, _, _ = modelo.avaliar_loocv()
                estado["info_loocv"] = f"LOOCV: {acc:.1f}% ({hits}/{total})"
            else:
                estado["info_loocv"] = ""

        def on_key(event) -> None:
            tecla = event.key
            if tecla is None:
                return

            if tecla == " ":
                if not estado["gravando"]:
                    if len(recentes_gyr) >= 40:
                        g_arr_rec = np.asarray(list(recentes_gyr)[: len(recentes_gyr) // 2], dtype=float)
                        if float(np.max(np.std(g_arr_rec, axis=0))) < 10.0:
                            estado["bias_g_local"] = np.mean(g_arr_rec, axis=0)
                        else:
                            estado["bias_g_local"] = estado["bias_g"].copy()
                    else:
                        estado["bias_g_local"] = estado["bias_g"].copy()

                    with seg_lock:
                        estado["seg_t"] = []
                        estado["seg_a"] = []
                        estado["seg_g"] = []
                        estado["gravando"] = True

                    atualizar_painel_modo(
                        letra_grande="..." if estado["modo"] == "reconhecer" else estado["letra_treino"],
                        cor="#d93025",
                        detalhe="Escreva a letra e aperte ESPAÇO ao terminar.",
                    )
                    print(f">> Gravando ({estado['modo']})...")
                else:
                    with seg_lock:
                        estado["gravando"] = False
                        seg_t = list(estado["seg_t"])
                        seg_a = list(estado["seg_a"])
                        seg_g = list(estado["seg_g"])

                    n_pts = len(seg_t)
                    if n_pts < 16:
                        atualizar_painel_modo(
                            letra_grande="!",
                            cor="#f9ab00",
                            detalhe=f"Muito curto ({n_pts} amostras). Tente novamente.",
                        )
                        print(f"<< Captura muito curta ({n_pts} amostras).")
                        return

                    t_arr = np.asarray(seg_t, dtype=float)
                    a_arr = np.asarray(seg_a, dtype=float)
                    g_arr = np.asarray(seg_g, dtype=float)
                    dur = float(t_arr[-1] - t_arr[0])
                    fs_seg = (n_pts - 1) / max(dur, 1e-3)

                    t_proc = time.perf_counter()
                    assinatura = preprocessar_bruto(
                        t_arr, a_arr, g_arr, bias_g_local=estado["bias_g_local"], n_pontos=N_PONTOS
                    )

                    if estado["modo"] == "treino":
                        letra = estado["letra_treino"]
                        caminho_csv = salvar_bruto_letra(
                            letra, t_arr, a_arr, g_arr, bias_g=estado["bias_g_local"], pasta=PASTA_DADOS_LETRAS
                        )
                        # Atualiza cache de assinaturas na próxima abertura e salva modelo incrementalmente
                        arquivos_por_letra.setdefault(letra, []).append(caminho_csv)
                        templates.setdefault(letra, []).append(assinatura)
                        estado["historico_treino"].append((letra, caminho_csv))
                        if estado["modo_legado_6d"]:
                            salvar_templates_json(templates, ARQUIVO_TEMPLATES_LEGADO)

                        reajustar_modelo(letra_nova=letra, sig_nova=assinatura)
                        qtd = len(templates[letra])
                        atualizar_painel_modo(
                            letra_grande=letra,
                            cor="#1a73e8",
                            detalhe=f"Exemplo #{qtd} salvo ({n_pts} pts, {dur:.2f}s, {fs_seg:.0f} Hz) | BACKSPACE desfaz",
                        )
                        desenhar_assinatura_salva(assinatura, letra, qtd)
                        print(
                            f"<< Salvo '{letra}' (#{qtd}) em {os.path.basename(caminho_csv)} | "
                            f"{n_pts} pts, {dur:.2f}s, {fs_seg:.0f} Hz | {estado['info_loocv']}"
                        )
                    else:
                        if not modelo.labels:
                            atualizar_painel_modo(
                                letra_grande="?",
                                cor="#5f6368",
                                detalhe="Nenhum exemplo salvo! Aperte TAB para entrar no modo TREINO.",
                            )
                            desenhar_ranking([])
                            return

                        letra, conf, ranking, dist = modelo.classificar(assinatura)
                        ms_cls = (time.perf_counter() - t_proc) * 1e3
                        if dist > LIMIAR_CONFIANCA_DIST and conf < 40.0:
                            cor = "#5f6368"
                            exibir = f"{letra}?"
                        elif conf >= 65.0:
                            cor = "#1e8e3e"
                            exibir = letra
                        else:
                            cor = "#e37400"
                            exibir = letra

                        atualizar_painel_modo(
                            letra_grande=exibir,
                            cor=cor,
                            detalhe=f"Confiança: {conf:.1f}% | Dist. DTW: {dist:.2f} | {dur:.2f}s ({ms_cls:.0f} ms)",
                        )
                        desenhar_ranking(ranking)
                        top_str = " | ".join(f"{l}:{p:.0f}%(d={d:.2f})" for l, p, d in ranking[:4])
                        print(f"<< Reconhecido: {exibir} ({conf:.1f}%, {ms_cls:.0f} ms) | {top_str}")

            elif tecla == "tab":
                with seg_lock:
                    estado["gravando"] = False
                estado["modo"] = "treino" if estado["modo"] == "reconhecer" else "reconhecer"
                if estado["modo"] == "treino":
                    atualizar_painel_modo(
                        letra_grande=estado["letra_treino"],
                        cor="#1a73e8",
                        detalhe="Digite A-Z para escolher a letra e ESPAÇO para gravar exemplos.",
                    )
                else:
                    atualizar_painel_modo(
                        letra_grande="—",
                        cor="#202124",
                        detalhe="Aperte ESPAÇO, escreva uma letra e aperte ESPAÇO novamente.",
                    )
                    desenhar_ranking([])
                print(f"Modo alterado para: {estado['modo'].upper()}")

            elif tecla == "escape":
                with seg_lock:
                    estado["gravando"] = False
                atualizar_painel_modo(letra_grande="—", cor="#202124", detalhe="Gravação cancelada.")
                print("Gravação cancelada.")

            elif tecla == "backspace":
                if estado["historico_treino"]:
                    ultima, caminho_csv = estado["historico_treino"].pop()
                    if ultima in templates and templates[ultima]:
                        templates[ultima].pop()
                        if not templates[ultima]:
                            del templates[ultima]
                    if caminho_csv and os.path.exists(caminho_csv):
                        os.remove(caminho_csv)
                        if ultima in arquivos_por_letra and caminho_csv in arquivos_por_letra[ultima]:
                            arquivos_por_letra[ultima].remove(caminho_csv)
                    if estado["modo_legado_6d"]:
                        salvar_templates_json(templates, ARQUIVO_TEMPLATES_LEGADO)
                    reajustar_modelo()
                    atualizar_painel_modo(detalhe=f"Último exemplo de '{ultima}' removido.")
                    print(f"Desfeito último exemplo de '{ultima}'. {resumo_base(templates)}")
                else:
                    print("Nada para desfazer nesta sessão.")

            elif tecla == "delete" and estado["modo"] == "treino" and not estado["gravando"]:
                letra = estado["letra_treino"]
                if letra in templates:
                    del templates[letra]
                    for p in arquivos_por_letra.pop(letra, []):
                        if os.path.exists(p):
                            os.remove(p)
                    if estado["modo_legado_6d"]:
                        salvar_templates_json(templates, ARQUIVO_TEMPLATES_LEGADO)
                    reajustar_modelo()
                    atualizar_painel_modo(
                        letra_grande=letra,
                        cor="#e37400",
                        detalhe=f"Todos os exemplos de '{letra}' foram apagados.",
                    )
                    print(f"Exemplos de '{letra}' apagados. {resumo_base(templates)}")

            elif tecla == "f2":
                with seg_lock:
                    estado["gravando"] = False
                estado["recalibrar"] = True

            elif tecla == "f3":
                estado["info_loocv"] = imprimir_relatorio_loocv(modelo)
                atualizar_painel_modo(detalhe=f"Relatório impresso no terminal | {estado['info_loocv']}")

            elif tecla == "f4" and not estado["gravando"]:
                templates.clear()
                arquivos_por_letra.clear()
                novos_t, novos_a = carregar_base_bruta(PASTA_DADOS_LETRAS)
                templates.update(novos_t)
                arquivos_por_letra.update(novos_a)
                estado["modo_legado_6d"] = False
                modelo.usar_augmentation = not args.sem_aug
                modelo.ajustar(templates, usar_cache=True)
                if len(modelo.labels) >= 2:
                    acc, hits, total, _, _ = modelo.avaliar_loocv()
                    estado["info_loocv"] = f"LOOCV: {acc:.1f}% ({hits}/{total})"
                else:
                    estado["info_loocv"] = ""
                atualizar_painel_modo(
                    letra_grande="—" if templates else estado["letra_treino"],
                    cor="#1e8e3e" if templates else "#1a73e8",
                    detalhe=f"Base World-6D recarregada | {estado['info_loocv']}",
                )
                print(f"Base World-6D recarregada. {resumo_base(templates)}")

            elif estado["modo"] == "treino" and not estado["gravando"] and len(tecla) == 1 and tecla.isalnum():
                estado["letra_treino"] = tecla.upper()
                qtd = len(templates.get(estado["letra_treino"], []))
                atualizar_painel_modo(
                    letra_grande=estado["letra_treino"],
                    cor="#1a73e8",
                    detalhe=f"Letra alvo: '{estado['letra_treino']}' ({qtd} exemplos). ESPAÇO grava | DEL limpa.",
                )
                print(f"Letra de treino selecionada: {estado['letra_treino']} ({qtd} exemplos)")

        fig.canvas.mpl_connect("key_press_event", on_key)
        if estado["modo"] == "treino":
            atualizar_painel_modo(
                letra_grande=estado["letra_treino"],
                cor="#1a73e8",
                detalhe="Digite A-Z para escolher a letra e ESPAÇO para gravar exemplos.",
            )
        else:
            atualizar_painel_modo(
                letra_grande="—",
                cor="#202124",
                detalhe="Aperte ESPAÇO, escreva uma letra e aperte ESPAÇO novamente.",
            )
        desenhar_ranking([])
        redesenhar_completo()

        print("\nControles (clique dentro da janela do gráfico):")
        print("  ESPAÇO    -> iniciar / finalizar gravação de uma letra")
        print("  TAB       -> alternar entre MODO TREINO e MODO RECONHECER")
        print("  A-Z / 0-9 -> (no MODO TREINO) selecionar qual letra gravar")
        print("  BACKSPACE -> desfazer último exemplo gravado (apaga o CSV também)")
        print("  DELETE    -> (no MODO TREINO) apagar todos os exemplos da letra selecionada")
        print("  F2        -> recalibrar caneta parada")
        print("  F3        -> rodar validação cruzada (LOOCV sem vazamento) e matriz de confusão")
        print("  F4        -> recarregar base bruta World-6D em dados/brutos/letras/")
        print("  ESC       -> cancelar gravação atual\n")

        ultimo_plot = 0.0
        intervalo_plot = 1.0 / FPS_PLOT
        ultimo_win_title = 0.0
        ultimo_hz_int = -1

        while plt.fignum_exists(fig.number):
            if estado["recalibrar"]:
                estado["recalibrar"] = False
                g0_n, bias_n, fs_n = leitor.calibrar(TEMPO_CALIBRACAO)
                estado["g0"] = g0_n
                estado["bias_g"] = bias_n
                atualizar_painel_modo(detalhe=f"Sensor recalibrado (~{fs_n:.0f} Hz).")

            lote = leitor.drenar()
            novos_dados = bool(lote)
            bias0 = float(estado["bias_g"][0])
            bias1 = float(estado["bias_g"][1])
            bias2 = float(estado["bias_g"][2])

            for am in lote:
                recentes_gyr.append([am.gx, am.gy, am.gz])
                dados["ax"].append(am.ax)
                dados["ay"].append(am.ay)
                dados["az"].append(am.az)
                dados["gx"].append(am.gx - bias0)
                dados["gy"].append(am.gy - bias1)
                dados["gz"].append(am.gz - bias2)

                if csv_writer:
                    csv_writer.writerow([
                        f"{am.t_s:.6f}", am.ax, am.ay, am.az, am.gx, am.gy, am.gz,
                    ])

            agora = time.perf_counter()

            # Atualiza título da janela do SO no máximo a cada 2s (custo zero no Matplotlib!)
            if agora - ultimo_win_title >= 2.0:
                hz_int = int(round(leitor.taxa_hz_estimada))
                if abs(hz_int - ultimo_hz_int) >= 3:
                    ts_tag = "MCU" if leitor.usa_timestamp_mcu else "PC"
                    fig.canvas.manager.set_window_title(
                        f"Caneta IMU — Reconhecimento A-Z ({hz_int} Hz | ts:{ts_tag})"
                    )
                    ultimo_hz_int = hz_int
                ultimo_win_title = agora

            if blit_state["precisa_full_draw"]:
                for chave, linha_plot in linhas_acc.items():
                    linha_plot.set_ydata(np.fromiter(dados[chave], dtype=float, count=JANELA))
                for chave, linha_plot in linhas_gyr.items():
                    linha_plot.set_ydata(np.fromiter(dados[chave], dtype=float, count=JANELA))
                redesenhar_completo()
                fig.canvas.flush_events()
                ultimo_plot = agora
            elif agora - ultimo_plot >= intervalo_plot:
                if novos_dados:
                    for chave, linha_plot in linhas_acc.items():
                        linha_plot.set_ydata(np.fromiter(dados[chave], dtype=float, count=JANELA))
                    for chave, linha_plot in linhas_gyr.items():
                        linha_plot.set_ydata(np.fromiter(dados[chave], dtype=float, count=JANELA))
                    desenhar_curvas_blit()
                fig.canvas.flush_events()
                ultimo_plot = agora
            else:
                fig.canvas.flush_events()
                time.sleep(0.004)

    except KeyboardInterrupt:
        pass
    finally:
        leitor.definir_callback(None)
        if csv_file:
            csv_file.close()
        leitor.fechar()
        plt.close("all")


if __name__ == "__main__":
    main()
