"""
Caneta IMU — Treino manual (ESPAÇO) e Reconhecimento de Letras em Tempo Real.

Melhorias implementadas sobre a versão anterior:
- Leitura serial em thread dedicada (nunca bloqueada pelo Matplotlib -> sem perda de amostras).
- Usa timestamp real de hardware `t:<micros>` do Arduino (elimina distorção temporal).
- Fusão sensorial (Mahony) + Butterworth fase zero em grade uniforme (assinatura 9D alinhada à gravidade).
- Data augmentation físico (rotações de pegada no eixo vertical) sem vazamento na validação cruzada.
- Salva SEMPRE o sinal bruto de cada letra em `dados/brutos/letras/` para re-treino offline.
- Mantém fluxo manual confiável com ESPAÇO (iniciar/parar) e compatibilidade com `modelos/templates_letras.json`.
"""

import argparse
import csv
import os
import time
from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from imu_pipeline import (
    ARQUIVO_TEMPLATES_LEGADO,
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
JANELA = 600                    # ~1.5 s a 400 Hz
SALVAR_CSV_FLUXO = False
TEMPO_CALIBRACAO = 1.5
FPS_PLOT = 30.0
LIMIAR_CONFIANCA_DIST = 1.30


def extrair_assinatura(
    t_arr: np.ndarray,
    a_arr: np.ndarray,
    g_arr: np.ndarray,
    bias_g_local: np.ndarray,
    modo_legado_6d: bool,
) -> np.ndarray:
    """
    Gera assinatura 9D [a_lin_w, g_w, ang_w] no modo novo, ou projeta para 6D [a_lin_w, g_w]
    quando estiver operando sobre a base legada `modelos/templates_letras.json`.
    """
    sig9 = preprocessar_bruto(t_arr, a_arr, g_arr, bias_g_local=bias_g_local, n_pontos=N_PONTOS)
    if modo_legado_6d:
        return sig9[:, :6]
    return sig9


def main() -> None:
    parser = argparse.ArgumentParser(description="Caneta IMU - Treino manual e Reconhecimento")
    parser.add_argument("--porta", default=PORTA_PADRAO, help=f"Porta serial (padrão: {PORTA_PADRAO})")
    parser.add_argument("--baud", type=int, default=BAUD_PADRAO, help=f"Baud rate (padrão: {BAUD_PADRAO})")
    parser.add_argument("--sem-aug", action="store_true", help="Desativa data augmentation físico")
    parser.add_argument("--legado", action="store_true", help="Força carregar modelos/templates_letras.json (6D)")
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
        origem_ts = "MCU micros()" if leitor.usa_timestamp_mcu else "PC fallback (atualize o firmware!)"
        print(
            f"Calibração OK (~{fs_cal:.0f} Hz | ts: {origem_ts}) | "
            f"|g|={np.linalg.norm(g0):.3f}g | bias_g={np.round(bias_g, 2)} dps"
        )
        if not leitor.usa_timestamp_mcu:
            print(
                "AVISO: O Arduino ainda está sem timestamp 't:<micros>'. "
                "Regrave Projeto/arduino/caneta_imu/caneta_imu.ino para eliminar distorção temporal."
            )

        # Carrega base: prioridade para CSVs brutos em dados/brutos/letras/ (9D);
        # se estiver vazia, cai para modelos/templates_letras.json (legado 6D).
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
                # Detecta se o JSON tem 6 canais (legado) ou 9 canais
                prim = next(iter(leg.values()))[0]
                modo_legado_6d = (prim.shape[1] == 6)
                print(
                    f"Base carregada de {ARQUIVO_TEMPLATES_LEGADO} "
                    f"({'legado 6D' if modo_legado_6d else '9D'}) | {resumo_base(templates)}"
                )
                if modo_legado_6d:
                    print(
                        "Dica: novos exemplos gravados aqui são salvos em bruto em dados/brutos/letras/. "
                        "Aperte F4 se quiser iniciar uma base 9D limpa só com os novos dados brutos."
                    )
            else:
                print("Nenhum dado salvo ainda. Iniciando em MODO TREINO 9D (ESPAÇO grava cada letra).")
        else:
            print(f"Base bruta 9D carregada de {PASTA_DADOS_LETRAS} | {resumo_base(templates)}")

        modelo = ClassificadorCaneta(usar_augmentation=(not args.sem_aug and not modo_legado_6d))
        info_loocv = ""
        if templates:
            modelo.ajustar(templates)
            info_loocv = imprimir_relatorio_loocv(modelo)

        dados = {
            k: deque([0.0] * JANELA, maxlen=JANELA)
            for k in ("ax", "ay", "az", "gx", "gy", "gz")
        }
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
            "historico_treino": [],  # lista de (letra, caminho_csv_ou_None)
            "info_loocv": info_loocv,
        }

        # Callback direto na thread serial: grava TODAS as amostras sem perder nenhuma durante o plot
        import threading
        seg_lock = threading.Lock()

        def on_amostra_serial(am: AmostraIMU) -> None:
            with seg_lock:
                if estado["gravando"]:
                    estado["seg_t"].append(am.t_s)
                    estado["seg_a"].append([am.ax, am.ay, am.az])
                    estado["seg_g"].append([am.gx, am.gy, am.gz])

        leitor.definir_callback(on_amostra_serial)

        plt.ion()
        fig = plt.figure(figsize=(13.8, 7.6))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.35)
        ax_acc = fig.add_subplot(gs[0, 0])
        ax_gyr = fig.add_subplot(gs[1, 0], sharex=ax_acc)
        ax_res = fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[1, 1])

        fig.canvas.manager.set_window_title("Caneta IMU — Reconhecimento de Letras (Thread 400Hz + DTW-KRR)")

        linhas_acc = {k: ax_acc.plot(dados[k], label=k, lw=1.3)[0] for k in ("ax", "ay", "az")}
        ax_acc.set_title("Acelerômetro ao vivo (g)")
        ax_acc.set_ylim(-2.5, 2.5)
        ax_acc.grid(True, alpha=0.3)
        ax_acc.legend(loc="upper right")

        linhas_gyr = {k: ax_gyr.plot(dados[k], label=k, lw=1.3)[0] for k in ("gx", "gy", "gz")}
        ax_gyr.set_title("Giroscópio ao vivo sem bias (dps)")
        ax_gyr.set_ylim(-250, 250)
        ax_gyr.set_xlabel("Amostras recentes")
        ax_gyr.grid(True, alpha=0.3)
        ax_gyr.legend(loc="upper right")

        ax_res.set_xlim(0, 1)
        ax_res.set_ylim(0, 1)
        ax_res.axis("off")
        txt_modo = ax_res.text(
            0.5, 0.93, "", ha="center", va="top", fontsize=9.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#e8f0fe", edgecolor="#1a73e8"),
        )
        txt_letra = ax_res.text(
            0.5, 0.50, "—", ha="center", va="center", fontsize=84, fontweight="bold", color="#202124",
        )
        txt_detalhe = ax_res.text(
            0.5, 0.16, "", ha="center", va="center", fontsize=9.5, color="#3c4043",
        )
        txt_base = ax_res.text(
            0.5, 0.02, "", ha="center", va="bottom", fontsize=8.3, color="#5f6368",
        )

        def atualizar_painel_modo(
            letra_grande: str | None = None,
            cor: str = "#202124",
            detalhe: str | None = None,
        ) -> None:
            fs_now = leitor.taxa_hz_estimada
            ts_tag = "MCU" if leitor.usa_timestamp_mcu else "PC!"
            dim_tag = "Legado" if estado["modo_legado_6d"] else ("World6D+Aug" if modelo.usar_augmentation else "World6D")

            if estado["gravando"]:
                if estado["modo"] == "treino":
                    label_modo = f"● GRAVANDO LETRA '{estado['letra_treino']}' (ESPAÇO para salvar)"
                else:
                    label_modo = "● GRAVANDO LETRA... (ESPAÇO para reconhecer)"
                txt_modo.set_text(label_modo)
                txt_modo.set_bbox(dict(boxstyle="round,pad=0.35", facecolor="#fce8e6", edgecolor="#d93025"))
                ax_acc.set_title(f"Acelerômetro (g)  [● GRAVANDO | {fs_now:.0f} Hz {ts_tag}]", color="#c5221f", fontweight="bold")
            else:
                ax_acc.set_title(f"Acelerômetro ao vivo (g)  [{fs_now:.0f} Hz | ts:{ts_tag} | {dim_tag}]", color="#202124", fontweight="normal")
                if estado["modo"] == "treino":
                    qtd = len(templates.get(estado["letra_treino"], []))
                    txt_modo.set_text(
                        f"MODO TREINO — Letra: [ {estado['letra_treino']} ] ({qtd} ex.) | A-Z muda | DEL limpa | TAB: reconhecer"
                    )
                    txt_modo.set_bbox(dict(boxstyle="round,pad=0.35", facecolor="#fef7e0", edgecolor="#f9ab00"))
                else:
                    txt_modo.set_text("MODO RECONHECER | ESPAÇO: gravar | TAB: treinar | F2: calib | F3: LOOCV | F4: base 9D")
                    txt_modo.set_bbox(dict(boxstyle="round,pad=0.35", facecolor="#e6f4ea", edgecolor="#1e8e3e"))

            if letra_grande is not None:
                txt_letra.set_text(letra_grande)
                txt_letra.set_color(cor)
            if detalhe is not None:
                txt_detalhe.set_text(detalhe)

            rodape = resumo_base(templates)
            if estado["info_loocv"]:
                rodape += f"   |   {estado['info_loocv']}"
            txt_base.set_text(rodape)

        def desenhar_ranking(ranking: list[tuple[str, float, float]]) -> None:
            ax_bar.clear()
            if not ranking:
                ax_bar.set_title("Ranking de Confiança (DTW-KRR)")
                ax_bar.text(
                    0.5, 0.5,
                    "Treine letras com TAB (ideal: 5-8 ex. por letra no modo 9D+Aug)\ne aperte ESPAÇO para reconhecer",
                    ha="center", va="center", color="#5f6368", transform=ax_bar.transAxes,
                )
                ax_bar.set_xticks([])
                ax_bar.set_yticks([])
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

        def desenhar_assinatura_salva(assinatura: np.ndarray, letra: str, qtd: int) -> None:
            ax_bar.clear()
            if assinatura.shape[1] == 9:
                nomes = ("ax_w", "ay_w", "az_w", "gx_w", "gy_w", "gz_w", "angX", "angY", "angZ")
            else:
                nomes = ("ax", "ay", "az", "gx", "gy", "gz")
            for idx, nome in enumerate(nomes):
                ax_bar.plot(assinatura[:, idx], label=nome, lw=1.15)
            ax_bar.set_title(f"Assinatura salva: '{letra}' (#{qtd})")
            ax_bar.set_xlabel("Tempo normalizado (0 -> fim da letra)")
            ax_bar.grid(True, alpha=0.3)
            ax_bar.legend(loc="upper right", ncol=3, fontsize=7.5)

        def reajustar_modelo(letra_nova: str | None = None, sig_nova: np.ndarray | None = None) -> None:
            if letra_nova is not None and sig_nova is not None:
                modelo.adicionar_exemplo_incremental(letra_nova, sig_nova)
            else:
                modelo.ajustar(templates)

            if len(modelo.labels) >= 2:
                estado["info_loocv"] = "Aperte F3 para atualizar LOOCV"
            else:
                estado["info_loocv"] = ""

        def on_key(event) -> None:
            tecla = event.key
            if tecla is None:
                return

            if tecla == " ":
                if not estado["gravando"]:
                    # Estima bias local do giroscópio antes da mão ir ao Espaço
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

                    assinatura = extrair_assinatura(
                        t_arr, a_arr, g_arr, estado["bias_g_local"], estado["modo_legado_6d"]
                    )

                    if estado["modo"] == "treino":
                        letra = estado["letra_treino"]
                        # Sempre salva o CSV bruto em dados/brutos/letras/!
                        caminho_csv = salvar_bruto_letra(
                            letra, t_arr, a_arr, g_arr, bias_g=estado["bias_g_local"], pasta=PASTA_DADOS_LETRAS
                        )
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
                            detalhe=f"Confiança: {conf:.1f}% | Dist. DTW: {dist:.2f} | {dur:.2f}s ({fs_seg:.0f} Hz)",
                        )
                        desenhar_ranking(ranking)
                        top_str = " | ".join(f"{l}:{p:.0f}%(d={d:.2f})" for l, p, d in ranking[:4])
                        print(f"<< Reconhecido: {exibir} ({conf:.1f}%) | {top_str}")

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
                # Recarrega exclusivamente a base bruta 9D em dados/brutos/letras/
                templates.clear()
                arquivos_por_letra.clear()
                novos_t, novos_a = carregar_base_bruta(PASTA_DADOS_LETRAS)
                templates.update(novos_t)
                arquivos_por_letra.update(novos_a)
                estado["modo_legado_6d"] = False
                modelo.usar_augmentation = not args.sem_aug
                reajustar_modelo()
                if not templates:
                    estado["modo"] = "treino"
                    atualizar_painel_modo(
                        letra_grande=estado["letra_treino"],
                        cor="#1a73e8",
                        detalhe="Nova base bruta 9D iniciada! Grave 5-8 exemplos por letra com ESPAÇO.",
                    )
                else:
                    atualizar_painel_modo(
                        letra_grande="—",
                        cor="#1e8e3e",
                        detalhe=f"Base 9D carregada de dados/brutos/letras/ | {estado['info_loocv']}",
                    )
                print(f"Alternado para base bruta 9D. {resumo_base(templates)}")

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

        print("\nControles (clique dentro da janela do gráfico):")
        print("  ESPAÇO    -> iniciar / finalizar gravação de uma letra")
        print("  TAB       -> alternar entre MODO TREINO e MODO RECONHECER")
        print("  A-Z / 0-9 -> (no MODO TREINO) selecionar qual letra gravar")
        print("  BACKSPACE -> desfazer último exemplo gravado (apaga o CSV também)")
        print("  DELETE    -> (no MODO TREINO) apagar todos os exemplos da letra selecionada")
        print("  F2        -> recalibrar caneta parada")
        print("  F3        -> rodar validação cruzada (LOOCV sem vazamento) e matriz de confusão")
        print("  F4        -> iniciar / recarregar base bruta 9D em dados/brutos/letras/")
        print("  ESC       -> cancelar gravação atual\n")

        ultimo_plot = 0.0
        intervalo_plot = 1.0 / FPS_PLOT
        ultimo_titulo = 0.0

        while plt.fignum_exists(fig.number):
            if estado["recalibrar"]:
                estado["recalibrar"] = False
                g0_n, bias_n, fs_n = leitor.calibrar(TEMPO_CALIBRACAO)
                estado["g0"] = g0_n
                estado["bias_g"] = bias_n
                atualizar_painel_modo(detalhe=f"Sensor recalibrado (~{fs_n:.0f} Hz).")

            lote = leitor.drenar()
            novos_dados = bool(lote)
            for am in lote:
                recentes_gyr.append([am.gx, am.gy, am.gz])
                dados["ax"].append(am.ax)
                dados["ay"].append(am.ay)
                dados["az"].append(am.az)
                dados["gx"].append(am.gx - float(estado["bias_g"][0]))
                dados["gy"].append(am.gy - float(estado["bias_g"][1]))
                dados["gz"].append(am.gz - float(estado["bias_g"][2]))

                if csv_writer:
                    csv_writer.writerow([
                        f"{am.t_s:.6f}", am.ax, am.ay, am.az, am.gx, am.gy, am.gz,
                    ])

            agora = time.perf_counter()
            if agora - ultimo_plot >= intervalo_plot:
                if novos_dados:
                    for chave, linha_plot in linhas_acc.items():
                        linha_plot.set_ydata(dados[chave])
                    for chave, linha_plot in linhas_gyr.items():
                        linha_plot.set_ydata(dados[chave])
                if agora - ultimo_titulo >= 0.5:
                    atualizar_painel_modo()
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
        if csv_file:
            csv_file.close()
        leitor.fechar()
        plt.close("all")


if __name__ == "__main__":
    main()
#teste