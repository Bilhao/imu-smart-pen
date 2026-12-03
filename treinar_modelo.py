"""
Treinamento e Diagnóstico Offline da Caneta IMU.

Uso:
  python Projeto/treinar_modelo.py

O script:
1. Carrega todas as gravações brutas em `dados/brutos/letras/` (ou, se vazio, analisa o
   arquivo legado `modelos/templates_letras.json`).
2. Audita a qualidade dos timestamps (taxa real Hz, buracos > 20 ms, duração por letra).
3. Executa LOOCV estritamente sem vazamento comparando:
   - DTW-KRR sem augmentation
   - DTW-KRR com augmentation físico (rotações de pegada)
4. Lista os arquivos mais problemáticos/outliers para limpeza rápida.
5. Salva a matriz de confusão em `resultados/matriz_confusao.png` e exporta os templates
   processados 9D em `modelos/templates_9d.json` quando houver dados brutos.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imu_pipeline import (
    ARQUIVO_TEMPLATES_LEGADO,
    PASTA_DADOS_LETRAS,
    PASTA_MODELOS,
    PASTA_RESULTADOS,
    ClassificadorCaneta,
    carregar_base_bruta,
    carregar_csv_bruto,
    carregar_templates_json,
    imprimir_relatorio_loocv,
    resumo_base,
    salvar_templates_json,
)


def auditar_csvs_brutos(arquivos_por_letra: dict[str, list[str]]) -> None:
    fs_list, dur_list, gaps_list = [], [], []
    alertas = []
    for letra, caminhos in sorted(arquivos_por_letra.items()):
        for p in caminhos:
            t, _, _ = carregar_csv_bruto(p)
            if len(t) < 2:
                continue
            dur = float(t[-1] - t[0])
            dt = np.diff(t)
            fs = (len(t) - 1) / max(dur, 1e-6)
            n_gaps = int(np.sum(dt > 0.02))
            fs_list.append(fs)
            dur_list.append(dur)
            gaps_list.append(n_gaps)
            if fs < 250.0 or n_gaps > 2:
                alertas.append(f"{os.path.basename(p)} ({fs:.0f} Hz, {n_gaps} buracos >20ms)")

    if fs_list:
        print("=== Auditoria de Aquisição (CSVs brutos) ===")
        print(
            f"  Total de arquivos: {len(fs_list)} | "
            f"Taxa média: {np.mean(fs_list):.1f} Hz (min {np.min(fs_list):.0f}) | "
            f"Duração média: {np.mean(dur_list):.2f}s"
        )
        if alertas:
            print(f"  ATENÇÃO ({len(alertas)} arquivos com taxa baixa ou buracos):")
            for a in alertas[:8]:
                print(f"    - {a}")
        else:
            print("  Qualidade temporal excelente: sem buracos > 20 ms.")
        print()


def salvar_matriz_confusao(labels: list[str], cm: np.ndarray, acc: float, titulo_extra: str) -> str:
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    caminho = os.path.join(PASTA_RESULTADOS, "matriz_confusao.png")

    fig, ax = plt.subplots(figsize=(max(6.0, 0.75 * len(labels) + 2.0), max(5.0, 0.65 * len(labels) + 1.8)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de Confusão — LOOCV: {acc:.1f}% ({titulo_extra})")

    vmax = max(1, int(np.max(cm)))
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            cor = "white" if val > 0.55 * vmax else "#202124"
            ax.text(j, i, str(val), ha="center", va="center", color=cor, fontweight="bold" if i == j else "normal")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def main() -> None:
    templates, arquivos = carregar_base_bruta(PASTA_DADOS_LETRAS)
    usando_brutos = bool(templates)

    if usando_brutos:
        print(f"Carregados CSVs brutos de {PASTA_DADOS_LETRAS}")
        print(resumo_base(templates))
        print()
        auditar_csvs_brutos(arquivos)
    else:
        print(f"Nenhum CSV bruto em {PASTA_DADOS_LETRAS}.")
        print(f"Analisando base legada em {ARQUIVO_TEMPLATES_LEGADO}...\n")
        templates = carregar_templates_json(ARQUIVO_TEMPLATES_LEGADO)
        if not templates:
            print("Nenhuma base encontrada. Rode caneta.py para gravar exemplos primeiro.")
            return
        print(resumo_base(templates))

    # 1. Avaliação sem augmentation (sem sobrescrever o cache principal com augmentation)
    m_sem = ClassificadorCaneta(usar_augmentation=False)
    m_sem.ajustar(templates, usar_cache=False)
    acc_sem, hits_sem, tot_sem, cm_sem, out_sem = m_sem.avaliar_loocv()

    if usando_brutos:
        # 2. Avaliação com augmentation físico (gera/usa cache_dtw_world6d.npz)
        m_aug = ClassificadorCaneta(usar_augmentation=True)
        m_aug.ajustar(templates, usar_cache=True)
        acc_aug, hits_aug, tot_aug, cm_aug, out_aug = m_aug.avaliar_loocv()

        print(f"Comparação LOOCV (sem vazamento):")
        print(f"  World-6D sem augmentation : {hits_sem}/{tot_sem} ({acc_sem:.1f}%)")
        print(f"  World-6D COM augmentation : {hits_aug}/{tot_aug} ({acc_aug:.1f}%)")
        imprimir_relatorio_loocv(m_aug)

        if out_aug:
            print("Arquivos mais difíceis / possíveis gravações ruins para revisar:")
            for letra, idx, dist in out_aug[:8]:
                nome = os.path.basename(arquivos[letra][idx]) if idx < len(arquivos.get(letra, [])) else f"{letra}#{idx}"
                print(f"  - {nome} (distância intra-classe = {dist:.2f})")
            print()

        img_path = salvar_matriz_confusao(m_aug.labels, cm_aug, acc_aug, "World-6D + Augmentation")
        out_json = os.path.join(PASTA_MODELOS, "templates_world6d.json")
        salvar_templates_json(templates, out_json)
        print(f"Templates World-6D exportados em: {out_json}")
        print(f"Matriz de confusão salva em: {img_path}")
    else:
        imprimir_relatorio_loocv(m_sem)
        img_path = salvar_matriz_confusao(m_sem.labels, cm_sem, acc_sem, "Legado 6D")
        print(f"Matriz de confusão salva em: {img_path}")


if __name__ == "__main__":
    main()
