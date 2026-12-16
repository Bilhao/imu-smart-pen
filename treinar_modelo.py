"""
Treinamento e Diagnóstico Offline da Caneta IMU.

Uso:
  python Projeto/treinar_modelo.py
  python Projeto/treinar_modelo.py --usuario goncalo
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imu_pipeline import (
    PASTA_RESULTADOS,
    ClassificadorCaneta,
    carregar_base_bruta,
    carregar_csv_bruto,
    imprimir_relatorio_loocv,
    resolver_caminhos_usuario,
    resumo_base,
)


def auditar_csvs(arquivos_por_letra: dict[str, list[str]]) -> None:
    fs_list, dur_list, alertas = [], [], []
    for _, caminhos in sorted(arquivos_por_letra.items()):
        for p in caminhos:
            t, _, _ = carregar_csv_bruto(p)
            if len(t) < 2:
                continue
            dur = float(t[-1] - t[0])
            fs = (len(t) - 1) / max(dur, 1e-6)
            gaps = int(np.sum(np.diff(t) > 0.02))
            fs_list.append(fs)
            dur_list.append(dur)
            if fs < 250.0 or gaps > 2:
                alertas.append(f"{os.path.basename(p)} ({fs:.0f} Hz, {gaps} buracos >20ms)")

    if fs_list:
        print("=== Auditoria de Aquisição ===")
        print(f"  Arquivos: {len(fs_list)} | Taxa média: {np.mean(fs_list):.1f} Hz (min {np.min(fs_list):.0f}) | Duração média: {np.mean(dur_list):.2f}s")
        if alertas:
            print(f"  Atenção ({len(alertas)} arquivos): " + ", ".join(alertas[:6]))
        else:
            print("  Qualidade temporal OK: sem buracos > 20 ms.")
        print()


def salvar_matriz_confusao(labels: list[str], cm: np.ndarray, acc: float, titulo: str, nome_arquivo: str) -> str:
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    caminho = os.path.join(PASTA_RESULTADOS, nome_arquivo)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.75 * len(labels) + 2.0), max(5.0, 0.65 * len(labels) + 1.8)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("Previsto"); ax.set_ylabel("Real")
    ax.set_title(f"Matriz de Confusão — LOOCV: {acc:.1f}% ({titulo})")

    vmax = max(1, int(np.max(cm)))
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > 0.55 * vmax else "#202124", fontweight="bold" if i == j else "normal")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def salvar_importancia_sensores(resultados: list[tuple[str, float]], usuario: str, nome_arquivo: str) -> str:
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    caminho = os.path.join(PASTA_RESULTADOS, nome_arquivo)
    nomes = [r[0] for r in resultados]
    accs = [r[1] for r in resultados]
    cores = ["#9aa0a6", "#4285f4", "#34a853", "#1a73e8"]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    barras = ax.bar(nomes, accs, color=cores[: len(nomes)], width=0.55)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Acurácia LOOCV (%)")
    ax.set_title(f"Importância por Canal de Sensor — Base [{usuario}]")
    ax.grid(True, axis="y", alpha=0.3)
    for b, a in zip(barras, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 1.8, f"{a:.1f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnóstico Offline da Caneta IMU")
    parser.add_argument("--usuario", default="todos", help="Usuário em dados/brutos/<usuario>/ (ou 'todos')")
    args = parser.parse_args()

    usuario, pastas_leitura, _, cache_sig, cache_dtw = resolver_caminhos_usuario(args.usuario)
    templates, arquivos = carregar_base_bruta(pastas_leitura, caminho_cache=cache_sig)
    if not templates:
        print(f"Nenhum CSV encontrado para '{usuario}' em {pastas_leitura}.")
        return

    print(f"Base [{usuario}] — {resumo_base(templates)}\n")
    auditar_csvs(arquivos)

    m = ClassificadorCaneta(usar_augmentation=True)
    m.ajustar(templates, usar_cache=True, caminho_cache=cache_dtw)

    acc_a, ha, ta, _, _ = m.avaliar_loocv(wg=0.0, wd=0.0, wa=1.5)
    acc_g, hg, tg, _, _ = m.avaliar_loocv(wg=1.5, wd=0.0, wa=0.0)
    acc_d, hd, td, _, _ = m.avaliar_loocv(wg=0.0, wd=1.5, wa=0.0)
    acc_f, hf, tf, cm_f, out_f = m.avaliar_loocv()

    print(f"Importância dos canais — LOOCV [{usuario}] (sem vazamento):")
    print(f"  1. Somente Acelerômetro (D_acc)  : {ha}/{ta} ({acc_a:.1f}%)")
    print(f"  2. Somente Giroscópio   (D_gyr)  : {hg}/{tg} ({acc_g:.1f}%)")
    print(f"  3. Derivada do Giro     (D_dgyr) : {hd}/{td} ({acc_d:.1f}%)")
    print(f"  4. Fusão Multi-Kernel   (Final)  : {hf}/{tf} ({acc_f:.1f}%)")
    imprimir_relatorio_loocv(m)

    if out_f:
        print("Arquivos mais difíceis:")
        for letra, idx, dist in out_f[:8]:
            nome = os.path.basename(arquivos[letra][idx]) if idx < len(arquivos.get(letra, [])) else f"{letra}#{idx}"
            print(f"  - {nome} (d={dist:.2f})")
        print()

    sufixo = "" if usuario == "todos" else f"_{usuario}"
    cm_path = salvar_matriz_confusao(m.labels, cm_f, acc_f, f"Multi-Kernel DTW [{usuario}]", f"matriz_confusao{sufixo}.png")
    imp_path = salvar_importancia_sensores(
        [("Acelerômetro\n(D_acc)", acc_a), ("Giroscópio\n(D_gyr)", acc_g), ("Deriv. Giro\n(D_dgyr)", acc_d), ("Multi-Kernel\n(Fusão)", acc_f)],
        usuario,
        f"importancia_sensores{sufixo}.png",
    )
    print(f"Matriz de confusão salva em: {cm_path}")
    print(f"Gráfico de sensores salvo em: {imp_path}")


if __name__ == "__main__":
    main()
