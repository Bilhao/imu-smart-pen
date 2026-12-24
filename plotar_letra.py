from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from imu_pipeline import carregar_csv_bruto, preprocessar_bruto


def plotar_letra():  # chage the path according to the letter and the axis
    caminho_csv = (
        Path(__file__).resolve().parent
        / "dados"
        / "brutos"
        / "maria"
        / "letras"
        / "I_003.csv"
    )
    t, aceleracao, giroscopio = carregar_csv_bruto(str(caminho_csv))
    assinatura = preprocessar_bruto(t, aceleracao, giroscopio)
    tempo_normalizado = np.linspace(0.0, 1.0, len(assinatura))

    fig, ax = plt.subplots(figsize=(10, 5))
    for indice, canal in enumerate(("ax", "ay", "az", "gx", "gy", "gz")):
        ax.plot(tempo_normalizado, assinatura[:, indice], label=canal, linewidth=1.2)

    ax.set_title("Sinal filtrado da letra I (Maria, amostra 3)")
    ax.set_xlabel("Tempo normalizado (0 a 1)")
    ax.set_ylabel("Amplitude normalizada")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=3)
    plt.show()
    return fig, ax


plotar_letra()
