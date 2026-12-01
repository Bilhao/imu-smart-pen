import csv
import json
import os
import time
from collections import deque

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import serial

# Desativa atalhos padrão do Matplotlib (ex.: 'q' fecha janela, 's' salva imagem)
# para que todas as teclas A-Z funcionem livremente no modo de treino.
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

PORTA = "COM10"                 # Troque se sua porta for diferente
BAUD = 115200
JANELA = 600                    # Quantidade de amostras visíveis (~1.5s a 400 Hz)
SALVAR_CSV = False              # Mude para True se quiser gravar o fluxo bruto em CSV
TEMPO_CALIBRACAO = 1.5          # Segundos com a caneta parada para estimar bias
ESPERA_INICIAL_MAX = 8.0        # Tempo máximo aguardando 1ª amostra após reset da placa
FPS_PLOT = 30.0                 # Taxa máxima de atualização dos gráficos

# Parâmetros otimizados do reconhecedor (DTW multivariado + Kernel Ridge balanceado)
N_PONTOS = 48                   # Tamanho fixo reamostrado de cada letra
BANDA_DTW = 20                  # Banda Sakoe-Chiba ampla para tolerar variações de ritmo
PESO_ACCEL = 0.50               # Giroscópio (1.0) carrega mais sinal que acelerômetro (0.5)
SUAVIZACAO_ASSINATURA = 5       # Suavização na curva de 48 pontos antes do DTW
KRR_GAMMA_MULT = 1.5            # Largura do kernel RBF sobre distância DTW
KRR_REG = 0.03                  # Regularização do Kernel Ridge
LIMIAR_CONFIANCA_DIST = 1.25    # Distância acima disso reduz confiança / marca '?'
ARQUIVO_TEMPLATES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "templates_letras.json",
)


def ler_amostra(linha: str) -> dict[str, float] | None:
    if "ax:" not in linha or "gx:" not in linha:
        return None
    try:
        pares = dict(item.split(":") for item in linha.split("\t"))
        return {k: float(pares[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz")}
    except (ValueError, KeyError):
        return None


def aguardar_primeira_amostra(ser: serial.Serial, timeout: float = ESPERA_INICIAL_MAX) -> bool:
    """Aguarda a placa terminar o reset/setup e começar a enviar dados válidos."""
    print("Aguardando dados da placa...")
    t_inicio = time.perf_counter()
    while time.perf_counter() - t_inicio < timeout:
        if ser.in_waiting:
            linha = ser.readline().decode("utf-8", errors="ignore").strip()
            if ler_amostra(linha) is not None:
                return True
        else:
            time.sleep(0.01)
    return False


def calibrar_sensor(ser: serial.Serial, duracao: float = TEMPO_CALIBRACAO) -> tuple[np.ndarray, np.ndarray]:
    """Estima vetor gravidade (g) e bias do giroscópio (dps) com a caneta parada."""
    aguardar_primeira_amostra(ser)
    print(f"Calibrando ({duracao:.1f}s)... mantenha a caneta PARADA.")
    ser.reset_input_buffer()
    acc_cal = []
    gyr_cal = []
    t_inicio = time.perf_counter()

    while time.perf_counter() - t_inicio < duracao:
        if ser.in_waiting:
            linha = ser.readline().decode("utf-8", errors="ignore").strip()
            amostra = ler_amostra(linha)
            if amostra is not None:
                acc_cal.append([amostra["ax"], amostra["ay"], amostra["az"]])
                gyr_cal.append([amostra["gx"], amostra["gy"], amostra["gz"]])
        else:
            time.sleep(0.002)

    if len(acc_cal) < 5:
        print("Aviso: poucas amostras na calibração; usando valores padrão.")
        return np.array([1.0, 0.0, 0.0]), np.zeros(3)

    g0 = np.mean(acc_cal, axis=0)
    bias_g = np.mean(gyr_cal, axis=0)
    fs_est = len(acc_cal) / max(duracao, 1e-3)
    print(
        f"Calibração OK ({len(acc_cal)} amostras, ~{fs_est:.0f} Hz) | "
        f"|g|={np.linalg.norm(g0):.3f}g | bias_g={np.round(bias_g, 2)} dps"
    )
    return g0, bias_g


def suavizar_media_movel(x: np.ndarray, k: int = 3) -> np.ndarray:
    k = int(k)
    if k % 2 == 0:
        k += 1
    if len(x) < k or k <= 1:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k, dtype=float) / k
    out = np.empty_like(x, dtype=float)
    for c in range(x.shape[1]):
        out[:, c] = np.convolve(xp[:, c], kernel, mode="valid")
    return out


def recortar_movimento(t: np.ndarray, a_dyn: np.ndarray, g_corr: np.ndarray) -> tuple[int, int]:
    """
    Remove pausas mortas no início e no fim da gravação usando janelas em
    SEGUNDOS (funciona igual a 65 Hz, 100 Hz ou 400 Hz).
    """
    n = len(a_dyn)
    if n < 12:
        return 0, n

    dur = float(t[-1] - t[0])
    fs = (n - 1) / dur if dur > 1e-3 else 100.0

    # Energia baseada principalmente na velocidade angular (muito mais limpa que accel)
    # somada à variação da aceleração
    da = np.vstack([np.zeros((1, 3)), np.diff(a_dyn, axis=0)])
    e_acc = np.linalg.norm(da, axis=1)
    e_gyr = np.linalg.norm(g_corr, axis=1)

    e_acc_n = e_acc / (np.percentile(e_acc, 95) + 1e-6)
    e_gyr_n = e_gyr / (np.percentile(e_gyr, 95) + 1e-6)
    energia = 0.30 * e_acc_n + 0.70 * e_gyr_n

    # Envelope de ~80 ms para não cortar pausas breves no meio da letra
    k_env = max(5, min(n, int(round(0.08 * fs))))
    kernel = np.ones(k_env, dtype=float) / k_env
    energia_s = np.convolve(energia, kernel, mode="same")

    pico = float(np.max(energia_s))
    if pico < 1e-6:
        return 0, n

    ativos = np.where(energia_s >= 0.14 * pico)[0]
    if len(ativos) < 6:
        return 0, n

    # Margem de ~40 ms antes e depois para preservar ataque e finalização do traço
    margem = max(3, int(round(0.04 * fs)))
    ini = max(0, int(ativos[0]) - margem)
    fim = min(n, int(ativos[-1]) + margem + 1)
    if fim - ini < 8:
        return 0, n
    return ini, fim


def preprocessar_assinatura(
    amostras_t: np.ndarray,
    amostras_a: np.ndarray,
    amostras_g: np.ndarray,
    bias_g_local: np.ndarray,
    n_pontos: int = N_PONTOS,
) -> np.ndarray:
    """
    Transforma um segmento bruto de IMU em uma assinatura normalizada (n_pontos, 6):
      1. Remove bias local do giroscópio e componente estática (gravidade) do acelerômetro.
      2. Aplica filtro passa-baixa (~25 ms) independente da taxa de amostragem.
      3. Recorta silêncio no início e no fim do traço (janelas em segundos).
      4. Reamostra no tempo normalizado [0, 1] para n_pontos.
      5. Normaliza por grupo (3 eixos accel juntos + 3 eixos gyro juntos).
    """
    t = np.asarray(amostras_t, dtype=float)
    a = np.asarray(amostras_a, dtype=float)
    g = np.asarray(amostras_g, dtype=float)

    n = len(t)
    dur_total = float(t[-1] - t[0]) if n > 1 else 0.0
    fs = (n - 1) / dur_total if dur_total > 1e-3 else 100.0

    g_corr = g - bias_g_local[None, :]
    a_dyn = a - np.mean(a, axis=0, keepdims=True)

    # Passa-baixa leve (~25 ms) remove ruído de alta frequência e tremor a 400 Hz
    k_lp = max(3, int(round(0.025 * fs)))
    a_dyn = suavizar_media_movel(a_dyn, k=k_lp)
    g_corr = suavizar_media_movel(g_corr, k=k_lp)

    ini, fim = recortar_movimento(t, a_dyn, g_corr)
    t = t[ini:fim]
    a_dyn = a_dyn[ini:fim]
    g_corr = g_corr[ini:fim]

    a_dyn = a_dyn - np.mean(a_dyn, axis=0, keepdims=True)

    dur = float(t[-1] - t[0])
    if dur > 1e-6:
        t_norm = (t - t[0]) / dur
    else:
        t_norm = np.linspace(0.0, 1.0, len(t))
    t_alvo = np.linspace(0.0, 1.0, n_pontos)

    a_res = np.column_stack([np.interp(t_alvo, t_norm, a_dyn[:, c]) for c in range(3)])
    g_res = np.column_stack([np.interp(t_alvo, t_norm, g_corr[:, c]) for c in range(3)])

    rms_a = float(np.sqrt(np.mean(np.sum(a_res ** 2, axis=1)))) + 1e-6
    rms_g = float(np.sqrt(np.mean(np.sum(g_res ** 2, axis=1)))) + 1e-6

    a_norm = a_res / rms_a
    g_norm = g_res / rms_g
    return np.hstack([a_norm, g_norm])


def preparar_para_dtw(assinatura: np.ndarray) -> np.ndarray:
    """Suaviza a curva de 48 pontos e aplica ponderação (giroscópio > acelerômetro)."""
    s = suavizar_media_movel(assinatura, k=SUAVIZACAO_ASSINATURA)
    return np.hstack([s[:, :3] * PESO_ACCEL, s[:, 3:]])


def dtw_distancia(seq1: np.ndarray, seq2: np.ndarray, banda: int = BANDA_DTW) -> float:
    """DTW multivariado com restrição de banda Sakoe-Chiba."""
    n, m = len(seq1), len(seq2)
    custo = np.linalg.norm(seq1[:, None, :] - seq2[None, :, :], axis=2)

    inf = 1e18
    dp = np.full((n + 1, m + 1), inf, dtype=float)
    dp[0, 0] = 0.0

    w = max(banda, abs(n - m))
    for i in range(1, n + 1):
        j_ini = max(1, i - w)
        j_fim = min(m, i + w)
        for j in range(j_ini, j_fim + 1):
            dp[i, j] = custo[i - 1, j - 1] + min(
                dp[i - 1, j],
                dp[i, j - 1],
                dp[i - 1, j - 1],
            )

    return float(dp[n, m] / max(n, m))


def dtw_lote(seq_ref: np.ndarray, seqs_arr: np.ndarray, banda: int = BANDA_DTW) -> np.ndarray:
    """
    Calcula a distância DTW multivariada entre `seq_ref` (N, C) e um lote
    `seqs_arr` (B, M, C) vetorizado em NumPy (20-40x mais rápido que loop Python).
    """
    b_size, m, _ = seqs_arr.shape
    n = len(seq_ref)
    if b_size == 0:
        return np.empty(0, dtype=float)

    # Matriz de custo (B, N, M) em uma única operação vetorizada
    diff = seqs_arr[:, None, :, :] - seq_ref[None, :, None, :]  # (B, N, M, C)
    custo = np.sqrt(np.sum(diff * diff, axis=3))

    inf = 1e18
    dp = np.full((b_size, n + 1, m + 1), inf, dtype=float)
    dp[:, 0, 0] = 0.0

    w = max(banda, abs(n - m))
    for i in range(1, n + 1):
        j_ini = max(1, i - w)
        j_fim = min(m, i + w)
        for j in range(j_ini, j_fim + 1):
            prev = np.minimum(dp[:, i - 1, j], dp[:, i, j - 1])
            prev = np.minimum(prev, dp[:, i - 1, j - 1])
            dp[:, i, j] = custo[:, i - 1, j - 1] + prev

    return dp[:, n, m] / float(max(n, m))


class ModeloDTWKRR:
    """
    Classificador balanceado de Kernel Ridge sobre kernel RBF de distância DTW.
    - Compensa desbalanceamento entre classes (ex.: 26 exemplos de 'A' vs 9 de 'D').
    - Mantém a matriz DTW em cache; usa DTW vetorizado em lote para treino/teste instantâneos.
    """

    def __init__(self) -> None:
        self.labels: list[str] = []
        self.seqs_arr: np.ndarray = np.empty((0, N_PONTOS, 6), dtype=float)
        self.y: np.ndarray = np.empty(0, dtype=int)
        self.D: np.ndarray = np.empty((0, 0), dtype=float)
        self.gamma: float = 1.0
        self.W_alpha: np.ndarray = np.empty((0, 0), dtype=float)

    def _resolver_pesos(self) -> None:
        m = len(self.y)
        if m == 0:
            self.W_alpha = np.empty((0, 0), dtype=float)
            return

        positivos = self.D[self.D > 0]
        med = float(np.median(positivos)) if len(positivos) > 0 else 1.0
        self.gamma = KRR_GAMMA_MULT / (med ** 2 + 1e-8)

        if len(self.labels) >= 2:
            K = np.exp(-self.gamma * (self.D ** 2))
            Y_oh = np.eye(len(self.labels), dtype=float)[self.y]
            counts = np.bincount(self.y, minlength=len(self.labels)).astype(float)
            sw = 1.0 / np.maximum(counts[self.y], 1.0)
            W = np.diag(sw)
            A = K @ W + KRR_REG * np.eye(m, dtype=float)
            alpha = np.linalg.solve(A, Y_oh)
            self.W_alpha = W @ alpha
        else:
            self.W_alpha = np.empty((0, 0), dtype=float)

    def ajustar(self, templates: dict[str, list[np.ndarray]]) -> None:
        self.labels = sorted(k for k, v in templates.items() if v)
        seqs_list: list[np.ndarray] = []
        y_list: list[int] = []
        for c_idx, letra in enumerate(self.labels):
            for seq in templates[letra]:
                seqs_list.append(preparar_para_dtw(seq))
                y_list.append(c_idx)

        self.y = np.asarray(y_list, dtype=int)
        m = len(seqs_list)
        if m == 0:
            self.seqs_arr = np.empty((0, N_PONTOS, 6), dtype=float)
            self.D = np.empty((0, 0), dtype=float)
            self.W_alpha = np.empty((0, 0), dtype=float)
            return

        self.seqs_arr = np.stack(seqs_list, axis=0)
        D = np.zeros((m, m), dtype=float)
        for i in range(m - 1):
            dists = dtw_lote(self.seqs_arr[i], self.seqs_arr[i + 1 :], banda=BANDA_DTW)
            D[i, i + 1 :] = dists
            D[i + 1 :, i] = dists
        self.D = D
        self._resolver_pesos()

    def classificar(
        self,
        assinatura: np.ndarray,
    ) -> tuple[str, float, list[tuple[str, float, float]], float]:
        """
        Retorna: (melhor_letra, confianca_pct, ranking[(letra, prob_pct, dist_min)], dist_min_melhor)
        """
        if not self.labels:
            return "?", 0.0, [], float("inf")

        q = preparar_para_dtw(assinatura)
        d_vec = dtw_lote(q, self.seqs_arr, banda=BANDA_DTW)

        # Menor distância DTW por classe (para diagnóstico e rejeição de ruído)
        min_dist_por_classe = np.array(
            [float(np.min(d_vec[self.y == c])) for c in range(len(self.labels))],
            dtype=float,
        )

        if len(self.labels) == 1:
            d0 = float(min_dist_por_classe[0])
            conf = float(np.clip(100.0 * np.exp(-max(d0 - 0.30, 0.0) * 1.4), 5.0, 99.9))
            return self.labels[0], conf, [(self.labels[0], conf, d0)], d0

        k_vec = np.exp(-self.gamma * (d_vec ** 2))
        scores = k_vec @ self.W_alpha  # (C,)

        # Converte scores KRR em probabilidades via softmax calibrado
        temp = 0.18
        logits = (scores - float(np.max(scores))) / temp
        exp_l = np.exp(np.clip(logits, -50.0, 0.0))
        probs = 100.0 * (exp_l / float(np.sum(exp_l)))

        ordem = np.argsort(-scores)
        melhor_idx = int(ordem[0])
        d_melhor = float(min_dist_por_classe[melhor_idx])

        # Penaliza confiança global se mesmo o melhor match estiver distante
        if d_melhor > LIMIAR_CONFIANCA_DIST:
            fator = float(np.exp(-(d_melhor - LIMIAR_CONFIANCA_DIST) * 1.4))
            probs = probs * fator

        ranking = [
            (self.labels[int(c)], float(probs[int(c)]), float(min_dist_por_classe[int(c)]))
            for c in ordem
        ]
        return ranking[0][0], ranking[0][1], ranking, ranking[0][2]

    def avaliar_loocv(self) -> tuple[float, int, int, np.ndarray, list[tuple[str, int, float]]]:
        """Validação cruzada leave-one-out instantânea usando a matriz DTW em cache."""
        m = len(self.y)
        n_cls = len(self.labels)
        cm = np.zeros((n_cls, n_cls), dtype=int)
        if m < 2 or n_cls < 2:
            return 0.0, 0, m, cm, []

        K = np.exp(-self.gamma * (self.D ** 2))
        Y_oh = np.eye(n_cls, dtype=float)[self.y]
        counts = np.bincount(self.y, minlength=n_cls).astype(float)

        acertos = 0
        outliers: list[tuple[str, int, float]] = []
        for i in range(m):
            c_true = int(self.y[i])
            mask = np.arange(m) != i
            cnt_tr = counts.copy()
            cnt_tr[c_true] -= 1.0
            if cnt_tr[c_true] <= 0:
                continue

            sw = 1.0 / np.maximum(cnt_tr[self.y[mask]], 1.0)
            W = np.diag(sw)
            A = K[np.ix_(mask, mask)] @ W + KRR_REG * np.eye(m - 1, dtype=float)
            alpha = np.linalg.solve(A, Y_oh[mask])
            pred = int(np.argmax(K[i, mask] @ (W @ alpha)))
            cm[c_true, pred] += 1
            if pred == c_true:
                acertos += 1
            else:
                # Distância mínima dentro da própria classe (indica se o exemplo é outlier)
                same = np.where((self.y == c_true) & mask)[0]
                d_self = float(np.min(self.D[i, same])) if len(same) > 0 else 9.9
                idx_na_classe = int(np.sum(self.y[:i] == c_true))
                outliers.append((self.labels[c_true], idx_na_classe, d_self))

        outliers.sort(key=lambda x: -x[2])
        total_eval = int(np.sum(cm))
        acc = (100.0 * acertos / total_eval) if total_eval > 0 else 0.0
        return acc, acertos, total_eval, cm, outliers


def classificar_assinatura(
    assinatura: np.ndarray,
    templates: dict[str, list[np.ndarray]],
) -> tuple[str, float, list[tuple[str, float, float]], None, float]:
    """Wrapper utilitário compatível para uso avulso em testes."""
    modelo = ModeloDTWKRR()
    modelo.ajustar(templates)
    letra, conf, ranking, dist = modelo.classificar(assinatura)
    return letra, conf, ranking, None, dist


def carregar_templates(caminho: str = ARQUIVO_TEMPLATES) -> dict[str, list[np.ndarray]]:
    if not os.path.exists(caminho):
        return {}
    try:
        with open(caminho, "r", encoding="utf-8") as f:
            bruto = json.load(f)
        out: dict[str, list[np.ndarray]] = {}
        for letra, lista in bruto.items():
            seqs = [np.asarray(seq, dtype=float) for seq in lista]
            seqs = [s for s in seqs if s.shape == (N_PONTOS, 6)]
            if seqs:
                out[letra] = seqs
        return out
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"Aviso: não foi possível ler {caminho}: {e}")
        return {}


def salvar_templates(templates: dict[str, list[np.ndarray]], caminho: str = ARQUIVO_TEMPLATES) -> None:
    serializavel = {
        letra: [np.round(seq, 5).tolist() for seq in lista]
        for letra, lista in sorted(templates.items())
        if lista
    }
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(serializavel, f)


def resumo_base(templates: dict[str, list[np.ndarray]]) -> str:
    if not templates:
        return "Base vazia — aperte TAB para treinar letras!"
    itens = [f"{k}({len(v)})" for k, v in sorted(templates.items()) if v]
    return "Base: " + "  ".join(itens)


def imprimir_relatorio_loocv(modelo: ModeloDTWKRR) -> str:
    if len(modelo.labels) < 2:
        return ""
    acc, hits, total, cm, outliers = modelo.avaliar_loocv()
    print(f"\n=== Validação Cruzada (LOOCV) do Modelo DTW-KRR: {hits}/{total} ({acc:.1f}%) ===")
    print("Matriz de confusão (linhas=real, colunas=previsto):", modelo.labels)
    for i, lbl in enumerate(modelo.labels):
        row_sum = int(np.sum(cm[i]))
        row_acc = (100.0 * cm[i, i] / row_sum) if row_sum > 0 else 0.0
        print(f"  {lbl} ({row_acc:5.1f}%): {cm[i].tolist()}")
    if outliers:
        top_out = ", ".join(f"{l}#{idx}(d={d:.2f})" for l, idx, d in outliers[:5])
        print(f"Exemplos mais difíceis/ruidosos: {top_out}")
    print()
    return f"LOOCV: {acc:.1f}% ({hits}/{total})"


def main() -> None:
    ser = serial.Serial(PORTA, BAUD, timeout=0.1)
    csv_file = None
    csv_writer = None

    try:
        g0, bias_g = calibrar_sensor(ser, TEMPO_CALIBRACAO)
        templates = carregar_templates(ARQUIVO_TEMPLATES)
        modelo = ModeloDTWKRR()
        info_loocv = ""
        if templates:
            print(f"Templates carregados de {ARQUIVO_TEMPLATES} | {resumo_base(templates)}")
            modelo.ajustar(templates)
            info_loocv = imprimir_relatorio_loocv(modelo)
        else:
            print("Nenhum template salvo ainda. Iniciando em MODO TREINO (aperte A-Z e depois ESPAÇO).")

        dados = {
            k: deque([0.0] * JANELA, maxlen=JANELA)
            for k in ("ax", "ay", "az", "gx", "gy", "gz")
        }
        # ~0.4s a 400 Hz; usa a 1ª metade do buffer para evitar o movimento da mão indo ao Espaço
        recentes_gyr: deque[list[float]] = deque(maxlen=160)

        if SALVAR_CSV:
            nome_arquivo = f"escrita_{int(time.time())}.csv"
            csv_file = open(nome_arquivo, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["tempo_s", "ax", "ay", "az", "gx", "gy", "gz"])
            print(f"Gravando CSV em {nome_arquivo}...")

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
            "historico_treino": [],
            "info_loocv": info_loocv,
        }

        plt.ion()
        fig = plt.figure(figsize=(13.5, 7.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.35)
        ax_acc = fig.add_subplot(gs[0, 0])
        ax_gyr = fig.add_subplot(gs[1, 0], sharex=ax_acc)
        ax_res = fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[1, 1])

        fig.canvas.manager.set_window_title("Caneta IMU - Reconhecimento de Letras (DTW-KRR)")

        linhas_acc = {k: ax_acc.plot(dados[k], label=k, lw=1.4)[0] for k in ("ax", "ay", "az")}
        ax_acc.set_title("Acelerômetro ao vivo (g)")
        ax_acc.set_ylim(-2.5, 2.5)
        ax_acc.grid(True, alpha=0.3)
        ax_acc.legend(loc="upper right")

        linhas_gyr = {k: ax_gyr.plot(dados[k], label=k, lw=1.4)[0] for k in ("gx", "gy", "gz")}
        ax_gyr.set_title("Giroscópio ao vivo sem bias (dps)")
        ax_gyr.set_ylim(-250, 250)
        ax_gyr.set_xlabel("Amostras recentes")
        ax_gyr.grid(True, alpha=0.3)
        ax_gyr.legend(loc="upper right")

        ax_res.set_xlim(0, 1)
        ax_res.set_ylim(0, 1)
        ax_res.axis("off")
        txt_modo = ax_res.text(
            0.5, 0.92, "", ha="center", va="top", fontsize=10.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#e8f0fe", edgecolor="#1a73e8"),
        )
        txt_letra = ax_res.text(
            0.5, 0.50, "—", ha="center", va="center", fontsize=84, fontweight="bold", color="#202124",
        )
        txt_detalhe = ax_res.text(
            0.5, 0.16, "", ha="center", va="center", fontsize=9.8, color="#3c4043",
        )
        txt_base = ax_res.text(
            0.5, 0.03, "", ha="center", va="bottom", fontsize=8.5, color="#5f6368",
        )

        def atualizar_painel_modo(letra_grande: str | None = None, cor: str = "#202124", detalhe: str | None = None) -> None:
            if estado["gravando"]:
                if estado["modo"] == "treino":
                    label_modo = f"● GRAVANDO EXEMPLO DA LETRA '{estado['letra_treino']}' (ESPAÇO para parar)"
                else:
                    label_modo = "● GRAVANDO LETRA... (ESPAÇO para reconhecer)"
                txt_modo.set_text(label_modo)
                txt_modo.set_bbox(dict(boxstyle="round,pad=0.35", facecolor="#fce8e6", edgecolor="#d93025"))
                ax_acc.set_title("Acelerômetro ao vivo (g)  [● GRAVANDO]", color="#c5221f", fontweight="bold")
            else:
                ax_acc.set_title("Acelerômetro ao vivo (g)", color="#202124", fontweight="normal")
                if estado["modo"] == "treino":
                    qtd = len(templates.get(estado["letra_treino"], []))
                    txt_modo.set_text(
                        f"MODO TREINO — Letra: [ {estado['letra_treino']} ] ({qtd} ex.) | A-Z muda | DEL limpa letra | TAB: reconhecer"
                    )
                    txt_modo.set_bbox(dict(boxstyle="round,pad=0.35", facecolor="#fef7e0", edgecolor="#f9ab00"))
                else:
                    txt_modo.set_text("MODO RECONHECER | ESPAÇO: gravar | TAB: treinar | F2: calibrar | F3: testar base")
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
                ax_bar.text(0.5, 0.5, "Treine letras com TAB (ideal: 8-12 ex. por letra)\ne aperte ESPAÇO para reconhecer",
                            ha="center", va="center", color="#5f6368", transform=ax_bar.transAxes)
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
            nomes = ("ax", "ay", "az", "gx", "gy", "gz")
            for idx, nome in enumerate(nomes):
                ax_bar.plot(assinatura[:, idx], label=nome, lw=1.3)
            ax_bar.set_title(f"Assinatura normalizada salva: '{letra}' (#{qtd})")
            ax_bar.set_xlabel("Tempo normalizado (0 -> fim da letra)")
            ax_bar.grid(True, alpha=0.3)
            ax_bar.legend(loc="upper right", ncol=3, fontsize=8)

        def reajustar_modelo() -> None:
            modelo.ajustar(templates)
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
                    # Usa a 1ª metade do buffer recente (antes do gesto da mão indo ao Espaço)
                    if len(recentes_gyr) >= 40:
                        g_arr_rec = np.asarray(list(recentes_gyr)[: len(recentes_gyr) // 2], dtype=float)
                        if float(np.max(np.std(g_arr_rec, axis=0))) < 10.0:
                            estado["bias_g_local"] = np.mean(g_arr_rec, axis=0)
                        else:
                            estado["bias_g_local"] = estado["bias_g"].copy()
                    else:
                        estado["bias_g_local"] = estado["bias_g"].copy()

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
                    estado["gravando"] = False
                    n_pts = len(estado["seg_t"])
                    if n_pts < 12:
                        atualizar_painel_modo(
                            letra_grande="!",
                            cor="#f9ab00",
                            detalhe=f"Muito curto ({n_pts} amostras). Tente novamente.",
                        )
                        print(f"<< Captura muito curta ({n_pts} amostras).")
                        return

                    t_arr = np.asarray(estado["seg_t"], dtype=float)
                    a_arr = np.asarray(estado["seg_a"], dtype=float)
                    g_arr = np.asarray(estado["seg_g"], dtype=float)
                    dur = float(t_arr[-1] - t_arr[0])

                    assinatura = preprocessar_assinatura(
                        t_arr, a_arr, g_arr, estado["bias_g_local"], N_PONTOS
                    )

                    if estado["modo"] == "treino":
                        letra = estado["letra_treino"]
                        templates.setdefault(letra, []).append(assinatura)
                        estado["historico_treino"].append(letra)
                        salvar_templates(templates, ARQUIVO_TEMPLATES)
                        reajustar_modelo()
                        qtd = len(templates[letra])
                        atualizar_painel_modo(
                            letra_grande=letra,
                            cor="#1a73e8",
                            detalhe=f"Exemplo #{qtd} salvo ({n_pts} pts, {dur:.2f}s) | BACKSPACE desfaz",
                        )
                        desenhar_assinatura_salva(assinatura, letra, qtd)
                        print(f"<< Salvo template '{letra}' (#{qtd}) | {n_pts} amostras, {dur:.2f}s | {estado['info_loocv']}")
                    else:
                        if not modelo.labels:
                            atualizar_painel_modo(
                                letra_grande="?",
                                cor="#5f6368",
                                detalhe="Nenhum template salvo! Aperte TAB para entrar no modo TREINO.",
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
                            detalhe=f"Confiança: {conf:.1f}% | Dist. DTW: {dist:.2f} | {dur:.2f}s ({n_pts} pts)",
                        )
                        desenhar_ranking(ranking)
                        top_str = " | ".join(f"{l}:{p:.0f}%(d={d:.2f})" for l, p, d in ranking[:4])
                        print(f"<< Reconhecido: {exibir} ({conf:.1f}%) | {top_str}")

            elif tecla == "tab":
                estado["gravando"] = False
                estado["modo"] = "treino" if estado["modo"] == "reconhecer" else "reconhecer"
                if estado["modo"] == "treino":
                    atualizar_painel_modo(
                        letra_grande=estado["letra_treino"],
                        cor="#1a73e8",
                        detalhe="Digite A-Z para trocar a letra e ESPAÇO para gravar exemplos.",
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
                estado["gravando"] = False
                atualizar_painel_modo(letra_grande="—", cor="#202124", detalhe="Gravação cancelada.")
                print("Gravação cancelada.")

            elif tecla == "backspace":
                if estado["historico_treino"]:
                    ultima = estado["historico_treino"].pop()
                    if ultima in templates and templates[ultima]:
                        templates[ultima].pop()
                        if not templates[ultima]:
                            del templates[ultima]
                        salvar_templates(templates, ARQUIVO_TEMPLATES)
                        reajustar_modelo()
                        atualizar_painel_modo(detalhe=f"Último exemplo de '{ultima}' removido.")
                        print(f"Desfeito último exemplo de '{ultima}'. {resumo_base(templates)}")
                else:
                    print("Nada para desfazer nesta sessão.")

            elif tecla == "delete" and estado["modo"] == "treino" and not estado["gravando"]:
                letra = estado["letra_treino"]
                if letra in templates:
                    del templates[letra]
                    salvar_templates(templates, ARQUIVO_TEMPLATES)
                    reajustar_modelo()
                    atualizar_painel_modo(
                        letra_grande=letra,
                        cor="#e37400",
                        detalhe=f"Todos os exemplos de '{letra}' foram apagados. Grave novamente com ESPAÇO.",
                    )
                    print(f"Exemplos de '{letra}' apagados. {resumo_base(templates)}")

            elif tecla == "f2":
                estado["gravando"] = False
                estado["recalibrar"] = True

            elif tecla == "f3":
                estado["info_loocv"] = imprimir_relatorio_loocv(modelo)
                atualizar_painel_modo(detalhe=f"Relatório impresso no terminal | {estado['info_loocv']}")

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
                detalhe="Aperte ESPAÇO, escreva a letra e aperte ESPAÇO novamente.",
            )
        desenhar_ranking([])

        print("\nControles (clique dentro da janela do gráfico):")
        print("  ESPAÇO    -> iniciar / finalizar gravação de uma letra")
        print("  TAB       -> alternar entre MODO TREINO e MODO RECONHECER")
        print("  A-Z / 0-9 -> (no MODO TREINO) selecionar qual letra gravar")
        print("  BACKSPACE -> desfazer último exemplo gravado")
        print("  DELETE    -> (no MODO TREINO) apagar todos os exemplos da letra selecionada")
        print("  F2        -> recalibrar caneta parada")
        print("  F3        -> rodar validação cruzada (LOOCV) e matriz de confusão")
        print("  ESC       -> cancelar gravação atual\n")

        t0 = time.perf_counter()
        ultimo_plot = 0.0
        intervalo_plot = 1.0 / FPS_PLOT

        while plt.fignum_exists(fig.number):
            if estado["recalibrar"]:
                estado["recalibrar"] = False
                estado["g0"], estado["bias_g"] = calibrar_sensor(ser, TEMPO_CALIBRACAO)
                atualizar_painel_modo(detalhe="Sensor recalibrado.")

            novos_dados = False
            while ser.in_waiting:
                linha = ser.readline().decode("utf-8", errors="ignore").strip()
                amostra = ler_amostra(linha)
                if amostra is None:
                    continue

                t_now = time.perf_counter()
                novos_dados = True

                a_vec = [amostra["ax"], amostra["ay"], amostra["az"]]
                g_vec = [amostra["gx"], amostra["gy"], amostra["gz"]]
                recentes_gyr.append(g_vec)

                dados["ax"].append(amostra["ax"])
                dados["ay"].append(amostra["ay"])
                dados["az"].append(amostra["az"])
                dados["gx"].append(amostra["gx"] - float(estado["bias_g"][0]))
                dados["gy"].append(amostra["gy"] - float(estado["bias_g"][1]))
                dados["gz"].append(amostra["gz"] - float(estado["bias_g"][2]))

                if estado["gravando"]:
                    estado["seg_t"].append(t_now)
                    estado["seg_a"].append(a_vec)
                    estado["seg_g"].append(g_vec)

                if csv_writer:
                    csv_writer.writerow([
                        round(t_now - t0, 4),
                        amostra["ax"], amostra["ay"], amostra["az"],
                        amostra["gx"], amostra["gy"], amostra["gz"],
                    ])

            agora = time.perf_counter()
            if agora - ultimo_plot >= intervalo_plot:
                if novos_dados:
                    for chave, linha_plot in linhas_acc.items():
                        linha_plot.set_ydata(dados[chave])
                    for chave, linha_plot in linhas_gyr.items():
                        linha_plot.set_ydata(dados[chave])
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                ultimo_plot = agora
            else:
                time.sleep(0.002)

    except KeyboardInterrupt:
        pass
    finally:
        if csv_file:
            csv_file.close()
        if ser.is_open:
            ser.close()
        plt.close("all")


if __name__ == "__main__":
    main()
#teste