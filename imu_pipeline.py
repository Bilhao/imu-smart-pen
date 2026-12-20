# Funções de aquisição serial, pré-processamento World-6D e classificador DTW-KRR.

from __future__ import annotations

import csv
import glob
import hashlib
import os
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import butter, filtfilt

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


# Caminhos padrão relativos à pasta Projeto/
PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS_BRUTOS = os.path.join(PASTA_PROJETO, "dados", "brutos")
PASTA_MODELOS = os.path.join(PASTA_PROJETO, "modelos")
PASTA_RESULTADOS = os.path.join(PASTA_PROJETO, "resultados")
VERSAO_CACHE = "world6d_v2"
VERSAO_CACHE_DTW = "world6d_sep_v3"

# Parâmetros de sinal e classificação
FS_UNIFORME = 200.0             # Grade uniforme (Hz) antes da filtragem Butterworth
CORTE_LP_HZ = 18.0              # Passa-baixa Butterworth fase zero (escrita humana < 15 Hz)
N_PONTOS = 48                   # Pontos reamostrados por letra
BANDA_DTW = 18                  # Banda Sakoe-Chiba
KRR_REG = 0.03
LIMIAR_CONFIANCA_DIST = 1.15

# Pesos separados no Multi-Kernel DTW (D_gyr, D_dgyr e D_acc independentes)
PESO_K_GYR = 0.85               # Velocidade angular (sinal principal de corpo rígido)
PESO_K_DGYR = 1.05              # Aceleração angular dω/du (realça cantos e inversões)
PESO_K_ACC = 0.12               # Aceleração linear (peso leve: evita ruído de atrito/pressão)
RAMPA_FIM_TRACO = 1.15          # Rampa 0.85 -> 1.15 valoriza o fim do traço
PESO_ALINHAMENTO_DIRETO = 0.08  # 92% DTW + 8% alinhamento direto
AUG_ANGULOS_GRAUS = (-12.0, -6.0, 6.0, 12.0)

# Protocolo binário 400 Hz (FastBMI270): <HI6h = 18 bytes
_PKT_HEADER = b"\x55\xaa"
_PKT_STRUCT = struct.Struct("<HI6h")
_PKT_SIZE = _PKT_STRUCT.size
_ACC_SCALE = 4.0 / 32768.0
_GYR_SCALE = 2000.0 / 32768.0


def listar_usuarios_brutos(pasta_brutos: str = PASTA_DADOS_BRUTOS) -> list[str]:
    """Lista subpastas de utilizadores em `dados/brutos/` (ex.: ['goncalo', 'rafael'])."""
    if not os.path.isdir(pasta_brutos):
        return []
    return sorted(
        e.name for e in os.scandir(pasta_brutos)
        if e.is_dir() and not e.name.startswith(".") and e.name.lower() != "letras"
    )


def resolver_caminhos_usuario(
    usuario: str | None = None,
    pasta_brutos: str = PASTA_DADOS_BRUTOS,
) -> tuple[str, list[str], str, str, str]:
    """
    Retorna `(nome, pastas_leitura, pasta_escrita, cache_assinaturas, cache_dtw)`
    para um utilizador específico ou para `'todos'` (somente leitura).
    """
    if usuario is None or usuario.strip().lower() in ("", "todos", "all"):
        pastas_leitura = []
        for u in listar_usuarios_brutos(pasta_brutos):
            p_letras = os.path.join(pasta_brutos, u, "letras")
            pastas_leitura.append(p_letras if os.path.isdir(p_letras) else os.path.join(pasta_brutos, u))
        return (
            "todos",
            pastas_leitura,
            "",
            os.path.join(PASTA_MODELOS, "cache_assinaturas_todos_world6d.npz"),
            os.path.join(PASTA_MODELOS, "cache_dtw_todos_world6d.npz"),
        )

    u_norm = "".join(c for c in usuario.strip().lower() if c.isalnum() or c in ("-", "_"))
    if not u_norm:
        raise ValueError(f"Nome de usuário inválido: {usuario!r}")

    pasta_u = os.path.join(pasta_brutos, u_norm)
    pasta_letras = os.path.join(pasta_u, "letras")
    pastas_leitura = [pasta_letras] + ([pasta_u] if os.path.isdir(pasta_u) else [])
    return (
        u_norm,
        pastas_leitura,
        pasta_letras,
        os.path.join(PASTA_MODELOS, f"cache_assinaturas_{u_norm}_world6d.npz"),
        os.path.join(PASTA_MODELOS, f"cache_dtw_{u_norm}_world6d.npz"),
    )


def estimar_bias_local(recentes_gyr: deque[list[float]], bias_padrao: np.ndarray) -> np.ndarray:
    """Atualiza o bias do giroscópio se a caneta estava parada antes do início da letra."""
    if len(recentes_gyr) >= 40:
        g_rec = np.asarray(list(recentes_gyr)[: len(recentes_gyr) // 2], dtype=float)
        if float(np.max(np.std(g_rec, axis=0))) < 10.0:
            return np.mean(g_rec, axis=0)
    return bias_padrao.copy()


def desativar_atalhos_matplotlib(mpl) -> None:
    """Libera teclas A-Z no Matplotlib para seleção de letras no modo treino."""
    for k in list(mpl.rcParams.keys()):
        if k.startswith("keymap."):
            mpl.rcParams[k] = []


# Aquisição serial em thread separada (pacote binário 18 bytes)

@dataclass
class AmostraIMU:
    t_s: float
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float


def detectar_porta_arduino() -> str:
    portas = list(list_ports.comports())
    if not portas:
        raise RuntimeError("Nenhuma porta serial encontrada. Ligue o Arduino ao PC.")
    for p in portas:
        desc = (p.description or "").lower()
        if p.vid == 0x2341 or "arduino" in desc or "usb serial" in desc:
            return p.device
    return portas[0].device


class LeitorSerialIMU:
    def __init__(self, porta: str | None = None, baud: int = 115200, max_buffer: int = 4000) -> None:
        if serial is None:
            raise RuntimeError("pyserial não instalado.")
        self.porta = porta or detectar_porta_arduino()
        self._ser = serial.Serial(self.porta, baud, timeout=0.05)
        self._lock = threading.Lock()
        self._fila: deque[AmostraIMU] = deque(maxlen=max_buffer)
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._loop_leitura, daemon=True)

        self._t_acum_us: int = 0
        self._ultimo_ts_us: int | None = None
        self._amostras_total: int = 0
        self._ts_recentes: deque[float] = deque(maxlen=250)
        self._callback: Callable[[AmostraIMU], None] | None = None

    def iniciar(self) -> None:
        self._thread.start()

    def fechar(self) -> None:
        self._stop_evt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._ser.is_open:
            self._ser.close()

    def definir_callback(self, cb: Callable[[AmostraIMU], None] | None) -> None:
        with self._lock:
            self._callback = cb

    def limpar_buffers(self) -> None:
        with self._lock:
            self._fila.clear()
            self._ts_recentes.clear()

    def drenar(self) -> list[AmostraIMU]:
        with self._lock:
            out = list(self._fila)
            self._fila.clear()
            return out

    @property
    def taxa_hz_estimada(self) -> float:
        with self._lock:
            if len(self._ts_recentes) < 10:
                return 0.0
            dt = self._ts_recentes[-1] - self._ts_recentes[0]
            return (len(self._ts_recentes) - 1) / dt if dt > 1e-4 else 0.0

    def aguardar_primeira_amostra(self, timeout: float = 8.0) -> bool:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self._lock:
                if self._amostras_total > 0:
                    return True
            time.sleep(0.01)
        return False

    def calibrar(self, duracao: float = 1.5) -> tuple[np.ndarray, np.ndarray, float]:
        """Estima gravidade média (g), bias do giroscópio (dps) e taxa real (Hz) parado."""
        self.aguardar_primeira_amostra()
        self.limpar_buffers()
        t_cal, acc_cal, gyr_cal = [], [], []
        t_ini = time.perf_counter()
        while time.perf_counter() - t_ini < duracao:
            for am in self.drenar():
                t_cal.append(am.t_s)
                acc_cal.append([am.ax, am.ay, am.az])
                gyr_cal.append([am.gx, am.gy, am.gz])
            time.sleep(0.005)

        if len(acc_cal) < 10:
            return np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.0
        dur_real = max(t_cal[-1] - t_cal[0], 1e-3)
        return np.mean(acc_cal, axis=0), np.mean(gyr_cal, axis=0), (len(t_cal) - 1) / dur_real

    def _emitir_amostra(self, ts_us: int, ax: float, ay: float, az: float, gx: float, gy: float, gz: float) -> None:
        if self._ultimo_ts_us is None:
            self._ultimo_ts_us = ts_us
            self._t_acum_us = 0
        else:
            delta = (ts_us - self._ultimo_ts_us) & 0xFFFFFFFF
            if delta > 5_000_000:
                delta = 2500
            self._t_acum_us += delta
            self._ultimo_ts_us = ts_us

        t_s = self._t_acum_us * 1e-6
        amostra = AmostraIMU(t_s, ax, ay, az, gx, gy, gz)
        with self._lock:
            self._amostras_total += 1
            self._ts_recentes.append(t_s)
            self._fila.append(amostra)
            cb = self._callback
        if cb is not None:
            cb(amostra)

    def _loop_leitura(self) -> None:
        buf = bytearray()
        sincronizado = False
        while not self._stop_evt.is_set():
            try:
                chunk = self._ser.read(max(1, min(self._ser.in_waiting, 4096)))
                if not chunk:
                    continue
                buf.extend(chunk)

                while True:
                    if not sincronizado:
                        pos = buf.find(_PKT_HEADER)
                        if pos < 0:
                            del buf[:-1]
                            break
                        if len(buf) < pos + _PKT_SIZE + 2:
                            if pos > 0:
                                del buf[:pos]
                            break
                        if buf[pos + _PKT_SIZE : pos + _PKT_SIZE + 2] == _PKT_HEADER:
                            if pos > 0:
                                del buf[:pos]
                            sincronizado = True
                        else:
                            del buf[: pos + 1]
                            continue

                    if len(buf) < _PKT_SIZE:
                        break
                    if buf[:2] != _PKT_HEADER:
                        sincronizado = False
                        continue

                    _, ts_us, ax_r, ay_r, az_r, gx_r, gy_r, gz_r = _PKT_STRUCT.unpack_from(buf, 0)
                    del buf[:_PKT_SIZE]
                    self._emitir_amostra(
                        ts_us,
                        ax_r * _ACC_SCALE, ay_r * _ACC_SCALE, az_r * _ACC_SCALE,
                        gx_r * _GYR_SCALE, gy_r * _GYR_SCALE, gz_r * _GYR_SCALE,
                    )
            except Exception:
                if self._stop_evt.is_set():
                    break
                time.sleep(0.01)


# Fusão sensorial (Mahony) e pré-processamento World-6D

def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _quat_rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    u = np.array([x, y, z], dtype=float)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat_alinhar_gravidade(g_vec: np.ndarray) -> np.ndarray:
    norma = float(np.linalg.norm(g_vec))
    if norma < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    v = g_vec / norma
    alvo = np.array([0.0, 0.0, 1.0], dtype=float)
    dot = float(np.clip(np.dot(v, alvo), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    eixo = np.cross(v, alvo)
    q = np.array([1.0 + dot, eixo[0], eixo[1], eixo[2]], dtype=float)
    return q / float(np.linalg.norm(q))


def estimar_sinais_mundo(
    t: np.ndarray,
    a: np.ndarray,
    g_dps: np.ndarray,
    kp_acc: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Filtro complementar Mahony: projeta aceleração linear e giroscópio no referencial da gravidade."""
    n = len(t)
    g_init = np.mean(a[: max(3, min(15, n // 6))], axis=0)
    g_mag = float(np.linalg.norm(g_init))
    if g_mag < 0.3 or g_mag > 2.5:
        g_mag, g_init = 1.0, np.array([0.0, 0.0, 1.0])

    q = _quat_alinhar_gravidade(g_init)
    g_rad = np.deg2rad(g_dps)
    a_lin_w = np.empty((n, 3), dtype=float)
    g_w = np.empty((n, 3), dtype=float)
    g_ref_w = np.array([0.0, 0.0, g_mag], dtype=float)
    e_z = np.array([0.0, 0.0, 1.0], dtype=float)

    for i in range(n):
        if i > 0:
            dt = float(np.clip(t[i] - t[i - 1], 1e-4, 0.05))
            omega = g_rad[i].copy()
            a_norm = float(np.linalg.norm(a[i]))
            if abs(a_norm - g_mag) < 0.25 * g_mag and a_norm > 1e-6:
                g_est_body = _quat_rot_vec(np.array([q[0], -q[1], -q[2], -q[3]]), e_z)
                omega = omega + kp_acc * np.cross(a[i] / a_norm, g_est_body)

            q = q + 0.5 * _quat_mul(q, np.array([0.0, omega[0], omega[1], omega[2]])) * dt
            q_n = float(np.linalg.norm(q))
            if q_n > 1e-9:
                q /= q_n

        a_lin_w[i] = _quat_rot_vec(q, a[i]) - g_ref_w
        g_w[i] = _quat_rot_vec(q, g_dps[i])

    return a_lin_w, g_w


def filtrar_butter_lp(x: np.ndarray, fs: float, corte_hz: float = CORTE_LP_HZ, ordem: int = 3) -> np.ndarray:
    """Filtro Butterworth passa-baixa de fase zero (`filtfilt`)."""
    nyq = 0.5 * fs
    if len(x) < 16 or nyq <= corte_hz * 1.1:
        return x.copy()
    b, a = butter(ordem, float(np.clip(corte_hz / nyq, 0.02, 0.90)), btype="low")
    if len(x) <= 3 * max(len(a), len(b)):
        return x.copy()
    return filtfilt(b, a, x, axis=0)


def reamostrar_uniforme(
    t: np.ndarray, a: np.ndarray, g: np.ndarray, fs_alvo: float = FS_UNIFORME
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Reamostra (a, g) numa grade temporal uniforme com timestamps estritamente crescentes."""
    n = len(t)
    if n < 4:
        return t, a, g, fs_alvo

    dur = float(t[-1] - t[0])
    dt = np.diff(t)
    if dur > 0.05 and np.all(dt >= 0) and float(np.mean(dt > 1e-5)) > 0.5:
        keep = np.concatenate([[True], dt > 1e-6])
        t_clean = t[keep] - t[keep][0]
        a, g = a[keep], g[keep]
        if len(t_clean) < 4:
            t_clean = np.linspace(0.0, max(dur, 0.1), len(t_clean))
    else:
        t_clean = np.linspace(0.0, max(dur, (n - 1) / fs_alvo), n)

    dur_c = float(t_clean[-1] - t_clean[0])
    n_u = int(np.clip(round(dur_c * fs_alvo) + 1, 24, 4000))
    t_u = np.linspace(0.0, dur_c, n_u)
    a_u = np.column_stack([np.interp(t_u, t_clean, a[:, c]) for c in range(3)])
    g_u = np.column_stack([np.interp(t_u, t_clean, g[:, c]) for c in range(3)])
    return t_u, a_u, g_u, (n_u - 1) / max(dur_c, 1e-6)


def recortar_movimento(t: np.ndarray, a_lin: np.ndarray, g_corr: np.ndarray) -> tuple[int, int]:
    """Recorta silêncio morto no início e fim do traço pela envoltória de energia."""
    n = len(a_lin)
    if n < 16:
        return 0, n
    dur = float(t[-1] - t[0])
    fs = (n - 1) / dur if dur > 1e-3 else FS_UNIFORME

    e_acc = np.linalg.norm(a_lin, axis=1)
    e_gyr = np.linalg.norm(g_corr, axis=1)
    energia = 0.25 * (e_acc / (np.percentile(e_acc, 95) + 1e-6)) + 0.75 * (e_gyr / (np.percentile(e_gyr, 95) + 1e-6))

    k_env = max(5, min(n, int(round(0.08 * fs))))
    energia_s = np.convolve(energia, np.ones(k_env) / k_env, mode="same")
    pico = float(np.max(energia_s))
    if pico < 1e-6:
        return 0, n

    ativos = np.where(energia_s >= 0.14 * pico)[0]
    if len(ativos) < 6:
        return 0, n
    margem = max(3, int(round(0.04 * fs)))
    ini, fim = max(0, int(ativos[0]) - margem), min(n, int(ativos[-1]) + margem + 1)
    return (ini, fim) if fim - ini >= 10 else (0, n)


def preprocessar_bruto(
    amostras_t: np.ndarray,
    amostras_a: np.ndarray,
    amostras_g: np.ndarray,
    bias_g_local: np.ndarray | None = None,
    n_pontos: int = N_PONTOS,
) -> np.ndarray:
    """Converte segmento bruto (t, a, g) em assinatura World-6D normalizada de shape (n_pontos, 6)."""
    t = np.asarray(amostras_t, dtype=float)
    a = np.asarray(amostras_a, dtype=float)
    g = np.asarray(amostras_g, dtype=float)
    if bias_g_local is not None:
        g = g - np.asarray(bias_g_local, dtype=float)[None, :]

    t_u, a_u, g_u, fs_u = reamostrar_uniforme(t, a, g, fs_alvo=FS_UNIFORME)
    a_filt = filtrar_butter_lp(a_u, fs_u)
    g_filt = filtrar_butter_lp(g_u, fs_u)
    a_lin_w, g_w = estimar_sinais_mundo(t_u, a_filt, g_filt)

    ini, fim = recortar_movimento(t_u, a_lin_w, g_w)
    t_c, a_c, g_c = t_u[ini:fim], a_lin_w[ini:fim], g_w[ini:fim]
    a_c = a_c - np.mean(a_c, axis=0, keepdims=True)

    dur = float(t_c[-1] - t_c[0])
    t_norm = (t_c - t_c[0]) / dur if dur > 1e-6 else np.linspace(0.0, 1.0, len(t_c))
    t_alvo = np.linspace(0.0, 1.0, n_pontos)

    a_res = np.column_stack([np.interp(t_alvo, t_norm, a_c[:, c]) for c in range(3)])
    g_res = np.column_stack([np.interp(t_alvo, t_norm, g_c[:, c]) for c in range(3)])

    a_norm = a_res / (float(np.sqrt(np.mean(np.sum(a_res ** 2, axis=1)))) + 1e-6)
    g_norm = g_res / (float(np.sqrt(np.mean(np.sum(g_res ** 2, axis=1)))) + 1e-6)
    return np.hstack([a_norm, g_norm])


def gerar_augmentations_assinatura(
    assinatura: np.ndarray, angulos_graus: tuple[float, ...] = AUG_ANGULOS_GRAUS
) -> list[np.ndarray]:
    """Rotações no plano horizontal (eixo Z) simulando pequenas variações de pegada/papel."""
    variacoes = []
    for deg in angulos_graus:
        rad = np.deg2rad(deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        variacoes.append(np.hstack([assinatura[:, 0:3] @ rz.T, assinatura[:, 3:6] @ rz.T]))
    return variacoes


def preparar_canais_dtw(assinatura: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Separa em acc, gyr e derivada do giroscópio com rampa temporal (0.85 -> 1.15)
    u = np.linspace(0.0, 1.0, len(assinatura))
    rampa = ((2.0 - RAMPA_FIM_TRACO) + 2.0 * (RAMPA_FIM_TRACO - 1.0) * u)[:, None]
    dg = np.gradient(assinatura[:, 3:6], axis=0)
    dg = dg / (float(np.sqrt(np.mean(np.sum(dg ** 2, axis=1)))) + 1e-6)
    return assinatura[:, 0:3] * rampa, assinatura[:, 3:6] * rampa, dg * rampa


# DTW vetorizado (antidiagonais + float32) e classificador DTW-KRR

_DIAG_PLAN_CACHE: dict[tuple[int, int, int], list[tuple[int, int, np.ndarray]]] = {}


def _obter_plano_antidiagonal(n: int, m: int, w: int) -> list[tuple[int, int, np.ndarray]]:
    chave = (n, m, w)
    plano = _DIAG_PLAN_CACHE.get(chave)
    if plano is None:
        plano = []
        for s in range(2, n + m + 1):
            i_min = max(1, s - m, (s - w + 1) // 2)
            i_max = min(n, s - 1, (s + w) // 2)
            if i_min <= i_max:
                ii = np.arange(i_min - 1, i_max, dtype=np.intp)
                plano.append((i_min, i_max + 1, ii * m + ((s - 2) - ii)))
        _DIAG_PLAN_CACHE[chave] = plano
    return plano


def dtw_lote(seq_ref: np.ndarray, seqs_arr: np.ndarray, banda: int = BANDA_DTW) -> np.ndarray:
    """Distância DTW multivariada em lote (BLAS float32 + frente de onda antidiagonal)."""
    b_size, m, _ = seqs_arr.shape
    n = len(seq_ref)
    if b_size == 0:
        return np.empty(0, dtype=float)

    ref32 = np.ascontiguousarray(seq_ref, dtype=np.float32)
    arr32 = np.ascontiguousarray(seqs_arr, dtype=np.float32)

    ref_sq = np.sum(ref32 * ref32, axis=1)[None, :, None]
    arr_sq = np.sum(arr32 * arr32, axis=2)[:, None, :]
    dots = np.matmul(arr32, ref32.T).transpose(0, 2, 1)
    custo_mat = np.sqrt(np.maximum(ref_sq + arr_sq - 2.0 * dots, 0.0))

    d_direta = np.mean(custo_mat[:, np.arange(n), np.arange(n)], axis=1).astype(float) if n == m else None
    custo_flat = custo_mat.reshape(b_size, n * m)

    plano = _obter_plano_antidiagonal(n, m, max(banda, abs(n - m)))
    inf = np.float32(1e18)
    prev2 = np.full((b_size, n + 2), inf, dtype=np.float32)
    prev1 = np.full((b_size, n + 2), inf, dtype=np.float32)
    curr = np.full((b_size, n + 2), inf, dtype=np.float32)
    prev2[:, 0] = np.float32(0.0)

    for idx_step, (a, b, flat_idx) in enumerate(plano):
        m_min = np.minimum(np.minimum(prev1[:, a - 1 : b - 1], prev1[:, a : b]), prev2[:, a - 1 : b - 1])
        curr[:, a : b] = np.take(custo_flat, flat_idx, axis=1) + m_min
        if idx_step == 0:
            prev2[:, 0] = inf
        prev2, prev1, curr = prev1, curr, prev2
        curr.fill(inf)

    d_dtw = (prev1[:, n] / float(max(n, m))).astype(float)
    if d_direta is not None:
        return (1.0 - PESO_ALINHAMENTO_DIRETO) * d_dtw + PESO_ALINHAMENTO_DIRETO * d_direta
    return d_dtw


class ClassificadorCaneta:
    # Multi-Kernel DTW-KRR com distâncias separadas: D_acc, D_gyr e D_dgyr

    def __init__(self, usar_augmentation: bool = True) -> None:
        self.usar_augmentation = usar_augmentation
        self.labels: list[str] = []
        self.seqs_acc: np.ndarray = np.empty((0, N_PONTOS, 3), dtype=float)
        self.seqs_gyr: np.ndarray = np.empty((0, N_PONTOS, 3), dtype=float)
        self.seqs_dgyr: np.ndarray = np.empty((0, N_PONTOS, 3), dtype=float)
        self.y: np.ndarray = np.empty(0, dtype=int)
        self.source_id: np.ndarray = np.empty(0, dtype=int)
        self.is_real: np.ndarray = np.empty(0, dtype=bool)
        self.D_acc: np.ndarray = np.empty((0, 0), dtype=float)
        self.D_gyr: np.ndarray = np.empty((0, 0), dtype=float)
        self.D_dgyr: np.ndarray = np.empty((0, 0), dtype=float)
        self.gamma_acc: float = 1.0
        self.gamma_gyr: float = 1.0
        self.gamma_dgyr: float = 1.0
        self.W_alpha: np.ndarray = np.empty((0, 0), dtype=float)
        self._prox_source_id: int = 0

    @staticmethod
    def _gamma_matriz(D: np.ndarray, peso: float) -> float:
        if peso <= 0.0:
            return 0.0
        positivos = D[D > 0]
        med = float(np.median(positivos)) if len(positivos) > 0 else 1.0
        return peso / (med ** 2 + 1e-8)

    def _montar_kernel(
        self,
        wg: float = PESO_K_GYR,
        wd: float = PESO_K_DGYR,
        wa: float = PESO_K_ACC,
    ) -> np.ndarray:
        gg = self._gamma_matriz(self.D_gyr, wg)
        gd = self._gamma_matriz(self.D_dgyr, wd)
        ga = self._gamma_matriz(self.D_acc, wa)
        expo = -(gg * (self.D_gyr ** 2) + gd * (self.D_dgyr ** 2) + ga * (self.D_acc ** 2))
        return np.exp(expo)

    def _resolver_pesos(self) -> None:
        m = len(self.y)
        if m == 0:
            self.W_alpha = np.empty((0, 0), dtype=float)
            return

        self.gamma_gyr = self._gamma_matriz(self.D_gyr, PESO_K_GYR)
        self.gamma_dgyr = self._gamma_matriz(self.D_dgyr, PESO_K_DGYR)
        self.gamma_acc = self._gamma_matriz(self.D_acc, PESO_K_ACC)

        if len(self.labels) >= 2:
            K = np.exp(-(
                self.gamma_gyr * (self.D_gyr ** 2)
                + self.gamma_dgyr * (self.D_dgyr ** 2)
                + self.gamma_acc * (self.D_acc ** 2)
            ))
            Y_oh = np.eye(len(self.labels), dtype=float)[self.y]
            counts = np.bincount(self.y, minlength=len(self.labels)).astype(float)
            sw = np.where(self.is_real, 1.0, 0.65) / np.maximum(counts[self.y], 1.0)
            A = K * sw[None, :] + KRR_REG * np.eye(m, dtype=float)
            self.W_alpha = sw[:, None] * np.linalg.solve(A, Y_oh)
        else:
            self.W_alpha = np.empty((0, 0), dtype=float)

    def _fingerprint_templates(self, templates: dict[str, list[np.ndarray]], aplicar_aug: bool | None = None) -> str:
        if aplicar_aug is None:
            total_reais = sum(len(v) for v in templates.values())
            aplicar_aug = self.usar_augmentation and total_reais < 400
        h = hashlib.sha256()
        cfg = (
            f"{VERSAO_CACHE_DTW}|aug={aplicar_aug}|rf={RAMPA_FIM_TRACO}"
            f"|eb={PESO_ALINHAMENTO_DIRETO}|b={BANDA_DTW}"
        )
        h.update(cfg.encode("utf-8"))
        for letra in sorted(k for k, v in templates.items() if v):
            seqs = templates[letra]
            h.update(f"|{letra}:{len(seqs)}:".encode("utf-8"))
            for s in seqs:
                h.update(np.ascontiguousarray(np.round(s, 3), dtype=np.float32).tobytes())
        return h.hexdigest()

    def salvar_cache(self, templates: dict[str, list[np.ndarray]], caminho_cache: str) -> None:
        if len(self.y) == 0 or not caminho_cache:
            return
        try:
            os.makedirs(os.path.dirname(caminho_cache), exist_ok=True)
            np.savez(
                caminho_cache,
                fingerprint=np.array(self._fingerprint_templates(templates)),
                labels=np.array(self.labels),
                seqs_acc=self.seqs_acc.astype(np.float32),
                seqs_gyr=self.seqs_gyr.astype(np.float32),
                seqs_dgyr=self.seqs_dgyr.astype(np.float32),
                y=self.y,
                source_id=self.source_id,
                is_real=self.is_real,
                D_acc=self.D_acc.astype(np.float32),
                D_gyr=self.D_gyr.astype(np.float32),
                D_dgyr=self.D_dgyr.astype(np.float32),
                prox_source_id=np.array(self._prox_source_id, dtype=int),
            )
        except OSError:
            pass

    @staticmethod
    def _matriz_dtw(seqs_arr: np.ndarray) -> np.ndarray:
        m = len(seqs_arr)
        D = np.zeros((m, m), dtype=float)
        if m < 2:
            return D
        if m < 150:
            for i in range(m - 1):
                dists = dtw_lote(seqs_arr[i], seqs_arr[i + 1 :])
                D[i, i + 1 :] = dists
                D[i + 1 :, i] = dists
            return D

        # NumPy liberta o GIL em matmul/sqrt/minimum/take: paraleliza linhas entre núcleos
        def _calc_linha(i: int) -> tuple[int, np.ndarray]:
            return i, dtw_lote(seqs_arr[i], seqs_arr[i + 1 :])

        n_workers = min(os.cpu_count() or 4, 8)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for i, dists in pool.map(_calc_linha, range(m - 1)):
                D[i, i + 1 :] = dists
                D[i + 1 :, i] = dists
        return D

    def ajustar(
        self,
        templates: dict[str, list[np.ndarray]],
        usar_cache: bool = True,
        caminho_cache: str = "",
    ) -> None:
        self.labels = sorted(k for k, v in templates.items() if v)
        if not self.labels:
            self.seqs_acc = np.empty((0, N_PONTOS, 3), dtype=float)
            self.seqs_gyr = np.empty((0, N_PONTOS, 3), dtype=float)
            self.seqs_dgyr = np.empty((0, N_PONTOS, 3), dtype=float)
            self.y = np.empty(0, dtype=int)
            self.source_id = np.empty(0, dtype=int)
            self.is_real = np.empty(0, dtype=bool)
            self.D_acc = self.D_gyr = self.D_dgyr = np.empty((0, 0), dtype=float)
            self.W_alpha = np.empty((0, 0), dtype=float)
            return

        total_reais = sum(len(templates[k]) for k in self.labels)
        aplicar_aug = self.usar_augmentation and total_reais < 400

        fp = self._fingerprint_templates(templates, aplicar_aug) if usar_cache and caminho_cache else ""
        if usar_cache and caminho_cache and os.path.exists(caminho_cache):
            try:
                with np.load(caminho_cache, allow_pickle=False) as z:
                    if str(z["fingerprint"].item()) == fp:
                        self.labels = [str(x) for x in z["labels"].tolist()]
                        self.seqs_acc = z["seqs_acc"].astype(float)
                        self.seqs_gyr = z["seqs_gyr"].astype(float)
                        self.seqs_dgyr = z["seqs_dgyr"].astype(float)
                        self.y = z["y"].astype(int)
                        self.source_id = z["source_id"].astype(int)
                        self.is_real = z["is_real"].astype(bool)
                        self.D_acc = z["D_acc"].astype(float)
                        self.D_gyr = z["D_gyr"].astype(float)
                        self.D_dgyr = z["D_dgyr"].astype(float)
                        self._prox_source_id = int(z["prox_source_id"])
                        self._resolver_pesos()
                        return
            except Exception:
                pass

        sa, sg, sd, y_list, src_list, real_list = [], [], [], [], [], []
        self._prox_source_id = 0
        for c_idx, letra in enumerate(self.labels):
            for seq in templates[letra]:
                sid = self._prox_source_id
                self._prox_source_id += 1
                cands = [(seq, True)]
                if aplicar_aug:
                    cands.extend((aug, False) for aug in gerar_augmentations_assinatura(seq))
                for s_cand, is_r in cands:
                    ca, cg, cd = preparar_canais_dtw(s_cand)
                    sa.append(ca); sg.append(cg); sd.append(cd)
                    y_list.append(c_idx); src_list.append(sid); real_list.append(is_r)

        self.seqs_acc = np.stack(sa, axis=0)
        self.seqs_gyr = np.stack(sg, axis=0)
        self.seqs_dgyr = np.stack(sd, axis=0)
        self.y = np.asarray(y_list, dtype=int)
        self.source_id = np.asarray(src_list, dtype=int)
        self.is_real = np.asarray(real_list, dtype=bool)

        self.D_acc = self._matriz_dtw(self.seqs_acc)
        self.D_gyr = self._matriz_dtw(self.seqs_gyr)
        self.D_dgyr = self._matriz_dtw(self.seqs_dgyr)
        self._resolver_pesos()

        if usar_cache and caminho_cache:
            self.salvar_cache(templates, caminho_cache)

    @staticmethod
    def _expandir_matriz(D_ant: np.ndarray, seqs_ant: np.ndarray, novos_arr: np.ndarray) -> np.ndarray:
        m_ant, k = len(seqs_ant), len(novos_arr)
        D_novo = np.zeros((m_ant + k, m_ant + k), dtype=float)
        if m_ant > 0:
            D_novo[:m_ant, :m_ant] = D_ant
            for i in range(k):
                d_old = dtw_lote(novos_arr[i], seqs_ant)
                D_novo[m_ant + i, :m_ant] = d_old
                D_novo[:m_ant, m_ant + i] = d_old
        for i in range(k - 1):
            d_self = dtw_lote(novos_arr[i], novos_arr[i + 1 :])
            D_novo[m_ant + i, m_ant + i + 1 :] = d_self
            D_novo[m_ant + i + 1 :, m_ant + i] = d_self
        return D_novo

    def adicionar_exemplo_incremental(self, letra: str, assinatura: np.ndarray) -> None:
        """Adiciona 1 exemplo (e variações) em O(M) atualizando D_acc, D_gyr e D_dgyr."""
        if letra not in self.labels:
            self.labels.append(letra)
            ordem = sorted(range(len(self.labels)), key=lambda i: self.labels[i])
            inv = {old_i: new_i for new_i, old_i in enumerate(ordem)}
            self.labels = [self.labels[i] for i in ordem]
            if len(self.y) > 0:
                self.y = np.array([inv[int(v)] for v in self.y], dtype=int)

        c_idx = self.labels.index(letra)
        sid = self._prox_source_id
        self._prox_source_id += 1

        cands = [(assinatura, True)]
        if self.usar_augmentation:
            cands.extend((aug, False) for aug in gerar_augmentations_assinatura(assinatura))

        na, ng, nd, n_real = [], [], [], []
        for s_cand, is_r in cands:
            ca, cg, cd = preparar_canais_dtw(s_cand)
            na.append(ca); ng.append(cg); nd.append(cd); n_real.append(is_r)

        arr_a, arr_g, arr_d = np.stack(na, axis=0), np.stack(ng, axis=0), np.stack(nd, axis=0)
        k = len(cands)
        m_ant = len(self.y)

        self.D_acc = self._expandir_matriz(self.D_acc, self.seqs_acc, arr_a)
        self.D_gyr = self._expandir_matriz(self.D_gyr, self.seqs_gyr, arr_g)
        self.D_dgyr = self._expandir_matriz(self.D_dgyr, self.seqs_dgyr, arr_d)

        self.seqs_acc = arr_a if m_ant == 0 else np.concatenate([self.seqs_acc, arr_a], axis=0)
        self.seqs_gyr = arr_g if m_ant == 0 else np.concatenate([self.seqs_gyr, arr_g], axis=0)
        self.seqs_dgyr = arr_d if m_ant == 0 else np.concatenate([self.seqs_dgyr, arr_d], axis=0)
        self.y = np.concatenate([self.y, np.full(k, c_idx, dtype=int)])
        self.source_id = np.concatenate([self.source_id, np.full(k, sid, dtype=int)])
        self.is_real = np.concatenate([self.is_real, np.asarray(n_real, dtype=bool)])
        self._resolver_pesos()

    def classificar(self, assinatura: np.ndarray) -> tuple[str, float, list[tuple[str, float, float]], float]:
        if not self.labels:
            return "?", 0.0, [], float("inf")

        qa, qg, qd = preparar_canais_dtw(assinatura)
        d_acc = dtw_lote(qa, self.seqs_acc)
        d_gyr = dtw_lote(qg, self.seqs_gyr)
        d_dgyr = dtw_lote(qd, self.seqs_dgyr)
        d_ref = 0.55 * d_gyr + 0.35 * d_dgyr + 0.10 * d_acc

        min_dist = np.array([float(np.min(d_ref[self.y == c])) for c in range(len(self.labels))], dtype=float)
        if len(self.labels) == 1:
            d0 = float(min_dist[0])
            conf = float(np.clip(100.0 * np.exp(-max(d0 - 0.30, 0.0) * 1.4), 5.0, 99.9))
            return self.labels[0], conf, [(self.labels[0], conf, d0)], d0

        k_vec = np.exp(-(
            self.gamma_gyr * (d_gyr ** 2)
            + self.gamma_dgyr * (d_dgyr ** 2)
            + self.gamma_acc * (d_acc ** 2)
        ))
        scores = k_vec @ self.W_alpha
        exp_l = np.exp(np.clip((scores - float(np.max(scores))) / 0.18, -50.0, 0.0))
        probs = 100.0 * (exp_l / float(np.sum(exp_l)))

        ordem = np.argsort(-scores)
        d_melhor = float(min_dist[int(ordem[0])])
        if d_melhor > LIMIAR_CONFIANCA_DIST:
            probs = probs * float(np.exp(-(d_melhor - LIMIAR_CONFIANCA_DIST) * 1.4))

        ranking = [(self.labels[int(c)], float(probs[int(c)]), float(min_dist[int(c)])) for c in ordem]
        return ranking[0][0], ranking[0][1], ranking, ranking[0][2]

    def avaliar_loocv(
        self,
        wg: float = PESO_K_GYR,
        wd: float = PESO_K_DGYR,
        wa: float = PESO_K_ACC,
    ) -> tuple[float, int, int, np.ndarray, list[tuple[str, int, float]]]:
        """LOOCV analítico em bloco (Schur/Woodbury) sem vazamento; aceita pesos por sensor."""
        real_indices = np.where(self.is_real)[0]
        n_cls = len(self.labels)
        cm = np.zeros((n_cls, n_cls), dtype=int)
        if len(real_indices) < 2 or n_cls < 2:
            return 0.0, 0, len(real_indices), cm, []

        m = len(self.y)
        K = self._montar_kernel(wg=wg, wd=wd, wa=wa)
        Y_oh = np.eye(n_cls, dtype=float)[self.y]
        counts = np.bincount(self.y, minlength=n_cls).astype(float)
        sw = np.where(self.is_real, 1.0, 0.65) / np.maximum(counts[self.y], 1.0)

        B_inv = np.linalg.inv(K * sw[None, :] + KRR_REG * np.eye(m, dtype=float))
        alpha_full = B_inv @ Y_oh

        D_ref = 0.55 * self.D_gyr + 0.35 * self.D_dgyr + 0.10 * self.D_acc
        acertos = 0
        outliers: list[tuple[str, int, float]] = []
        for idx_real in real_indices:
            c_true = int(self.y[idx_real])
            sid = int(self.source_id[idx_real])
            mask = self.source_id != sid
            if not np.any((self.y == c_true) & mask & self.is_real):
                continue

            idx_grp = np.where(~mask)[0]
            pos_real = int(np.where(idx_grp == idx_real)[0][0])
            z = np.linalg.solve(B_inv[np.ix_(idx_grp, idx_grp)], alpha_full[idx_grp])
            pred = int(np.argmax(Y_oh[idx_real] - z[pos_real]))
            cm[c_true, pred] += 1

            if pred == c_true:
                acertos += 1
            else:
                same_real = np.where((self.y == c_true) & mask & self.is_real)[0]
                d_self = float(np.min(D_ref[idx_real, same_real])) if len(same_real) > 0 else 9.9
                idx_na_classe = int(np.sum((self.y[:idx_real] == c_true) & self.is_real[:idx_real]))
                outliers.append((self.labels[c_true], idx_na_classe, d_self))

        outliers.sort(key=lambda x: -x[2])
        total_eval = int(np.sum(cm))
        acc = (100.0 * acertos / total_eval) if total_eval > 0 else 0.0
        return acc, acertos, total_eval, cm, outliers


# Leitura/escrita de CSVs brutos e impressão de métricas

def salvar_bruto_letra(
    letra: str,
    t_arr: np.ndarray,
    a_arr: np.ndarray,
    g_arr: np.ndarray,
    bias_g: np.ndarray | None = None,
    pasta: str = "",
) -> str:
    """Salva gravação bruta de 1 letra em CSV com timestamps relativos começando em 0."""
    os.makedirs(pasta, exist_ok=True)
    nums = [
        int(partes[1])
        for p in glob.glob(os.path.join(pasta, f"{letra}_*.csv"))
        if len(partes := os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)) == 2 and partes[1].isdigit()
    ]
    caminho = os.path.join(pasta, f"{letra}_{(max(nums) + 1) if nums else 1:03d}.csv")

    t_rel = t_arr - t_arr[0]
    g_out = g_arr - bias_g[None, :] if bias_g is not None else g_arr
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ax", "ay", "az", "gx", "gy", "gz"])
        for i in range(len(t_rel)):
            w.writerow([
                f"{t_rel[i]:.6f}",
                f"{a_arr[i, 0]:.4f}", f"{a_arr[i, 1]:.4f}", f"{a_arr[i, 2]:.4f}",
                f"{g_out[i, 0]:.2f}", f"{g_out[i, 1]:.2f}", f"{g_out[i, 2]:.2f}",
            ])
    return caminho


def carregar_csv_bruto(caminho: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_list, a_list, g_list = [], [], []
    with open(caminho, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t_list.append(float(row["t_s"]))
            a_list.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
            g_list.append([float(row["gx"]), float(row["gy"]), float(row["gz"])])
    return np.asarray(t_list, dtype=float), np.asarray(a_list, dtype=float), np.asarray(g_list, dtype=float)


def carregar_base_bruta(
    pasta: str | list[str],
    caminho_cache: str = "",
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[str]]]:
    """Lê os CSVs brutos de uma ou mais pastas com cache incremental de assinaturas em disco."""
    templates: dict[str, list[np.ndarray]] = {}
    arquivos: dict[str, list[str]] = {}
    pastas = [pasta] if isinstance(pasta, str) else list(pasta)
    pastas_validas = [p for p in pastas if p and os.path.isdir(p)]
    if not pastas_validas:
        return templates, arquivos

    cache_sigs: dict[tuple[str, int, int], np.ndarray] = {}
    if caminho_cache and os.path.exists(caminho_cache):
        try:
            with np.load(caminho_cache, allow_pickle=False) as z:
                if str(z["versao"]) == VERSAO_CACHE:
                    for nm, mt, sz, sg in zip(
                        z["nomes"].tolist(), z["mtimes"].tolist(), z["sizes"].tolist(), z["sigs"].astype(float)
                    ):
                        cache_sigs[(str(nm), int(mt), int(sz))] = sg
        except Exception:
            cache_sigs = {}

    entradas, vistos = [], set()
    for p_dir in pastas_validas:
        with os.scandir(p_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.lower().endswith(".csv"):
                    abs_path = os.path.abspath(entry.path)
                    if abs_path not in vistos:
                        vistos.add(abs_path)
                        st = entry.stat()
                        chave_nome = os.path.relpath(abs_path, PASTA_DADOS_BRUTOS).replace("\\", "/")
                        entradas.append((chave_nome, entry.name, abs_path, int(st.st_mtime_ns), int(st.st_size)))
    entradas.sort(key=lambda x: x[0])

    mudou = False
    novos_nomes, novos_mtimes, novos_sizes, novos_sigs = [], [], [], []
    for chave_nome, nome_arq, caminho, mtime_ns, size_b in entradas:
        letra = os.path.splitext(nome_arq)[0].rsplit("_", 1)[0].upper()
        if len(letra) != 1 or not letra.isalnum():
            continue

        sig = cache_sigs.get((chave_nome, mtime_ns, size_b))
        if sig is None:
            try:
                t_arr, a_arr, g_arr = carregar_csv_bruto(caminho)
                if len(t_arr) < 12:
                    continue
                sig = preprocessar_bruto(t_arr, a_arr, g_arr).astype(np.float32).astype(float)
                mudou = True
            except Exception as e:
                print(f"Aviso: ignorando {chave_nome} ({e})")
                continue

        templates.setdefault(letra, []).append(sig)
        arquivos.setdefault(letra, []).append(caminho)
        novos_nomes.append(chave_nome)
        novos_mtimes.append(mtime_ns)
        novos_sizes.append(size_b)
        novos_sigs.append(sig)

    if caminho_cache and (mudou or len(novos_nomes) != len(cache_sigs)) and novos_sigs:
        try:
            os.makedirs(os.path.dirname(caminho_cache), exist_ok=True)
            np.savez(
                caminho_cache,
                versao=np.array(VERSAO_CACHE),
                nomes=np.array(novos_nomes),
                mtimes=np.array(novos_mtimes, dtype=np.int64),
                sizes=np.array(novos_sizes, dtype=np.int64),
                sigs=np.stack(novos_sigs, axis=0).astype(np.float32),
            )
        except OSError:
            pass

    return templates, arquivos


def resumo_base(templates: dict[str, list[np.ndarray]], quebrar_linha: bool = False) -> str:
    if not templates:
        return "Base vazia — aperte TAB para treinar letras!"
    itens = [f"{k}({len(v)})" for k, v in sorted(templates.items()) if v]
    total = sum(len(v) for v in templates.values())
    if quebrar_linha and len(itens) > 13:
        meio = (len(itens) + 1) // 2
        return f"Base [{len(itens)} letras, {total} ex.]: {' '.join(itens[:meio])}\n{' '.join(itens[meio:])}"
    return f"Base ({total} ex.): " + "  ".join(itens)


def imprimir_relatorio_loocv(modelo: ClassificadorCaneta) -> str:
    if len(modelo.labels) < 2:
        return ""
    acc, hits, total, cm, outliers = modelo.avaliar_loocv()
    print(f"\nLOOCV (sem vazamento): {hits}/{total} ({acc:.1f}%)")
    print("Matriz de confusão (linhas=real, colunas=previsto):", modelo.labels)
    for i, lbl in enumerate(modelo.labels):
        row_sum = int(np.sum(cm[i]))
        row_acc = (100.0 * cm[i, i] / row_sum) if row_sum > 0 else 0.0
        print(f"  {lbl} ({row_acc:5.1f}%): {cm[i].tolist()}")
    if outliers:
        print("Exemplos mais difíceis:", ", ".join(f"{l}#{idx}(d={d:.2f})" for l, idx, d in outliers[:5]))
    print()
    return f"LOOCV: {acc:.1f}% ({hits}/{total})"
