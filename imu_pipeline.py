"""
Núcleo de aquisição, processamento de sinais IMU e classificação de letras.

Responsabilidades:
1. LeitorSerialIMU: thread dedicada para leitura contínua da porta serial sem bloqueio de UI,
   usando o timestamp de hardware `t:<micros>` enviado pelo Arduino (com fallback automático
   para `time.perf_counter()` se o firmware antigo ainda estiver gravado).
2. Fusão sensorial (filtro complementar por quatérnios): separa gravidade da aceleração linear
   e projeta aceleração e velocidade angular para um referencial alinhado à gravidade.
3. Pré-processamento em grade temporal uniforme + filtro Butterworth passa-baixa de fase zero
   (`filtfilt`) + recorte de silêncio + reamostragem normalizada.
4. Data augmentation físico (rotações de pegada/roll no eixo da gravidade + leve variação
   temporal) aplicado apenas nos conjuntos de treino (sem vazamento na validação).
5. ClassificadorCaneta: DTW multivariado vetorizado + Kernel Ridge balanceado com atualização
   incremental rápida em assinaturas World-6D (48, 6).
"""

from __future__ import annotations

import csv
import glob
import hashlib
import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import butter, filtfilt

try:
    import serial
except ImportError:  # permite testes offline sem pyserial
    serial = None


# Caminhos padrão relativos à pasta Projeto/
PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS_BRUTOS = os.path.join(PASTA_PROJETO, "dados", "brutos")
PASTA_DADOS_LETRAS = os.path.join(PASTA_DADOS_BRUTOS, "letras")
PASTA_MODELOS = os.path.join(PASTA_PROJETO, "modelos")
PASTA_RESULTADOS = os.path.join(PASTA_PROJETO, "resultados")
ARQUIVO_CACHE_ASSINATURAS = os.path.join(PASTA_MODELOS, "cache_assinaturas_world6d.npz")
ARQUIVO_CACHE_DTW = os.path.join(PASTA_MODELOS, "cache_dtw_world6d.npz")
VERSAO_CACHE = "world6d_v2"


def normalizar_nome_usuario(usuario: str) -> str:
    """Normaliza nome de pasta de usuário (minúsculas, sem espaços extras)."""
    limpo = "".join(c for c in usuario.strip().lower() if c.isalnum() or c in ("-", "_"))
    return limpo


def listar_usuarios_brutos(pasta_brutos: str = PASTA_DADOS_BRUTOS) -> list[str]:
    """Lista subpastas de usuários em `dados/brutos/` (ex.: ['goncalo', 'rafael'])."""
    if not os.path.isdir(pasta_brutos):
        return []
    usuarios: list[str] = []
    with os.scandir(pasta_brutos) as it:
        for entry in it:
            if entry.is_dir() and not entry.name.startswith(".") and entry.name.lower() != "letras":
                usuarios.append(entry.name)
    return sorted(usuarios)


def resolver_caminhos_usuario(
    usuario: str | None = None,
    pasta_brutos: str = PASTA_DADOS_BRUTOS,
) -> tuple[str, list[str], str, str, str]:
    """
    Resolve diretórios e caches isolados para um usuário específico ou para 'todos'.

    Retorna:
      (nome_resolvido, pastas_leitura, pasta_escrita, cache_assinaturas, cache_dtw)
    """
    if usuario is None or usuario.strip().lower() in ("", "todos", "all"):
        pastas_leitura: list[str] = []
        for u in listar_usuarios_brutos(pasta_brutos):
            p_letras = os.path.join(pasta_brutos, u, "letras")
            p_raiz = os.path.join(pasta_brutos, u)
            if os.path.isdir(p_letras):
                pastas_leitura.append(p_letras)
            elif os.path.isdir(p_raiz):
                pastas_leitura.append(p_raiz)
        cache_sig = os.path.join(PASTA_MODELOS, "cache_assinaturas_todos_world6d.npz")
        cache_dtw = os.path.join(PASTA_MODELOS, "cache_dtw_todos_world6d.npz")
        return "todos", pastas_leitura, "", cache_sig, cache_dtw

    u_norm = normalizar_nome_usuario(usuario)
    if not u_norm:
        raise ValueError(f"Nome de usuário inválido: {usuario!r}")

    pasta_u = os.path.join(pasta_brutos, u_norm)
    pasta_letras = os.path.join(pasta_u, "letras")
    pastas_leitura = [pasta_letras]
    # Também aceita CSVs soltos diretamente em dados/brutos/<usuario>/ caso existam
    if os.path.isdir(pasta_u):
        pastas_leitura.append(pasta_u)

    cache_sig = os.path.join(PASTA_MODELOS, f"cache_assinaturas_{u_norm}_world6d.npz")
    cache_dtw = os.path.join(PASTA_MODELOS, f"cache_dtw_{u_norm}_world6d.npz")
    return u_norm, pastas_leitura, pasta_letras, cache_sig, cache_dtw

# Parâmetros de sinal e classificação (calibrados nos dados reais da caneta)
FS_UNIFORME = 200.0             # Grade uniforme (Hz) antes da filtragem Butterworth
CORTE_LP_HZ = 18.0              # Passa-baixa Butterworth fase zero (escrita humana < 15 Hz)
N_PONTOS = 48                   # Pontos reamostrados por letra
BANDA_DTW = 18                  # Banda Sakoe-Chiba
SUAVIZACAO_ASSINATURA = 1       # Sem dupla suavização após Butterworth (preserva cantos vivos!)
KRR_GAMMA_MULT = 1.5
KRR_REG = 0.03
LIMIAR_CONFIANCA_DIST = 1.15

# Pesos por canal e geometria temporal para o DTW
PESO_ACCEL_6D = 0.35            # Aceleração linear tem peso menor que giroscópio (1.0)
PESO_DERIV_GYRO = 0.30          # Derivative DTW: aceleração angular destaca cantos e inversões
RAMPA_FIM_TRACO = 1.15          # Rampa 0.85 -> 1.15: valoriza o terço final (desambigua D/P, C/G, B/R)
PESO_ALINHAMENTO_DIRETO = 0.08  # 92% DTW elástico + 8% distância direta (preserva proporção temporal)

# Ângulos de data augmentation físico (rotação em torno do eixo vertical / pegada) em graus
AUG_ANGULOS_GRAUS = (-12.0, -6.0, 6.0, 12.0)


@dataclass
class AmostraIMU:
    t_s: float
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    usa_mcu_ts: bool


# Protocolo binário 400 Hz (FastBMI270): <HI6h = 18 bytes
_PKT_HEADER = b"\x55\xaa"
_PKT_STRUCT = struct.Struct("<HI6h")
_PKT_SIZE = _PKT_STRUCT.size  # 18 bytes
_ACC_SCALE_4G = 4.0 / 32768.0
_GYR_SCALE_2000DPS = 2000.0 / 32768.0


def parse_linha_serial(linha: str) -> tuple[int | None, float, float, float, float, float, float] | None:
    """
    Faz parsing de uma linha CSV compacta do firmware (`USE_BINARY_OUTPUT 0`):
      ts_us,ax_raw,ay_raw,az_raw,gx_raw,gy_raw,gz_raw
    """
    if "," not in linha or linha.startswith("Erro"):
        return None
    partes = linha.split(",")
    if len(partes) != 7:
        return None
    try:
        return (
            int(partes[0]),
            int(partes[1]) * _ACC_SCALE_4G,
            int(partes[2]) * _ACC_SCALE_4G,
            int(partes[3]) * _ACC_SCALE_4G,
            int(partes[4]) * _GYR_SCALE_2000DPS,
            int(partes[5]) * _GYR_SCALE_2000DPS,
            int(partes[6]) * _GYR_SCALE_2000DPS,
        )
    except ValueError:
        return None


class LeitorSerialIMU:
    """
    Thread dedicada para drenar a porta serial continuamente sem ser bloqueada pelo Matplotlib.
    Converte `micros()` (uint32) do Arduino para segundos contínuos monotônicos.
    """

    def __init__(self, porta: str, baud: int = 115200, max_buffer: int = 4000) -> None:
        if serial is None:
            raise RuntimeError("pyserial não instalado.")
        self.porta = porta
        self.baud = baud
        self._ser = serial.Serial(porta, baud, timeout=0.05)
        self._lock = threading.Lock()
        self._fila: deque[AmostraIMU] = deque(maxlen=max_buffer)
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._loop_leitura, name="LeitorSerialIMU", daemon=True)

        self._t_mcu_acum_us: int = 0
        self._ultimo_ts_us: int | None = None
        self._t0_pc: float = time.perf_counter()
        self._usa_mcu_ts: bool = False
        self._amostras_total: int = 0
        self._ts_recentes: deque[float] = deque(maxlen=250)
        self._callback_gravacao: Callable[[AmostraIMU], None] | None = None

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
            self._callback_gravacao = cb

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
    def usa_timestamp_mcu(self) -> bool:
        with self._lock:
            return self._usa_mcu_ts

    @property
    def taxa_hz_estimada(self) -> float:
        with self._lock:
            if len(self._ts_recentes) < 10:
                return 0.0
            dt = self._ts_recentes[-1] - self._ts_recentes[0]
            if dt <= 1e-4:
                return 0.0
            return (len(self._ts_recentes) - 1) / dt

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
        acc_cal: list[list[float]] = []
        gyr_cal: list[list[float]] = []
        t_cal: list[float] = []
        t_ini = time.perf_counter()

        while time.perf_counter() - t_ini < duracao:
            lote = self.drenar()
            for am in lote:
                t_cal.append(am.t_s)
                acc_cal.append([am.ax, am.ay, am.az])
                gyr_cal.append([am.gx, am.gy, am.gz])
            time.sleep(0.005)

        if len(acc_cal) < 10:
            return np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.0

        g0 = np.mean(acc_cal, axis=0)
        bias_g = np.mean(gyr_cal, axis=0)
        dur_real = max(t_cal[-1] - t_cal[0], 1e-3)
        fs_est = (len(t_cal) - 1) / dur_real
        return g0, bias_g, fs_est

    def _emitir_amostra(self, parsed: tuple[int | None, float, float, float, float, float, float]) -> None:
        ts_us, ax, ay, az, gx, gy, gz = parsed
        if ts_us is not None:
            if self._ultimo_ts_us is None:
                self._ultimo_ts_us = ts_us
                self._t_mcu_acum_us = 0
            else:
                # Trata wrap-around de unsigned long 32-bit (micros() a cada ~71.6 min)
                delta = (ts_us - self._ultimo_ts_us) & 0xFFFFFFFF
                if delta > 5_000_000:
                    # Salto anômalo (ex. reset da placa): reinicia acumulador suavemente
                    delta = 2500
                self._t_mcu_acum_us += delta
                self._ultimo_ts_us = ts_us
            t_s = self._t_mcu_acum_us * 1e-6
            usa_mcu = True
        else:
            t_s = time.perf_counter() - self._t0_pc
            usa_mcu = False

        amostra = AmostraIMU(t_s, ax, ay, az, gx, gy, gz, usa_mcu)
        with self._lock:
            self._usa_mcu_ts = usa_mcu
            self._amostras_total += 1
            self._ts_recentes.append(t_s)
            self._fila.append(amostra)
            cb = self._callback_gravacao
        if cb is not None:
            cb(amostra)

    def _loop_leitura(self) -> None:
        buf = bytearray()
        sincronizado_bin = False
        while not self._stop_evt.is_set():
            try:
                n_wait = self._ser.in_waiting
                chunk = self._ser.read(max(1, min(n_wait, 4096)))
                if not chunk:
                    continue
                buf.extend(chunk)

                # 1. Tenta decodificar pacotes binários de 18 bytes (header 0xAA55 -> b'\x55\xaa')
                while True:
                    if not sincronizado_bin:
                        pos = buf.find(_PKT_HEADER)
                        if pos < 0:
                            break
                        # Exige ver o header do pacote seguinte (+18 bytes) para evitar falso sincronismo
                        if len(buf) < pos + _PKT_SIZE + 2:
                            break
                        if buf[pos + _PKT_SIZE : pos + _PKT_SIZE + 2] == _PKT_HEADER:
                            if pos > 0:
                                del buf[:pos]
                            sincronizado_bin = True
                        else:
                            # Falso positivo no payload: avança 1 byte e tenta o próximo 0x55 0xAA
                            del buf[: pos + 1]
                            continue

                    if len(buf) < _PKT_SIZE:
                        break
                    if buf[:2] != _PKT_HEADER:
                        sincronizado_bin = False
                        continue

                    _, ts_us, ax_r, ay_r, az_r, gx_r, gy_r, gz_r = _PKT_STRUCT.unpack_from(buf, 0)
                    del buf[:_PKT_SIZE]
                    self._emitir_amostra((
                        ts_us,
                        ax_r * _ACC_SCALE_4G,
                        ay_r * _ACC_SCALE_4G,
                        az_r * _ACC_SCALE_4G,
                        gx_r * _GYR_SCALE_2000DPS,
                        gy_r * _GYR_SCALE_2000DPS,
                        gz_r * _GYR_SCALE_2000DPS,
                    ))

                # 2. Se não está em fluxo binário, tenta linhas de texto (firmware antigo ou CSV)
                if not sincronizado_bin:
                    while True:
                        nl = buf.find(b"\n")
                        if nl < 0:
                            break
                        raw_line = bytes(buf[:nl])
                        del buf[: nl + 1]
                        linha = raw_line.decode("utf-8", errors="ignore").strip()
                        parsed = parse_linha_serial(linha)
                        if parsed is not None:
                            self._emitir_amostra(parsed)

                    # Evita crescimento ilimitado caso chegue ruído sem '\n' nem header válido
                    if len(buf) > 4096:
                        del buf[:-64]
            except Exception:
                if self._stop_evt.is_set():
                    break
                time.sleep(0.01)


# =============================================================================
# Operações de quatérnio e fusão sensorial (orientação + remoção de gravidade)
# =============================================================================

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
    """Rotaciona vetor 3D `v` do referencial do corpo para o referencial do mundo via quatérnio `q`."""
    w, x, y, z = q
    u = np.array([x, y, z], dtype=float)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat_alinhar_gravidade(g_vec: np.ndarray) -> np.ndarray:
    """Retorna quatérnio `q` que rotaciona `g_vec` (no corpo) para `[0, 0, +1]` (vertical do mundo)."""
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


def estimar_orientacao_e_sinais_mundo(
    t: np.ndarray,
    a: np.ndarray,
    g_dps: np.ndarray,
    kp_acc: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Filtro complementar Mahony (leve e determinístico) sobre um segmento gravado:
    - Inicializa a orientação com a gravidade média dos primeiros instantes do traço.
    - Integra velocidade angular `g_dps` (convertida para rad/s) usando `dt` real.
    - Aplica correção suave de gravidade quando `|a|` está perto de `g_mag` (evita corromper
      durante picos de aceleração linear).
    Retorna no referencial alinhado à gravidade (mundo com Z vertical):
      - `a_lin_world` (N, 3): aceleração linear sem gravidade (g)
      - `g_world`     (N, 3): velocidade angular no referencial do mundo (dps)
      - `ang_world`   (N, 3): deslocamento angular integrado (graus) com tendência linear removida
    """
    n = len(t)
    n_init = max(3, min(15, n // 6))
    g_init = np.mean(a[:n_init], axis=0)
    g_mag = float(np.linalg.norm(g_init))
    if g_mag < 0.3 or g_mag > 2.5:
        g_mag = 1.0
        g_init = np.array([0.0, 0.0, 1.0])

    q = _quat_alinhar_gravidade(g_init)
    g_rad = np.deg2rad(g_dps)

    a_lin_world = np.empty((n, 3), dtype=float)
    g_world = np.empty((n, 3), dtype=float)
    g_ref_world = np.array([0.0, 0.0, g_mag], dtype=float)

    for i in range(n):
        if i > 0:
            dt = float(np.clip(t[i] - t[i - 1], 1e-4, 0.05))
            omega = g_rad[i].copy()

            # Correção de gravidade somente se o acelerômetro estiver perto de 1g
            a_norm = float(np.linalg.norm(a[i]))
            if abs(a_norm - g_mag) < 0.25 * g_mag and a_norm > 1e-6:
                a_unit = a[i] / a_norm
                # Gravidade esperada no referencial do corpo = q^{-1} * [0, 0, 1]
                q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
                g_est_body = _quat_rot_vec(q_conj, np.array([0.0, 0.0, 1.0]))
                erro = np.cross(a_unit, g_est_body)
                omega = omega + kp_acc * erro

            dq = 0.5 * _quat_mul(q, np.array([0.0, omega[0], omega[1], omega[2]]))
            q = q + dq * dt
            q_n = float(np.linalg.norm(q))
            if q_n > 1e-9:
                q /= q_n

        a_w = _quat_rot_vec(q, a[i])
        a_lin_world[i] = a_w - g_ref_world
        g_world[i] = _quat_rot_vec(q, g_dps[i])

    # Integração trapezoidal da velocidade angular no mundo -> trajetória angular relativa da ponta
    dt_arr = np.diff(t, prepend=t[0])
    dt_arr = np.clip(dt_arr, 0.0, 0.05)
    ang_world = np.cumsum(g_world * dt_arr[:, None], axis=0)
    # Remove drift linear residual entre início e fim (ou média) mantendo a forma do traço
    ang_world = ang_world - np.mean(ang_world, axis=0, keepdims=True)
    return a_lin_world, g_world, ang_world


# =============================================================================
# Filtragem, recorte e extração de assinatura
# =============================================================================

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


def filtrar_butter_lp(x: np.ndarray, fs: float, corte_hz: float = CORTE_LP_HZ, ordem: int = 3) -> np.ndarray:
    """Filtro Butterworth passa-baixa de fase zero (`filtfilt`) com proteção para sinais curtos."""
    nyq = 0.5 * fs
    if len(x) < 16 or nyq <= corte_hz * 1.1:
        return suavizar_media_movel(x, k=3)
    wn = float(np.clip(corte_hz / nyq, 0.02, 0.90))
    b, a = butter(ordem, wn, btype="low")
    padlen = 3 * max(len(a), len(b))
    if len(x) <= padlen:
        return suavizar_media_movel(x, k=3)
    return filtfilt(b, a, x, axis=0)


def reamostrar_uniforme(
    t: np.ndarray,
    a: np.ndarray,
    g: np.ndarray,
    fs_alvo: float = FS_UNIFORME,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Garante timestamps estritamente crescentes e reamostra (a, g) em grade temporal uniforme.
    Se os timestamps originais forem degenerados (ex.: muitos dt=0), usa índice linear.
    """
    t = np.asarray(t, dtype=float)
    a = np.asarray(a, dtype=float)
    g = np.asarray(g, dtype=float)

    n = len(t)
    if n < 4:
        return t, a, g, fs_alvo

    dur = float(t[-1] - t[0])
    # Detecta se os timestamps têm espaçamento razoável ou estão severamente degenerados
    dt = np.diff(t)
    valido = dur > 0.05 and np.all(dt >= 0) and float(np.mean(dt > 1e-5)) > 0.5

    if not valido:
        t_clean = np.linspace(0.0, max(dur, (n - 1) / fs_alvo), n)
    else:
        # Remove duplicatas exatas mantendo ordem
        keep = np.concatenate([[True], dt > 1e-6])
        t_clean = t[keep] - t[keep][0]
        a = a[keep]
        g = g[keep]
        if len(t_clean) < 4:
            t_clean = np.linspace(0.0, max(dur, 0.1), len(t_clean))

    dur_c = float(t_clean[-1] - t_clean[0])
    n_u = int(np.clip(round(dur_c * fs_alvo) + 1, 24, 4000))
    t_u = np.linspace(0.0, dur_c, n_u)
    fs_real = (n_u - 1) / max(dur_c, 1e-6)

    a_u = np.column_stack([np.interp(t_u, t_clean, a[:, c]) for c in range(3)])
    g_u = np.column_stack([np.interp(t_u, t_clean, g[:, c]) for c in range(3)])
    return t_u, a_u, g_u, fs_real


def recortar_movimento(t: np.ndarray, a_lin: np.ndarray, g_corr: np.ndarray) -> tuple[int, int]:
    """
    Recorta pausas mortas no início e no fim da gravação usando energia suavizada (~80 ms)
    em grade uniforme. Preserva pausas curtas entre traços dentro da mesma letra.
    """
    n = len(a_lin)
    if n < 16:
        return 0, n

    dur = float(t[-1] - t[0])
    fs = (n - 1) / dur if dur > 1e-3 else FS_UNIFORME

    e_acc = np.linalg.norm(a_lin, axis=1)
    e_gyr = np.linalg.norm(g_corr, axis=1)

    e_acc_n = e_acc / (np.percentile(e_acc, 95) + 1e-6)
    e_gyr_n = e_gyr / (np.percentile(e_gyr, 95) + 1e-6)
    energia = 0.25 * e_acc_n + 0.75 * e_gyr_n

    k_env = max(5, min(n, int(round(0.08 * fs))))
    kernel = np.ones(k_env, dtype=float) / k_env
    energia_s = np.convolve(energia, kernel, mode="same")

    pico = float(np.max(energia_s))
    if pico < 1e-6:
        return 0, n

    ativos = np.where(energia_s >= 0.14 * pico)[0]
    if len(ativos) < 6:
        return 0, n

    margem = max(3, int(round(0.04 * fs)))
    ini = max(0, int(ativos[0]) - margem)
    fim = min(n, int(ativos[-1]) + margem + 1)
    if fim - ini < 10:
        return 0, n
    return ini, fim


def preprocessar_bruto(
    amostras_t: np.ndarray,
    amostras_a: np.ndarray,
    amostras_g: np.ndarray,
    bias_g_local: np.ndarray | None = None,
    n_pontos: int = N_PONTOS,
) -> np.ndarray:
    """
    Converte segmento bruto (t, a, g) em assinatura World-6D normalizada de shape (n_pontos, 6):
      colunas 0..2: aceleração linear no referencial alinhado à gravidade (normalizada RMS)
      colunas 3..5: velocidade angular no referencial alinhado à gravidade (normalizada RMS)
    """
    t = np.asarray(amostras_t, dtype=float)
    a = np.asarray(amostras_a, dtype=float)
    g = np.asarray(amostras_g, dtype=float)

    if bias_g_local is not None:
        g = g - np.asarray(bias_g_local, dtype=float)[None, :]

    # 1. Grade temporal uniforme
    t_u, a_u, g_u, fs_u = reamostrar_uniforme(t, a, g, fs_alvo=FS_UNIFORME)

    # 2. Passa-baixa Butterworth fase zero
    a_filt = filtrar_butter_lp(a_u, fs_u, corte_hz=CORTE_LP_HZ)
    g_filt = filtrar_butter_lp(g_u, fs_u, corte_hz=CORTE_LP_HZ)

    # 3. Fusão sensorial (separa gravidade e alinha eixo Z à vertical)
    a_lin_w, g_w, _ = estimar_orientacao_e_sinais_mundo(t_u, a_filt, g_filt)

    # 4. Recorta silêncio no início e no fim
    ini, fim = recortar_movimento(t_u, a_lin_w, g_w)
    t_c = t_u[ini:fim]
    a_c = a_lin_w[ini:fim]
    g_c = g_w[ini:fim]

    # Remove residual DC da aceleração linear só dentro do traço
    a_c = a_c - np.mean(a_c, axis=0, keepdims=True)

    # 5. Reamostra no tempo normalizado [0, 1] para n_pontos
    dur = float(t_c[-1] - t_c[0])
    t_norm = (t_c - t_c[0]) / dur if dur > 1e-6 else np.linspace(0.0, 1.0, len(t_c))
    t_alvo = np.linspace(0.0, 1.0, n_pontos)

    a_res = np.column_stack([np.interp(t_alvo, t_norm, a_c[:, c]) for c in range(3)])
    g_res = np.column_stack([np.interp(t_alvo, t_norm, g_c[:, c]) for c in range(3)])

    # 6. Normalização RMS por grupo de 3 eixos (preserva proporções X/Y/Z)
    a_norm = a_res / (float(np.sqrt(np.mean(np.sum(a_res ** 2, axis=1)))) + 1e-6)
    g_norm = g_res / (float(np.sqrt(np.mean(np.sum(g_res ** 2, axis=1)))) + 1e-6)

    return np.hstack([a_norm, g_norm])


def gerar_augmentations_assinatura(
    assinatura: np.ndarray,
    angulos_graus: tuple[float, ...] = AUG_ANGULOS_GRAUS,
) -> list[np.ndarray]:
    """
    Gera variações físicas de uma assinatura World-6D já alinhada à gravidade (Z vertical):
    Rotações no plano horizontal (em torno do eixo Z) simulam pequenas variações de
    orientação da mão/papel/pegada (yaw/roll horizontal).
    """
    if assinatura.shape[1] != 6:
        return []

    variacoes: list[np.ndarray] = []
    for deg in angulos_graus:
        rad = np.deg2rad(deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rz = np.array([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=float)
        a_rot = assinatura[:, 0:3] @ rz.T
        g_rot = assinatura[:, 3:6] @ rz.T
        variacoes.append(np.hstack([a_rot, g_rot]))
    return variacoes


def preparar_para_dtw(assinatura: np.ndarray) -> np.ndarray:
    """
    Prepara a assinatura World-6D para o DTW combinando:
      1. Ponderação física: giroscópio (1.0) > acelerômetro linear (0.35).
      2. Derivative DTW (aceleração angular d(omega)/du normalizada, peso 0.30) para capturar
         inflexões agudas e mudanças de direção (ex.: J vs D, P vs D, B vs R).
      3. Rampa temporal linear (0.85 -> 1.15, média 1.0) dando maior peso ao terço final
         onde pares com início idêntico (D/P, C/G/O/U, E/F, B/R) divergem.
    """
    s = suavizar_media_movel(assinatura, k=SUAVIZACAO_ASSINATURA) if SUAVIZACAO_ASSINATURA > 1 else assinatura
    u = np.linspace(0.0, 1.0, len(s))
    rampa = ((2.0 - RAMPA_FIM_TRACO) + 2.0 * (RAMPA_FIM_TRACO - 1.0) * u)[:, None]

    if PESO_DERIV_GYRO > 0.0 and s.shape[1] >= 6:
        dg = np.gradient(s[:, 3:6], axis=0)
        dg = dg / (float(np.sqrt(np.mean(np.sum(dg ** 2, axis=1)))) + 1e-6)
        canais = np.hstack([s[:, 0:3] * PESO_ACCEL_6D, s[:, 3:6], dg * PESO_DERIV_GYRO])
    else:
        canais = np.hstack([s[:, 0:3] * PESO_ACCEL_6D, s[:, 3:6]])
    return canais * rampa


# =============================================================================
# DTW vetorizado por antidiagonais (BLAS + float32) + Classificador DTW-KRR
# =============================================================================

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
                jj = (s - 2) - ii
                plano.append((i_min, i_max + 1, ii * m + jj))
        _DIAG_PLAN_CACHE[chave] = plano
    return plano


def dtw_lote(seq_ref: np.ndarray, seqs_arr: np.ndarray, banda: int = BANDA_DTW) -> np.ndarray:
    """
    Distância DTW multivariada acelerada por BLAS (produto matricial float32) e
    programação dinâmica por frente de onda antidiagonal (slices contíguos).
    """
    b_size, m, _ = seqs_arr.shape
    n = len(seq_ref)
    if b_size == 0:
        return np.empty(0, dtype=float)

    ref32 = np.ascontiguousarray(seq_ref, dtype=np.float32)
    arr32 = np.ascontiguousarray(seqs_arr, dtype=np.float32)

    ref_sq = np.sum(ref32 * ref32, axis=1)[None, :, None]
    arr_sq = np.sum(arr32 * arr32, axis=2)[:, None, :]
    dots = np.matmul(arr32, ref32.T).transpose(0, 2, 1)
    dist_sq = np.maximum(ref_sq + arr_sq - 2.0 * dots, 0.0)
    custo_mat = np.sqrt(dist_sq)
    if PESO_ALINHAMENTO_DIRETO > 0.0 and n == m:
        idx_diag = np.arange(n)
        d_direta = np.mean(custo_mat[:, idx_diag, idx_diag], axis=1).astype(float)
    else:
        d_direta = None
    custo_flat = custo_mat.reshape(b_size, n * m)

    w = max(banda, abs(n - m))
    plano = _obter_plano_antidiagonal(n, m, w)
    inf = np.float32(1e18)
    prev2 = np.full((b_size, n + 2), inf, dtype=np.float32)
    prev1 = np.full((b_size, n + 2), inf, dtype=np.float32)
    curr = np.full((b_size, n + 2), inf, dtype=np.float32)
    prev2[:, 0] = np.float32(0.0)

    for idx_step, (a, b, flat_idx) in enumerate(plano):
        m1 = np.minimum(prev1[:, a - 1 : b - 1], prev1[:, a : b])
        m2 = np.minimum(m1, prev2[:, a - 1 : b - 1])
        curr[:, a : b] = np.take(custo_flat, flat_idx, axis=1) + m2
        if idx_step == 0:
            prev2[:, 0] = inf
        prev2, prev1, curr = prev1, curr, prev2
        curr.fill(inf)

    d_dtw = (prev1[:, n] / float(max(n, m))).astype(float)
    if d_direta is not None:
        return (1.0 - PESO_ALINHAMENTO_DIRETO) * d_dtw + PESO_ALINHAMENTO_DIRETO * d_direta
    return d_dtw


class ClassificadorCaneta:
    """
    Classificador DTW-KRR balanceado em assinaturas World-6D com:
    - Data augmentation físico (cada exemplo real gera variações marcadas com o mesmo
      `source_id`, para que o LOOCV nunca vaze cópias aumentadas do exemplo testado).
    - Atualização incremental O(M) ao adicionar 1 novo exemplo durante o treino ao vivo.
    """

    def __init__(self, usar_augmentation: bool = True) -> None:
        self.usar_augmentation = usar_augmentation
        self.labels: list[str] = []
        self.n_canais: int = 6
        self.seqs_arr: np.ndarray = np.empty((0, N_PONTOS, 6), dtype=float)
        self.y: np.ndarray = np.empty(0, dtype=int)
        self.source_id: np.ndarray = np.empty(0, dtype=int)
        self.is_real: np.ndarray = np.empty(0, dtype=bool)
        self.D: np.ndarray = np.empty((0, 0), dtype=float)
        self.gamma: float = 1.0
        self.W_alpha: np.ndarray = np.empty((0, 0), dtype=float)
        self._prox_source_id: int = 0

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
            # Exemplos reais têm peso 1.0, variações sintéticas têm peso 0.65
            peso_tipo = np.where(self.is_real, 1.0, 0.65)
            sw = peso_tipo / np.maximum(counts[self.y], 1.0)
            W = np.diag(sw)
            A = K @ W + KRR_REG * np.eye(m, dtype=float)
            alpha = np.linalg.solve(A, Y_oh)
            self.W_alpha = W @ alpha
        else:
            self.W_alpha = np.empty((0, 0), dtype=float)

    def _fingerprint_templates(self, templates: dict[str, list[np.ndarray]]) -> str:
        h = hashlib.sha256()
        cfg = (
            f"{VERSAO_CACHE}|aug={self.usar_augmentation}|pa={PESO_ACCEL_6D}"
            f"|pd={PESO_DERIV_GYRO}|rf={RAMPA_FIM_TRACO}|eb={PESO_ALINHAMENTO_DIRETO}"
            f"|b={BANDA_DTW}|s={SUAVIZACAO_ASSINATURA}"
        )
        h.update(cfg.encode("utf-8"))
        for letra in sorted(k for k, v in templates.items() if v):
            seqs = templates[letra]
            h.update(f"|{letra}:{len(seqs)}:".encode("utf-8"))
            for s in seqs:
                h.update(np.ascontiguousarray(np.round(s, 3), dtype=np.float32).tobytes())
        return h.hexdigest()

    def salvar_cache(
        self,
        templates: dict[str, list[np.ndarray]],
        caminho_cache: str = ARQUIVO_CACHE_DTW,
    ) -> None:
        if len(self.y) == 0:
            return
        try:
            os.makedirs(os.path.dirname(caminho_cache), exist_ok=True)
            fp = self._fingerprint_templates(templates)
            np.savez(
                caminho_cache,
                fingerprint=np.array(fp),
                labels=np.array(self.labels),
                seqs_arr=self.seqs_arr.astype(np.float32),
                y=self.y,
                source_id=self.source_id,
                is_real=self.is_real,
                D=self.D.astype(np.float32),
                prox_source_id=np.array(self._prox_source_id, dtype=int),
            )
        except OSError:
            pass

    def ajustar(
        self,
        templates: dict[str, list[np.ndarray]],
        usar_cache: bool = True,
        caminho_cache: str = ARQUIVO_CACHE_DTW,
    ) -> None:
        self.labels = sorted(k for k, v in templates.items() if v)
        if not self.labels:
            self.seqs_arr = np.empty((0, N_PONTOS, self.n_canais), dtype=float)
            self.y = np.empty(0, dtype=int)
            self.source_id = np.empty(0, dtype=int)
            self.is_real = np.empty(0, dtype=bool)
            self.D = np.empty((0, 0), dtype=float)
            self.W_alpha = np.empty((0, 0), dtype=float)
            return

        fp = self._fingerprint_templates(templates) if usar_cache else ""
        if usar_cache and os.path.exists(caminho_cache):
            try:
                with np.load(caminho_cache, allow_pickle=False) as z:
                    if str(z["fingerprint"].item()) == fp:
                        self.labels = [str(x) for x in z["labels"].tolist()]
                        self.seqs_arr = z["seqs_arr"].astype(float)
                        self.n_canais = self.seqs_arr.shape[2]
                        self.y = z["y"].astype(int)
                        self.source_id = z["source_id"].astype(int)
                        self.is_real = z["is_real"].astype(bool)
                        self.D = z["D"].astype(float)
                        self._prox_source_id = int(z["prox_source_id"])
                        self._resolver_pesos()
                        return
            except Exception:
                pass

        seqs_list: list[np.ndarray] = []
        y_list: list[int] = []
        src_list: list[int] = []
        real_list: list[bool] = []
        self._prox_source_id = 0

        for c_idx, letra in enumerate(self.labels):
            for seq in templates[letra]:
                sid = self._prox_source_id
                self._prox_source_id += 1
                seqs_list.append(preparar_para_dtw(seq))
                y_list.append(c_idx)
                src_list.append(sid)
                real_list.append(True)

                if self.usar_augmentation:
                    for aug in gerar_augmentations_assinatura(seq):
                        seqs_list.append(preparar_para_dtw(aug))
                        y_list.append(c_idx)
                        src_list.append(sid)
                        real_list.append(False)

        m = len(seqs_list)
        self.n_canais = seqs_list[0].shape[1]
        self.seqs_arr = np.stack(seqs_list, axis=0)
        self.y = np.asarray(y_list, dtype=int)
        self.source_id = np.asarray(src_list, dtype=int)
        self.is_real = np.asarray(real_list, dtype=bool)

        D = np.zeros((m, m), dtype=float)
        for i in range(m - 1):
            dists = dtw_lote(self.seqs_arr[i], self.seqs_arr[i + 1 :], banda=BANDA_DTW)
            D[i, i + 1 :] = dists
            D[i + 1 :, i] = dists
        self.D = D
        self._resolver_pesos()

        if usar_cache:
            self.salvar_cache(templates, caminho_cache)

    def adicionar_exemplo_incremental(self, letra: str, assinatura: np.ndarray) -> None:
        """
        Adiciona 1 exemplo (inclusive de uma classe nova!) e suas variações físicas
        recalculando apenas as novas linhas/colunas da matriz DTW — O(M) em vez de O(M^2).
        """
        if letra not in self.labels:
            self.labels.append(letra)
            # Reordena labels alfabeticamente remapeando y sem tocar na matriz D
            ordem = sorted(range(len(self.labels)), key=lambda i: self.labels[i])
            inv = {old_i: new_i for new_i, old_i in enumerate(ordem)}
            self.labels = [self.labels[i] for i in ordem]
            if len(self.y) > 0:
                self.y = np.array([inv[int(v)] for v in self.y], dtype=int)

        c_idx = self.labels.index(letra)
        sid = self._prox_source_id
        self._prox_source_id += 1

        novos_seqs = [preparar_para_dtw(assinatura)]
        novos_reais = [True]
        if self.usar_augmentation:
            for aug in gerar_augmentations_assinatura(assinatura):
                novos_seqs.append(preparar_para_dtw(aug))
                novos_reais.append(False)

        k = len(novos_seqs)
        novos_arr = np.stack(novos_seqs, axis=0)
        m_ant = len(self.y)
        m_novo = m_ant + k

        D_novo = np.zeros((m_novo, m_novo), dtype=float)
        if m_ant > 0:
            D_novo[:m_ant, :m_ant] = self.D
            for idx_loc in range(k):
                d_old = dtw_lote(novos_arr[idx_loc], self.seqs_arr, banda=BANDA_DTW)
                D_novo[m_ant + idx_loc, :m_ant] = d_old
                D_novo[:m_ant, m_ant + idx_loc] = d_old

        for idx_loc in range(k - 1):
            d_self = dtw_lote(novos_arr[idx_loc], novos_arr[idx_loc + 1 :], banda=BANDA_DTW)
            D_novo[m_ant + idx_loc, m_ant + idx_loc + 1 :] = d_self
            D_novo[m_ant + idx_loc + 1 :, m_ant + idx_loc] = d_self

        if m_ant == 0:
            self.n_canais = novos_arr.shape[2]
            self.seqs_arr = novos_arr
        else:
            self.seqs_arr = np.concatenate([self.seqs_arr, novos_arr], axis=0)
        self.y = np.concatenate([self.y, np.full(k, c_idx, dtype=int)])
        self.source_id = np.concatenate([self.source_id, np.full(k, sid, dtype=int)])
        self.is_real = np.concatenate([self.is_real, np.asarray(novos_reais, dtype=bool)])
        self.D = D_novo
        self._resolver_pesos()

    def classificar(
        self,
        assinatura: np.ndarray,
    ) -> tuple[str, float, list[tuple[str, float, float]], float]:
        if not self.labels:
            return "?", 0.0, [], float("inf")

        q = preparar_para_dtw(assinatura)
        d_vec = dtw_lote(q, self.seqs_arr, banda=BANDA_DTW)

        min_dist_por_classe = np.array(
            [float(np.min(d_vec[self.y == c])) for c in range(len(self.labels))],
            dtype=float,
        )

        if len(self.labels) == 1:
            d0 = float(min_dist_por_classe[0])
            conf = float(np.clip(100.0 * np.exp(-max(d0 - 0.30, 0.0) * 1.4), 5.0, 99.9))
            return self.labels[0], conf, [(self.labels[0], conf, d0)], d0

        k_vec = np.exp(-self.gamma * (d_vec ** 2))
        scores = k_vec @ self.W_alpha

        temp = 0.18
        logits = (scores - float(np.max(scores))) / temp
        exp_l = np.exp(np.clip(logits, -50.0, 0.0))
        probs = 100.0 * (exp_l / float(np.sum(exp_l)))

        ordem = np.argsort(-scores)
        melhor_idx = int(ordem[0])
        d_melhor = float(min_dist_por_classe[melhor_idx])

        if d_melhor > LIMIAR_CONFIANCA_DIST:
            fator = float(np.exp(-(d_melhor - LIMIAR_CONFIANCA_DIST) * 1.4))
            probs = probs * fator

        ranking = [
            (self.labels[int(c)], float(probs[int(c)]), float(min_dist_por_classe[int(c)]))
            for c in ordem
        ]
        return ranking[0][0], ranking[0][1], ranking, ranking[0][2]

    def avaliar_loocv(self) -> tuple[float, int, int, np.ndarray, list[tuple[str, int, float]]]:
        """
        LOOCV analítico em bloco ( complemento de Schur / Woodbury ) estritamente sem vazamento:
        - Inverte `A = K W + reg I` UMA ÚNICA VEZ (~0.3s mesmo para 800 sequências).
        - Para cada exemplo real `i`, remove simultaneamente o bloco `S` contendo `i` e todas
          as suas cópias de data augmentation (`source_id == sid`), resolvendo apenas um
          sistema minúsculo de tamanho |S|x|S| (5x5) por exemplo!
        """
        real_indices = np.where(self.is_real)[0]
        n_cls = len(self.labels)
        cm = np.zeros((n_cls, n_cls), dtype=int)
        if len(real_indices) < 2 or n_cls < 2:
            return 0.0, 0, len(real_indices), cm, []

        m = len(self.y)
        K = np.exp(-self.gamma * (self.D ** 2))
        Y_oh = np.eye(n_cls, dtype=float)[self.y]
        counts = np.bincount(self.y, minlength=n_cls).astype(float)
        peso_tipo = np.where(self.is_real, 1.0, 0.65)
        sw = peso_tipo / np.maximum(counts[self.y], 1.0)

        A = K * sw[None, :] + KRR_REG * np.eye(m, dtype=float)
        B_inv = np.linalg.inv(A)
        alpha_full = B_inv @ Y_oh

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
            # Solução exata com alpha[idx_grp] forçado a zero: scores(idx_real) = Y[idx_real] - z[pos_real]
            z = np.linalg.solve(B_inv[np.ix_(idx_grp, idx_grp)], alpha_full[idx_grp])
            scores = Y_oh[idx_real] - z[pos_real]
            pred = int(np.argmax(scores))
            cm[c_true, pred] += 1

            if pred == c_true:
                acertos += 1
            else:
                same_real = np.where((self.y == c_true) & mask & self.is_real)[0]
                d_self = float(np.min(self.D[idx_real, same_real])) if len(same_real) > 0 else 9.9
                idx_na_classe = int(np.sum((self.y[:idx_real] == c_true) & self.is_real[:idx_real]))
                outliers.append((self.labels[c_true], idx_na_classe, d_self))

        outliers.sort(key=lambda x: -x[2])
        total_eval = int(np.sum(cm))
        acc = (100.0 * acertos / total_eval) if total_eval > 0 else 0.0
        return acc, acertos, total_eval, cm, outliers


# =============================================================================
# Persistência de dados brutos (CSV) e templates (JSON)
# =============================================================================

def salvar_bruto_letra(
    letra: str,
    t_arr: np.ndarray,
    a_arr: np.ndarray,
    g_arr: np.ndarray,
    bias_g: np.ndarray | None = None,
    pasta: str = PASTA_DADOS_LETRAS,
) -> str:
    """Salva gravação bruta de 1 letra em CSV com timestamps relativos começando em 0."""
    os.makedirs(pasta, exist_ok=True)
    existentes = glob.glob(os.path.join(pasta, f"{letra}_*.csv"))
    nums: list[int] = []
    for p in existentes:
        base = os.path.splitext(os.path.basename(p))[0]
        partes = base.rsplit("_", 1)
        if len(partes) == 2 and partes[1].isdigit():
            nums.append(int(partes[1]))
    prox = (max(nums) + 1) if nums else 1
    caminho = os.path.join(pasta, f"{letra}_{prox:03d}.csv")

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
        r = csv.DictReader(f)
        for row in r:
            t_list.append(float(row["t_s"]))
            a_list.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
            g_list.append([float(row["gx"]), float(row["gy"]), float(row["gz"])])
    return np.asarray(t_list, dtype=float), np.asarray(a_list, dtype=float), np.asarray(g_list, dtype=float)


def carregar_base_bruta(
    pasta: str | list[str] = PASTA_DADOS_LETRAS,
    caminho_cache: str = ARQUIVO_CACHE_ASSINATURAS,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[str]]]:
    """
    Lê todos os CSVs brutos de letras em `pasta` (uma pasta ou lista de pastas) com cache
    incremental em disco: arquivos cujo (chave_relativa, mtime_ns, tamanho) não mudaram
    não precisam ser relidos do Google Drive.
    """
    templates: dict[str, list[np.ndarray]] = {}
    arquivos: dict[str, list[str]] = {}
    pastas = [pasta] if isinstance(pasta, str) else list(pasta)
    pastas_validas = [p for p in pastas if p and os.path.isdir(p)]
    if not pastas_validas:
        return templates, arquivos

    # Carrega cache existente de assinaturas por arquivo
    cache_sigs: dict[tuple[str, int, int], np.ndarray] = {}
    if caminho_cache and os.path.exists(caminho_cache):
        try:
            with np.load(caminho_cache, allow_pickle=False) as z:
                if str(z["versao"]) == VERSAO_CACHE:
                    nomes_c = z["nomes"].tolist()
                    mtimes_c = z["mtimes"].tolist()
                    sizes_c = z["sizes"].tolist()
                    sigs_c = z["sigs"].astype(float)
                    for nm, mt, sz, sg in zip(nomes_c, mtimes_c, sizes_c, sigs_c):
                        cache_sigs[(str(nm), int(mt), int(sz))] = sg
        except Exception:
            cache_sigs = {}

    entradas = []
    vistos: set[str] = set()
    for p_dir in pastas_validas:
        with os.scandir(p_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.lower().endswith(".csv"):
                    abs_path = os.path.abspath(entry.path)
                    if abs_path in vistos:
                        continue
                    vistos.add(abs_path)
                    st = entry.stat()
                    chave_nome = os.path.relpath(abs_path, PASTA_DADOS_BRUTOS).replace("\\", "/")
                    entradas.append((chave_nome, entry.name, abs_path, int(st.st_mtime_ns), int(st.st_size)))
    entradas.sort(key=lambda x: x[0])

    mudou = False
    novos_nomes: list[str] = []
    novos_mtimes: list[int] = []
    novos_sizes: list[int] = []
    novos_sigs: list[np.ndarray] = []

    for chave_nome, nome_arq, caminho, mtime_ns, size_b in entradas:
        base = os.path.splitext(nome_arq)[0]
        partes = base.rsplit("_", 1)
        if not partes:
            continue
        letra = partes[0].upper()
        if len(letra) != 1 or not letra.isalnum():
            continue

        chave = (chave_nome, mtime_ns, size_b)
        sig = cache_sigs.get(chave)
        if sig is None:
            try:
                t_arr, a_arr, g_arr = carregar_csv_bruto(caminho)
                if len(t_arr) < 12:
                    continue
                sig = preprocessar_bruto(t_arr, a_arr, g_arr, bias_g_local=None, n_pontos=N_PONTOS).astype(np.float32).astype(float)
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
        l1 = " ".join(itens[:meio])
        l2 = " ".join(itens[meio:])
        return f"Base [{len(itens)} letras, {total} ex.]: {l1}\n{l2}"
    return f"Base ({total} ex.): " + "  ".join(itens)


def imprimir_relatorio_loocv(modelo: ClassificadorCaneta) -> str:
    if len(modelo.labels) < 2:
        return ""
    acc, hits, total, cm, outliers = modelo.avaliar_loocv()
    modo_aug = "COM augmentation físico" if modelo.usar_augmentation else "sem augmentation"
    print(f"\n=== Validação Cruzada (LOOCV sem vazamento | {modo_aug}): {hits}/{total} ({acc:.1f}%) ===")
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
