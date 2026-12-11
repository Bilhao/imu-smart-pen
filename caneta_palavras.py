"""
Caneta IMU — Interface de Escrita de Palavras (Apresentação de Bioinstrumentação).

Arquivo independente (não altera o `caneta.py` de treino individual).
Reúne em uma única janela fluida (Tkinter + Matplotlib com Blitting):
  1. Visor em destaque da PALAVRA ATUAL e das PALAVRAS CONCLUÍDAS.
  2. Quatro gráficos científicos simultâneos:
     - Acelerômetro bruto ao vivo (g)
     - Giroscópio ao vivo compensado de bias (°/s)
     - Sinal de saída processado da escrita (World-6D: filtragem Butterworth + fusão Mahony)
     - Classificação da letra e ranking de confiança (DTW-KRR)
  3. Três botões principais de operação (clicáveis ou via teclado):
     - [ESPAÇO]    Iniciar / Avançar Letra (inicia captura; no 2º toque classifica e anexa à palavra)
     - [ENTER]     Concluir Palavra (pronuncia a palavra em voz alta e avança para a próxima)
     - [BACKSPACE] Refazer Letra (remove a última letra caso classifique errado, ou cancela captura)
  4. Síntese de voz Neural em Português de Portugal (pt-PT-RaquelNeural / pt-PT-DuarteNeural):
     - Usa `edge-tts` + `pygame.mixer` em thread dedicada com cache local em disco (reprodução
       instantânea mesmo offline para palavras já sintetizadas, com fallback SAPI se sem rede).
     - [ENTER] pronuncia a palavra concluída | [F5] lê a frase | [F6] mudo | [F7] troca Raquel/Duarte.

Uso:
  python Projeto/caneta_palavras.py --porta COM10
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import queue
import threading
import time
import tkinter as tk
from collections import deque

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from imu_pipeline import (
    LIMIAR_CONFIANCA_DIST,
    N_PONTOS,
    PASTA_MODELOS,
    AmostraIMU,
    ClassificadorCaneta,
    LeitorSerialIMU,
    carregar_base_bruta,
    preprocessar_bruto,
    resolver_caminhos_usuario,
)

PORTA_PADRAO = "COM10"
BAUD_PADRAO = 115200
JANELA_AMOSTRAS = 400           # Janela deslizante leve (~2.5 s a 160 Hz / 1.0 s a 400 Hz)
TEMPO_CALIBRACAO = 1.5
INTERVALO_UI_MS = 35            # ~28 FPS via loop nativo do Tkinter (sem travar eventos)
PASTA_CACHE_VOZ = os.path.join(PASTA_MODELOS, "cache_voz_pt")
VOZES_PT_NEURAL = {
    "raquel": ("pt-PT-RaquelNeural", "Raquel Neural (pt-PT)"),
    "duarte": ("pt-PT-DuarteNeural", "Duarte Neural (pt-PT)"),
}


class LocutorVoz:
    """
    Sintetizador de voz Neural em Português Europeu (pt-PT) via `edge-tts` + `pygame.mixer`.
    - Executa em thread dedicada para nunca bloquear os gráficos ou botões.
    - Guarda automaticamente cada palavra em cache MP3 (`modelos/cache_voz_pt/`) para que
      palavras repetidas toquem instantaneamente (< 5 ms) mesmo sem internet.
    - Caso não haja internet numa palavra inédita, faz fallback automático para SAPI local.
    """

    def __init__(self, ativo: bool = True, chave_voz: str = "raquel") -> None:
        self.ativo: bool = ativo
        self.disponivel: bool = False
        self._chaves = list(VOZES_PT_NEURAL.keys())
        self._idx_voz = self._chaves.index(chave_voz) if chave_voz in VOZES_PT_NEURAL else 0
        self.voz_id, self.nome_voz = VOZES_PT_NEURAL[self._chaves[self._idx_voz]]

        self._fila: queue.Queue[str | None] = queue.Queue()
        self._pronto_evt = threading.Event()
        self._mixer_ok = False
        self._edge_ok = False
        self._thread = threading.Thread(target=self._loop_voz, name="LocutorVozNeural", daemon=True)
        self._thread.start()
        self._pronto_evt.wait(timeout=3.0)

    def falar(self, texto: str) -> None:
        texto_limpo = texto.strip()
        if not self.ativo or not self.disponivel or not texto_limpo:
            return
        # Minúsculas evitam que palavras em MAIÚSCULAS sejam soletradas como siglas
        self._fila.put(texto_limpo.lower())

    def alternar_mudo(self) -> bool:
        self.ativo = not self.ativo
        if not self.ativo and self._mixer_ok:
            try:
                import pygame
                if pygame.mixer.get_init():
                    pygame.mixer.music.stop()
            except Exception:
                pass
        return self.ativo

    def alternar_voz_pt(self) -> str:
        self._idx_voz = (self._idx_voz + 1) % len(self._chaves)
        self.voz_id, self.nome_voz = VOZES_PT_NEURAL[self._chaves[self._idx_voz]]
        return self.nome_voz

    def fechar(self) -> None:
        self._fila.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _caminho_cache_mp3(self, voz_id: str, texto: str) -> str:
        os.makedirs(PASTA_CACHE_VOZ, exist_ok=True)
        chave = hashlib.sha1(f"{voz_id}|{texto}".encode("utf-8")).hexdigest()[:16]
        seguro = "".join(c for c in texto[:18] if c.isalnum()) or "fala"
        return os.path.join(PASTA_CACHE_VOZ, f"{voz_id}_{seguro}_{chave}.mp3")

    @staticmethod
    async def _gerar_mp3_neural(texto: str, voz_id: str, destino: str) -> None:
        import edge_tts

        tmp = destino + ".tmp"
        comm = edge_tts.Communicate(texto, voice=voz_id, rate="+0%")
        await comm.save(tmp)
        os.replace(tmp, destino)

    @staticmethod
    def _iniciar_sapi_fallback():
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            sp = win32com.client.Dispatch("SAPI.SpVoice")
            # Prioriza 816 (pt-PT) antes de 416 (pt-BR)
            escolhido = None
            try:
                cat = win32com.client.Dispatch("SAPI.SpObjectTokenCategory")
                cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
                tokens = list(cat.EnumerateTokens())
                for lang_alvo in ("816", "416"):
                    for tk_v in tokens:
                        if str(tk_v.GetAttribute("Language") or "").lower() == lang_alvo:
                            escolhido = tk_v
                            break
                    if escolhido is not None:
                        break
            except Exception:
                pass
            if escolhido is not None:
                sp.Voice = escolhido
            return pythoncom, sp
        except Exception:
            return None, None

    def _loop_voz(self) -> None:
        pygame_mod = None
        loop_async = None
        try:
            import pygame as _pygame
            pygame_mod = _pygame
            pygame_mod.mixer.init(frequency=24000, channels=1, buffer=512)
            self._mixer_ok = True
        except Exception:
            self._mixer_ok = False

        try:
            import edge_tts as _  # noqa: F401
            self._edge_ok = True
            loop_async = asyncio.new_event_loop()
        except Exception:
            self._edge_ok = False

        pythoncom, sp_fallback = self._iniciar_sapi_fallback()
        self.disponivel = (self._mixer_ok and self._edge_ok) or (sp_fallback is not None)
        if not (self._mixer_ok and self._edge_ok) and sp_fallback is not None:
            self.nome_voz = "SAPI Offline"
        self._pronto_evt.set()

        if not self.disponivel:
            if pythoncom is not None:
                pythoncom.CoUninitialize()
            return

        try:
            while True:
                item = self._fila.get()
                if item is None:
                    break
                # Se houver vários pedidos acumulados, mantém apenas o mais recente
                encerrar = False
                while not self._fila.empty():
                    prox = self._fila.get_nowait()
                    if prox is None:
                        encerrar = True
                        break
                    item = prox
                if encerrar:
                    break
                if not self.ativo:
                    continue

                tocou_neural = False
                if self._mixer_ok and self._edge_ok and loop_async is not None:
                    voz_id = self.voz_id
                    mp3_path = self._caminho_cache_mp3(voz_id, item)
                    try:
                        if not (os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 256):
                            loop_async.run_until_complete(self._gerar_mp3_neural(item, voz_id, mp3_path))
                        pygame_mod.mixer.music.load(mp3_path)
                        pygame_mod.mixer.music.play()
                        tocou_neural = True
                    except Exception:
                        tocou_neural = False

                if not tocou_neural and sp_fallback is not None:
                    try:
                        sp_fallback.Speak(item, 3)
                    except Exception:
                        pass
        finally:
            if self._mixer_ok and pygame_mod is not None:
                try:
                    pygame_mod.mixer.music.stop()
                    pygame_mod.mixer.quit()
                except Exception:
                    pass
            if loop_async is not None:
                loop_async.close()
            if sp_fallback is not None:
                try:
                    sp_fallback.Speak("", 2)
                except Exception:
                    pass
            if pythoncom is not None:
                pythoncom.CoUninitialize()


class AplicacaoEscritaPalavras:
    """Interface gráfica otimizada para escrita de palavras letra a letra com a Caneta IMU."""

    def __init__(
        self,
        root: tk.Tk,
        leitor: LeitorSerialIMU | None,
        modelo: ClassificadorCaneta,
        g0_inicial: np.ndarray,
        bias_g_inicial: np.ndarray,
        locutor: LocutorVoz | None = None,
        usuario_label: str = "todos",
    ) -> None:
        self.root = root
        self.leitor = leitor
        self.modelo = modelo
        self.locutor = locutor
        self.usuario_label = usuario_label

        self.root.title(
            f"Caneta Instrumentada IMU [{usuario_label}] — Escrita de Palavras (Bioinstrumentação)"
        )
        self.root.geometry("1380x830")
        self.root.minsize(1120, 700)
        self.root.configure(bg="#f4f6f9")

        # Estado de aquisição e construção de texto
        self._seg_lock = threading.Lock()
        self.gravando: bool = False
        self.g0: np.ndarray = g0_inicial.copy()
        self.bias_g: np.ndarray = bias_g_inicial.copy()
        self.bias_g_local: np.ndarray = bias_g_inicial.copy()

        self._seg_t: list[float] = []
        self._seg_a: list[list[float]] = []
        self._seg_g: list[list[float]] = []
        self._recentes_gyr: deque[list[float]] = deque(maxlen=160)

        self.palavras_concluidas: list[str] = []
        self.palavra_atual: list[str] = []

        self.dados_plot = {
            k: deque([0.0] * JANELA_AMOSTRAS, maxlen=JANELA_AMOSTRAS)
            for k in ("ax", "ay", "az", "gx", "gy", "gz")
        }
        self._x_idx = np.arange(JANELA_AMOSTRAS, dtype=float)
        self._bg_acc = None
        self._bg_gyr = None
        self._precisa_full_draw: bool = True
        self._ultimo_status_hz: float = 0.0

        self._construir_interface()
        self._configurar_graficos()
        self._vincular_eventos()

        if self.leitor is not None:
            self.leitor.definir_callback(self._on_amostra_serial)

        self._atualizar_visor_texto()
        self._loop_interface()

    # -------------------------------------------------------------------------
    # Construção de Layout (Cabeçalho de Palavras + 4 Gráficos + 3 Botões Base)
    # -------------------------------------------------------------------------

    def _construir_interface(self) -> None:
        # 1. Painel superior: Estado do sensor + Frase e Palavra Atual
        painel_topo = tk.Frame(self.root, bg="#ffffff", bd=1, relief="solid", padx=18, pady=10)
        painel_topo.pack(side="top", fill="x", padx=14, pady=(12, 6))

        linha_status = tk.Frame(painel_topo, bg="#ffffff")
        linha_status.pack(fill="x")

        self.lbl_badge_status = tk.Label(
            linha_status,
            text="● PRONTO PARA ESCREVER",
            font=("Segoe UI", 10, "bold"),
            fg="#137333",
            bg="#e6f4ea",
            padx=10,
            pady=3,
        )
        self.lbl_badge_status.pack(side="left")

        n_classes = len(self.modelo.labels)
        n_reais = int(np.sum(self.modelo.is_real)) if len(self.modelo.is_real) else 0
        self.btn_voz_topo = tk.Button(
            linha_status,
            text=self._texto_botao_voz(),
            command=self.acao_alternar_voz,
            font=("Segoe UI", 9, "bold"),
            fg="#1a73e8",
            bg="#e8f0fe",
            activebackground="#d2e3fc",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            takefocus=0,
        )
        self.btn_voz_topo.pack(side="right", padx=(10, 0))

        self.lbl_info_sensor = tk.Label(
            linha_status,
            text=f"Modelo: {n_classes} letras ({n_reais} ex.)  |  F5: Ler frase  |  F2: Calibrar  |  DEL: Limpar",
            font=("Segoe UI", 9),
            fg="#5f6368",
            bg="#ffffff",
        )
        self.lbl_info_sensor.pack(side="right")

        linha_texto = tk.Frame(painel_topo, bg="#ffffff", pady=6)
        linha_texto.pack(fill="x")

        tk.Label(
            linha_texto,
            text="TEXTO:",
            font=("Segoe UI", 12, "bold"),
            fg="#5f6368",
            bg="#ffffff",
        ).pack(side="left", padx=(0, 10))

        self.lbl_frase_concluida = tk.Label(
            linha_texto,
            text="",
            font=("Consolas", 24, "bold"),
            fg="#202124",
            bg="#ffffff",
        )
        self.lbl_frase_concluida.pack(side="left")

        self.lbl_palavra_atual = tk.Label(
            linha_texto,
            text="_",
            font=("Consolas", 26, "bold"),
            fg="#1a73e8",
            bg="#e8f0fe",
            padx=10,
            pady=2,
        )
        self.lbl_palavra_atual.pack(side="left", padx=(4, 0))

        # 2. Painel inferior: Os 3 botões principais de operação (empacotado antes do canvas expandir)
        painel_botoes = tk.Frame(self.root, bg="#f4f6f9", pady=8)
        painel_botoes.pack(side="bottom", fill="x", padx=14, pady=(4, 10))
        painel_botoes.columnconfigure(0, weight=1)
        painel_botoes.columnconfigure(1, weight=1)
        painel_botoes.columnconfigure(2, weight=1)

        # takefocus=0 impede que o foco do botão dispare clique duplicado ao apertar ESPAÇO
        self.btn_letra = tk.Button(
            painel_botoes,
            text="▶  Escrever / Avançar Letra   [ ESPAÇO ]",
            command=self.acao_alternar_letra,
            font=("Segoe UI", 12, "bold"),
            fg="#ffffff",
            bg="#1a73e8",
            activebackground="#1557b0",
            activeforeground="#ffffff",
            relief="flat",
            padx=16,
            pady=11,
            cursor="hand2",
            takefocus=0,
        )
        self.btn_letra.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.btn_palavra = tk.Button(
            painel_botoes,
            text="✓  Concluir Palavra (Espaço)   [ ENTER ]",
            command=self.acao_concluir_palavra,
            font=("Segoe UI", 12, "bold"),
            fg="#ffffff",
            bg="#1e8e3e",
            activebackground="#137333",
            activeforeground="#ffffff",
            relief="flat",
            padx=16,
            pady=11,
            cursor="hand2",
            takefocus=0,
        )
        self.btn_palavra.grid(row=0, column=1, sticky="ew", padx=8)

        self.btn_refazer = tk.Button(
            painel_botoes,
            text="↺  Refazer Última Letra   [ BACKSPACE ]",
            command=self.acao_refazer_letra,
            font=("Segoe UI", 12, "bold"),
            fg="#ffffff",
            bg="#e37400",
            activebackground="#b06000",
            activeforeground="#ffffff",
            relief="flat",
            padx=16,
            pady=11,
            cursor="hand2",
            takefocus=0,
        )
        self.btn_refazer.grid(row=0, column=2, sticky="ew", padx=(8, 0))

        # 3. Área central: Figura Matplotlib com os 4 gráficos
        painel_centro = tk.Frame(self.root, bg="#ffffff", bd=1, relief="solid")
        painel_centro.pack(side="top", fill="both", expand=True, padx=14, pady=4)

        self.fig = Figure(figsize=(13.2, 6.0), dpi=100, facecolor="#ffffff")
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0], wspace=0.24, hspace=0.36)
        self.ax_acc = self.fig.add_subplot(gs[0, 0])
        self.ax_gyr = self.fig.add_subplot(gs[1, 0], sharex=self.ax_acc)
        self.ax_out = self.fig.add_subplot(gs[0, 1])
        self.ax_cls = self.fig.add_subplot(gs[1, 1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=painel_centro)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(takefocus=0)
        self.canvas_widget.pack(fill="both", expand=True)

    def _configurar_graficos(self) -> None:
        # Gráfico 1: Acelerômetro ao vivo
        self.linhas_acc = {
            k: self.ax_acc.plot(self._x_idx, self.dados_plot[k], label=k, lw=1.25)[0]
            for k in ("ax", "ay", "az")
        }
        self.ax_acc.set_title("1. Acelerômetro Bruto ao Vivo (g)", fontsize=10.5, fontweight="bold")
        self.ax_acc.set_xlim(0, JANELA_AMOSTRAS - 1)
        self.ax_acc.set_ylim(-2.5, 2.5)
        self.ax_acc.set_ylabel("Acel. (g)")
        self.ax_acc.grid(True, alpha=0.3)
        self.ax_acc.legend(loc="upper right", ncol=3, fontsize=8)

        # Gráfico 2: Giroscópio ao vivo
        self.linhas_gyr = {
            k: self.ax_gyr.plot(self._x_idx, self.dados_plot[k], label=k, lw=1.25)[0]
            for k in ("gx", "gy", "gz")
        }
        self.ax_gyr.set_title("2. Giroscópio sem Bias ao Vivo (°/s)", fontsize=10.5, fontweight="bold")
        self.ax_gyr.set_xlim(0, JANELA_AMOSTRAS - 1)
        self.ax_gyr.set_ylim(-250, 250)
        self.ax_gyr.set_xlabel("Amostras recentes")
        self.ax_gyr.set_ylabel("Vel. ang. (°/s)")
        self.ax_gyr.grid(True, alpha=0.3)
        self.ax_gyr.legend(loc="upper right", ncol=3, fontsize=8)

        # Ativa Blitting nas 6 curvas em tempo real (após criar as legendas)
        for ln in self.linhas_acc.values():
            ln.set_animated(True)
        for ln in self.linhas_gyr.values():
            ln.set_animated(True)

        # Gráfico 3 (Sinal de saída da escrita) e Gráfico 4 (Classificação) iniciais
        self._desenhar_saida_vazia()
        self._desenhar_classificacao_vazia()

    def _vincular_eventos(self) -> None:
        self.canvas.mpl_connect("resize_event", self._on_resize)
        self.root.bind("<KeyPress-space>", lambda _e: self._atalho(self.acao_alternar_letra))
        self.root.bind("<Return>", lambda _e: self._atalho(self.acao_concluir_palavra))
        self.root.bind("<BackSpace>", lambda _e: self._atalho(self.acao_refazer_letra))
        self.root.bind("<Escape>", lambda _e: self._atalho(self.acao_cancelar_captura))
        self.root.bind("<F2>", lambda _e: self._atalho(self.acao_recalibrar))
        self.root.bind("<F5>", lambda _e: self._atalho(self.acao_ler_frase))
        self.root.bind("<F6>", lambda _e: self._atalho(self.acao_alternar_voz))
        self.root.bind("<F7>", lambda _e: self._atalho(self.acao_trocar_locutor_pt))
        self.root.bind("<Delete>", lambda _e: self._atalho(self.acao_limpar_tudo))
        self.root.protocol("WM_DELETE_WINDOW", self.fechar)

    def _atalho(self, fn) -> str:
        fn()
        return "break"

    # -------------------------------------------------------------------------
    # Callback da Thread Serial e Renderização com Blitting
    # -------------------------------------------------------------------------

    def _on_amostra_serial(self, am: AmostraIMU) -> None:
        with self._seg_lock:
            if self.gravando:
                self._seg_t.append(am.t_s)
                self._seg_a.append([am.ax, am.ay, am.az])
                self._seg_g.append([am.gx, am.gy, am.gz])

    def _on_resize(self, _event) -> None:
        self._bg_acc = None
        self._bg_gyr = None
        self._precisa_full_draw = True

    def _redesenhar_completo(self) -> None:
        self._precisa_full_draw = False
        self.canvas.draw()
        self._bg_acc = self.canvas.copy_from_bbox(self.ax_acc.bbox)
        self._bg_gyr = self.canvas.copy_from_bbox(self.ax_gyr.bbox)
        self._desenhar_curvas_blit()

    def _desenhar_curvas_blit(self) -> None:
        if self._bg_acc is None or self._bg_gyr is None:
            self._redesenhar_completo()
            return
        self.canvas.restore_region(self._bg_acc)
        for ln in self.linhas_acc.values():
            self.ax_acc.draw_artist(ln)
        self.canvas.blit(self.ax_acc.bbox)

        self.canvas.restore_region(self._bg_gyr)
        for ln in self.linhas_gyr.values():
            self.ax_gyr.draw_artist(ln)
        self.canvas.blit(self.ax_gyr.bbox)

    # -------------------------------------------------------------------------
    # Painéis de Saída da Escrita (Gráfico 3) e Classificação (Gráfico 4)
    # -------------------------------------------------------------------------

    def _desenhar_saida_vazia(self) -> None:
        self.ax_out.clear()
        self.ax_out.set_title("3. Sinal de Saída da Escrita (World-6D Filtrado)", fontsize=10.5, fontweight="bold")
        self.ax_out.text(
            0.5, 0.5,
            "O sinal condicionado da letra escrita\n(após Butterworth 18 Hz + Fusão Mahony + Normalização RMS)\naparecerá aqui após cada captura.",
            ha="center", va="center", color="#5f6368", fontsize=9.2, transform=self.ax_out.transAxes,
        )
        self.ax_out.set_xticks([])
        self.ax_out.set_yticks([])
        self._precisa_full_draw = True

    def _desenhar_sinal_saida(self, assinatura: np.ndarray, letra: str, dur: float, n_pts: int) -> None:
        self.ax_out.clear()
        t_norm = np.linspace(0.0, 1.0, len(assinatura))
        cores_a = ("#aecbfa", "#f6aea9", "#a8dab5")
        cores_g = ("#1a73e8", "#d93025", "#1e8e3e")
        nomes_a = ("ax_lin", "ay_lin", "az_lin")
        nomes_g = ("gx_mundo", "gy_mundo", "gz_mundo")

        for c in range(3):
            self.ax_out.plot(t_norm, assinatura[:, c], color=cores_a[c], ls="--", lw=1.1, label=nomes_a[c])
        for c in range(3):
            self.ax_out.plot(t_norm, assinatura[:, 3 + c], color=cores_g[c], ls="-", lw=1.6, label=nomes_g[c])

        self.ax_out.set_title(
            f"3. Sinal de Saída da Escrita — '{letra}' ({dur:.2f}s, {n_pts} amostras brutas)",
            fontsize=10.2, fontweight="bold",
        )
        self.ax_out.set_xlim(0.0, 1.0)
        self.ax_out.set_xlabel("Tempo normalizado do traço [0 → 1]")
        self.ax_out.set_ylabel("Amplitude RMS norm.")
        self.ax_out.grid(True, alpha=0.3)
        self.ax_out.legend(loc="upper right", ncol=3, fontsize=7.5)
        self._precisa_full_draw = True

    def _desenhar_classificacao_vazia(self) -> None:
        self.ax_cls.clear()
        self.ax_cls.set_title("4. Classificação da Letra (DTW-KRR)", fontsize=10.5, fontweight="bold")
        self.ax_cls.text(
            0.5, 0.5,
            "Use [ ESPAÇO ] para iniciar e finalizar cada letra,\n[ ENTER ] para concluir a palavra e [ BACKSPACE ] para refazer.",
            ha="center", va="center", color="#5f6368", fontsize=9.2, transform=self.ax_cls.transAxes,
        )
        self.ax_cls.set_xticks([])
        self.ax_cls.set_yticks([])
        self._precisa_full_draw = True

    def _desenhar_classificacao(
        self,
        letra: str,
        conf: float,
        ranking: list[tuple[str, float, float]],
        dist: float,
    ) -> None:
        self.ax_cls.clear()
        top = ranking[:5]
        letras = [item[0] for item in top][::-1]
        probs = [item[1] for item in top][::-1]
        dists = [item[2] for item in top][::-1]

        cor_vencedora = "#1e8e3e" if conf >= 65.0 else ("#e37400" if conf >= 40.0 else "#5f6368")
        cores = ["#bdc1c6"] * (len(top) - 1) + [cor_vencedora]

        barras = self.ax_cls.barh(letras, probs, color=cores, height=0.58)
        self.ax_cls.set_xlim(0, 145)
        self.ax_cls.set_xlabel("Confiança estimada (%)")
        self.ax_cls.set_title(
            f"4. Classificação: '{letra}' ({conf:.1f}% | Dist. DTW = {dist:.2f})",
            fontsize=10.2, fontweight="bold", color=cor_vencedora,
        )
        self.ax_cls.grid(True, axis="x", alpha=0.3)

        for barra, p, d in zip(barras, probs, dists):
            self.ax_cls.text(
                min(p + 2.0, 102.0),
                barra.get_y() + barra.get_height() / 2,
                f"{p:.0f}% (d={d:.2f})",
                va="center", fontsize=8.8,
            )

        # Destaque grande da letra reconhecida no canto direito do painel 4
        self.ax_cls.text(
            0.88, 0.50, letra,
            ha="center", va="center", fontsize=50, fontweight="bold", color=cor_vencedora,
            transform=self.ax_cls.transAxes,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f9fa", edgecolor=cor_vencedora, lw=1.8),
        )
        self._precisa_full_draw = True

    # -------------------------------------------------------------------------
    # Visor de Palavras e Ações dos 3 Botões Principais
    # -------------------------------------------------------------------------

    def _atualizar_visor_texto(self) -> None:
        frase = " ".join(self.palavras_concluidas)
        if frase:
            frase += " "
        self.lbl_frase_concluida.configure(text=frase)

        atual = "".join(self.palavra_atual)
        self.lbl_palavra_atual.configure(text=(atual + "_") if not self.gravando else (atual + "●"))

    def _definir_status(self, texto: str, fg: str, bg: str) -> None:
        self.lbl_badge_status.configure(text=texto, fg=fg, bg=bg)

    def acao_alternar_letra(self) -> None:
        """Botão 1 [ESPAÇO]: inicia gravação da letra ou finaliza, classifica e avança na palavra."""
        if not self.gravando:
            if len(self._recentes_gyr) >= 40:
                g_rec = np.asarray(list(self._recentes_gyr)[: len(self._recentes_gyr) // 2], dtype=float)
                if float(np.max(np.std(g_rec, axis=0))) < 10.0:
                    self.bias_g_local = np.mean(g_rec, axis=0)
                else:
                    self.bias_g_local = self.bias_g.copy()
            else:
                self.bias_g_local = self.bias_g.copy()

            with self._seg_lock:
                self._seg_t = []
                self._seg_a = []
                self._seg_g = []
                self.gravando = True

            self.btn_letra.configure(
                text="■  Finalizar e Classificar Letra   [ ESPAÇO ]",
                bg="#d93025", activebackground="#a50e0e",
            )
            self._definir_status("● GRAVANDO LETRA... escreva e aperte ESPAÇO", "#c5221f", "#fce8e6")
            self._atualizar_visor_texto()
        else:
            with self._seg_lock:
                self.gravando = False
                seg_t = list(self._seg_t)
                seg_a = list(self._seg_a)
                seg_g = list(self._seg_g)

            self.btn_letra.configure(
                text="▶  Escrever / Avançar Letra   [ ESPAÇO ]",
                bg="#1a73e8", activebackground="#1557b0",
            )

            n_pts = len(seg_t)
            if n_pts < 16:
                self._definir_status(f"⚠ Captura muito curta ({n_pts} pts) — tente novamente", "#b06000", "#fef7e0")
                self._atualizar_visor_texto()
                return

            if not self.modelo.labels:
                self._definir_status("⚠ Modelo vazio — treine letras antes no caneta.py", "#b06000", "#fef7e0")
                self._atualizar_visor_texto()
                return

            t_arr = np.asarray(seg_t, dtype=float)
            a_arr = np.asarray(seg_a, dtype=float)
            g_arr = np.asarray(seg_g, dtype=float)
            dur = float(t_arr[-1] - t_arr[0])

            assinatura = preprocessar_bruto(
                t_arr, a_arr, g_arr, bias_g_local=self.bias_g_local, n_pontos=N_PONTOS
            )
            letra, conf, ranking, dist = self.modelo.classificar(assinatura)

            self.palavra_atual.append(letra)
            self._atualizar_visor_texto()
            self._desenhar_sinal_saida(assinatura, letra, dur, n_pts)
            self._desenhar_classificacao(letra, conf, ranking, dist)

            if dist > LIMIAR_CONFIANCA_DIST and conf < 40.0:
                self._definir_status(
                    f"⚠ Baixa confiança em '{letra}' ({conf:.0f}%) — use BACKSPACE se quiser refazer",
                    "#b06000", "#fef7e0",
                )
            else:
                self._definir_status(
                    f"✓ Letra '{letra}' adicionada ({conf:.1f}%) — ESPAÇO p/ próxima ou ENTER p/ concluir palavra",
                    "#137333", "#e6f4ea",
                )

    def _texto_botao_voz(self) -> str:
        if self.locutor is None or not self.locutor.disponivel:
            return "🔇 Voz indisponível"
        curto = "Raquel PT" if "Raquel" in self.locutor.nome_voz else ("Duarte PT" if "Duarte" in self.locutor.nome_voz else self.locutor.nome_voz)
        return f"🔊 {curto} (F6 mudo | F7 voz)" if self.locutor.ativo else f"🔇 Muda — {curto} (F6)"

    def acao_alternar_voz(self) -> None:
        if self.locutor is None or not self.locutor.disponivel:
            return
        ativo = self.locutor.alternar_mudo()
        self.btn_voz_topo.configure(
            text=self._texto_botao_voz(),
            fg="#1a73e8" if ativo else "#5f6368",
            bg="#e8f0fe" if ativo else "#f1f3f4",
        )

    def acao_trocar_locutor_pt(self) -> None:
        if self.locutor is None or not self.locutor.disponivel:
            return
        nome = self.locutor.alternar_voz_pt()
        self.btn_voz_topo.configure(text=self._texto_botao_voz())
        self._definir_status(f"🔊 Voz alterada para: {nome}", "#1a73e8", "#e8f0fe")

    def acao_ler_frase(self) -> None:
        """Atalho [F5]: lê em voz alta todas as palavras concluídas + palavra atual."""
        partes = list(self.palavras_concluidas)
        if self.palavra_atual:
            partes.append("".join(self.palavra_atual))
        frase = " ".join(partes)
        if frase and self.locutor is not None:
            self.locutor.falar(frase)
            self._definir_status(f"🔊 Lendo em voz alta: '{frase}'", "#1a73e8", "#e8f0fe")

    def acao_concluir_palavra(self) -> None:
        """Botão 2 [ENTER]: fecha a palavra atual, pronuncia em voz alta e inicia nova palavra."""
        if self.gravando:
            self.acao_cancelar_captura()
            return
        if not self.palavra_atual:
            self._definir_status("Escreva ao menos uma letra antes de concluir a palavra", "#5f6368", "#f1f3f4")
            return

        palavra = "".join(self.palavra_atual)
        self.palavras_concluidas.append(palavra)
        self.palavra_atual.clear()
        self._atualizar_visor_texto()
        if self.locutor is not None:
            self.locutor.falar(palavra)
        self._definir_status(f"🔊 Palavra '{palavra}' concluída! Pronto para a próxima palavra", "#137333", "#e6f4ea")

    def acao_refazer_letra(self) -> None:
        """Botão 3 [BACKSPACE]: cancela captura em andamento ou apaga a última letra classificada."""
        if self.gravando:
            self.acao_cancelar_captura()
            return

        if self.palavra_atual:
            removida = self.palavra_atual.pop()
            self._atualizar_visor_texto()
            self._definir_status(
                f"↺ Letra '{removida}' removida — aperte ESPAÇO para escrevê-la novamente",
                "#b06000", "#fef7e0",
            )
        elif self.palavras_concluidas:
            # Reabre a última palavra concluída caso o usuário aperte Backspace logo após Enter
            ultima_palavra = self.palavras_concluidas.pop()
            self.palavra_atual = list(ultima_palavra)
            self._atualizar_visor_texto()
            self._definir_status(
                f"↺ Palavra '{ultima_palavra}' reaberta para edição",
                "#b06000", "#fef7e0",
            )
        else:
            self._definir_status("Nenhuma letra para refazer", "#5f6368", "#f1f3f4")

    def acao_cancelar_captura(self) -> None:
        if self.gravando:
            with self._seg_lock:
                self.gravando = False
                self._seg_t.clear()
                self._seg_a.clear()
                self._seg_g.clear()
            self.btn_letra.configure(
                text="▶  Escrever / Avançar Letra   [ ESPAÇO ]",
                bg="#1a73e8", activebackground="#1557b0",
            )
            self._atualizar_visor_texto()
            self._definir_status("Captura cancelada", "#5f6368", "#f1f3f4")

    def acao_limpar_tudo(self) -> None:
        if self.gravando:
            self.acao_cancelar_captura()
        self.palavras_concluidas.clear()
        self.palavra_atual.clear()
        self._atualizar_visor_texto()
        self._desenhar_saida_vazia()
        self._desenhar_classificacao_vazia()
        self._definir_status("Texto limpo — pronto para escrever", "#137333", "#e6f4ea")

    def acao_recalibrar(self) -> None:
        if self.leitor is None or self.gravando:
            return
        self._definir_status("Calibrando IMU (mantenha a caneta PARADA)...", "#b06000", "#fef7e0")
        self.root.update_idletasks()
        g0_n, bias_n, fs_n = self.leitor.calibrar(TEMPO_CALIBRACAO)
        self.g0 = g0_n
        self.bias_g = bias_n
        self._definir_status(f"✓ Sensor recalibrado (~{fs_n:.0f} Hz)", "#137333", "#e6f4ea")

    # -------------------------------------------------------------------------
    # Loop Periódico Não-Bloqueante (Tkinter `after`)
    # -------------------------------------------------------------------------

    def _loop_interface(self) -> None:
        novos = False
        if self.leitor is not None:
            lote = self.leitor.drenar()
            novos = bool(lote)
            b0, b1, b2 = float(self.bias_g[0]), float(self.bias_g[1]), float(self.bias_g[2])
            for am in lote:
                self._recentes_gyr.append([am.gx, am.gy, am.gz])
                self.dados_plot["ax"].append(am.ax)
                self.dados_plot["ay"].append(am.ay)
                self.dados_plot["az"].append(am.az)
                self.dados_plot["gx"].append(am.gx - b0)
                self.dados_plot["gy"].append(am.gy - b1)
                self.dados_plot["gz"].append(am.gz - b2)

            agora = time.perf_counter()
            if agora - self._ultimo_status_hz >= 2.0:
                hz = self.leitor.taxa_hz_estimada
                ts_origem = "MCU micros()" if self.leitor.usa_timestamp_mcu else "PC clock"
                n_cls = len(self.modelo.labels)
                self.lbl_info_sensor.configure(
                    text=f"Taxa: {hz:.0f} Hz ({ts_origem})  |  Modelo: {n_cls} letras  |  F5: Ler frase  |  F2: Calibrar  |  DEL: Limpar"
                )
                self._ultimo_status_hz = agora

        if self._precisa_full_draw:
            for k, ln in self.linhas_acc.items():
                ln.set_ydata(np.fromiter(self.dados_plot[k], dtype=float, count=JANELA_AMOSTRAS))
            for k, ln in self.linhas_gyr.items():
                ln.set_ydata(np.fromiter(self.dados_plot[k], dtype=float, count=JANELA_AMOSTRAS))
            self._redesenhar_completo()
        elif novos:
            for k, ln in self.linhas_acc.items():
                ln.set_ydata(np.fromiter(self.dados_plot[k], dtype=float, count=JANELA_AMOSTRAS))
            for k, ln in self.linhas_gyr.items():
                ln.set_ydata(np.fromiter(self.dados_plot[k], dtype=float, count=JANELA_AMOSTRAS))
            self._desenhar_curvas_blit()

        self.root.after(INTERVALO_UI_MS, self._loop_interface)

    def fechar(self) -> None:
        if self.leitor is not None:
            self.leitor.definir_callback(None)
            self.leitor.fechar()
        if self.locutor is not None:
            self.locutor.fechar()
        self.root.destroy()


def carregar_modelo_pronto(
    usuario: str = "todos",
    sem_aug: bool = False,
) -> tuple[ClassificadorCaneta, str]:
    """Carrega rapidamente o modelo World-6D do usuário (ou 'todos') com cache isolado em disco."""
    usuario_ativo, pastas_leitura, _, cache_sig, cache_dtw = resolver_caminhos_usuario(usuario)
    templates, _ = carregar_base_bruta(pastas_leitura, caminho_cache=cache_sig)
    modelo = ClassificadorCaneta(usar_augmentation=not sem_aug)
    if templates:
        modelo.ajustar(templates, usar_cache=True, caminho_cache=cache_dtw)
    return modelo, usuario_ativo


def main() -> None:
    parser = argparse.ArgumentParser(description="Caneta IMU — Escrita de Palavras (Apresentação)")
    parser.add_argument("--porta", default=PORTA_PADRAO, help=f"Porta serial (padrão: {PORTA_PADRAO})")
    parser.add_argument("--baud", type=int, default=BAUD_PADRAO, help=f"Baud rate (padrão: {BAUD_PADRAO})")
    parser.add_argument(
        "--usuario",
        default="todos",
        help="Base de usuário em dados/brutos/<usuario>/ (ex.: rafael, goncalo, ou 'todos')",
    )
    parser.add_argument("--sem-aug", action="store_true", help="Desativa data augmentation físico")
    parser.add_argument("--voz", choices=("raquel", "duarte"), default="raquel", help="Voz neural pt-PT (raquel ou duarte)")
    parser.add_argument("--sem-voz", action="store_true", help="Inicia com leitura em voz alta desativada")
    parser.add_argument("--offline", action="store_true", help="Abre a interface sem conectar ao Arduino")
    args = parser.parse_args()

    print(f"Carregando modelo treinado [{args.usuario}]...")
    t0 = time.perf_counter()
    modelo, usuario_ativo = carregar_modelo_pronto(
        usuario=args.usuario, sem_aug=args.sem_aug
    )
    print(f"Modelo [{usuario_ativo}] pronto em {(time.perf_counter() - t0)*1e3:.0f} ms ({len(modelo.labels)} letras).")

    locutor = LocutorVoz(ativo=not args.sem_voz, chave_voz=args.voz)
    if locutor.disponivel:
        print(f"Síntese de voz ativa: {locutor.nome_voz}")

    leitor: LeitorSerialIMU | None = None
    g0 = np.array([0.0, 0.0, 1.0])
    bias_g = np.zeros(3)

    if not args.offline:
        leitor = LeitorSerialIMU(args.porta, args.baud)
        leitor.iniciar()
        print(f"Conectando em {args.porta}... mantenha a caneta PARADA para calibração ({TEMPO_CALIBRACAO:.1f}s)...")
        if leitor.aguardar_primeira_amostra(timeout=8.0):
            g0, bias_g, fs_cal = leitor.calibrar(TEMPO_CALIBRACAO)
            print(f"Calibração OK (~{fs_cal:.0f} Hz) | bias_g={np.round(bias_g, 2)} dps")
        else:
            print("Aviso: sem dados na porta serial em 8s. Abrindo interface mesmo assim.")

    root = tk.Tk()
    AplicacaoEscritaPalavras(
        root, leitor, modelo, g0, bias_g, locutor=locutor, usuario_label=usuario_ativo
    )
    root.mainloop()


if __name__ == "__main__":
    main()
