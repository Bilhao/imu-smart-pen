# App de escrita de palavras com leitura em voz alta (pt-PT).
# Uso: python Projeto/main.py --usuario rafael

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
    estimar_bias_local,
    preprocessar_bruto,
    resolver_caminhos_usuario,
)

JANELA_AMOSTRAS = 400
TEMPO_CALIBRACAO = 1.5
INTERVALO_UI_MS = 35
VOZ_PT = "pt-PT-RaquelNeural"
PASTA_CACHE_VOZ = os.path.join(PASTA_MODELOS, "cache_voz_pt")


class LocutorVoz:
    """Síntese de voz Neural em Português de Portugal (edge-tts + pygame + cache MP3)."""

    def __init__(self) -> None:
        self.ativo = True
        self.disponivel = False
        self._fila: queue.Queue[str | None] = queue.Queue()
        self._pronto = threading.Event()
        self._thread = threading.Thread(target=self._loop_voz, daemon=True)
        self._thread.start()
        self._pronto.wait(timeout=3.0)

    def falar(self, texto: str) -> None:
        limpo = texto.strip()
        if self.ativo and self.disponivel and limpo:
            self._fila.put(limpo.lower())

    def alternar_mudo(self) -> bool:
        self.ativo = not self.ativo
        if not self.ativo:
            try:
                import pygame
                if pygame.mixer.get_init():
                    pygame.mixer.music.stop()
            except Exception:
                pass
        return self.ativo

    def fechar(self) -> None:
        self._fila.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _caminho_mp3(self, texto: str) -> str:
        os.makedirs(PASTA_CACHE_VOZ, exist_ok=True)
        chave = hashlib.sha1(f"{VOZ_PT}|{texto}".encode("utf-8")).hexdigest()[:16]
        seguro = "".join(c for c in texto[:18] if c.isalnum()) or "fala"
        return os.path.join(PASTA_CACHE_VOZ, f"{VOZ_PT}_{seguro}_{chave}.mp3")

    def _loop_voz(self) -> None:
        try:
            import edge_tts
            import pygame
            pygame.mixer.init(frequency=24000, channels=1, buffer=512)
            loop = asyncio.new_event_loop()
            self.disponivel = True
        except Exception:
            self._pronto.set()
            return

        self._pronto.set()
        try:
            while True:
                item = self._fila.get()
                if item is None:
                    break
                while not self._fila.empty():
                    prox = self._fila.get_nowait()
                    if prox is None:
                        return
                    item = prox
                if not self.ativo:
                    continue

                mp3_path = self._caminho_mp3(item)
                try:
                    if not (os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 256):
                        tmp = mp3_path + ".tmp"
                        loop.run_until_complete(edge_tts.Communicate(item, voice=VOZ_PT).save(tmp))
                        os.replace(tmp, mp3_path)
                    pygame.mixer.music.load(mp3_path)
                    pygame.mixer.music.play()
                except Exception:
                    pass
        finally:
            try:
                pygame.mixer.music.stop()
                pygame.mixer.quit()
            except Exception:
                pass
            loop.close()


class AplicacaoEscritaPalavras:
    """Interface gráfica para escrita de palavras letra a letra com a Caneta IMU."""

    def __init__(
        self,
        root: tk.Tk,
        leitor: LeitorSerialIMU,
        modelo: ClassificadorCaneta,
        g0: np.ndarray,
        bias_g: np.ndarray,
        locutor: LocutorVoz,
        usuario: str,
    ) -> None:
        self.root = root
        self.leitor = leitor
        self.modelo = modelo
        self.locutor = locutor
        self.g0 = g0.copy()
        self.bias_g = bias_g.copy()
        self.bias_g_local = bias_g.copy()

        self.root.title(f"Caneta IMU [{usuario}] — Escrita de Palavras")
        self.root.geometry("1380x830")
        self.root.minsize(1120, 700)
        self.root.configure(bg="#f4f6f9")

        self._seg_lock = threading.Lock()
        self.gravando = False
        self._seg_t: list[float] = []
        self._seg_a: list[list[float]] = []
        self._seg_g: list[list[float]] = []
        self._recentes_gyr: deque[list[float]] = deque(maxlen=160)

        self.palavras_concluidas: list[str] = []
        self.palavra_atual: list[str] = []

        self.dados_plot = {k: deque([0.0] * JANELA_AMOSTRAS, maxlen=JANELA_AMOSTRAS) for k in ("ax", "ay", "az", "gx", "gy", "gz")}
        self._x_idx = np.arange(JANELA_AMOSTRAS, dtype=float)
        self._bg_acc = self._bg_gyr = None
        self._precisa_full_draw = True
        self._ultimo_status_hz = 0.0

        self._construir_interface()
        self._configurar_graficos()
        self._vincular_eventos()

        self.leitor.definir_callback(self._on_amostra_serial)
        self._atualizar_visor_texto()
        self._loop_interface()

    def _construir_interface(self) -> None:
        painel_topo = tk.Frame(self.root, bg="#ffffff", bd=1, relief="solid", padx=18, pady=10)
        painel_topo.pack(side="top", fill="x", padx=14, pady=(12, 6))

        linha_status = tk.Frame(painel_topo, bg="#ffffff")
        linha_status.pack(fill="x")

        self.lbl_badge = tk.Label(
            linha_status, text="PRONTO PARA ESCREVER", font=("Segoe UI", 10, "bold"),
            fg="#137333", bg="#e6f4ea", padx=10, pady=3,
        )
        self.lbl_badge.pack(side="left")

        self.btn_voz = tk.Button(
            linha_status, text=self._texto_botao_voz(), command=self.acao_alternar_voz,
            font=("Segoe UI", 9, "bold"), fg="#1a73e8", bg="#e8f0fe",
            relief="flat", padx=8, pady=2, cursor="hand2", takefocus=0,
        )
        self.btn_voz.pack(side="right", padx=(10, 0))

        n_cls = len(self.modelo.labels)
        n_ex = int(np.sum(self.modelo.is_real)) if len(self.modelo.is_real) else 0
        self.lbl_info = tk.Label(
            linha_status, text=f"Modelo: {n_cls} letras ({n_ex} ex.) | F5: Ler | F2: Calibrar | DEL: Limpar",
            font=("Segoe UI", 9), fg="#5f6368", bg="#ffffff",
        )
        self.lbl_info.pack(side="right")

        linha_texto = tk.Frame(painel_topo, bg="#ffffff", pady=4)
        linha_texto.pack(fill="x")
        tk.Label(linha_texto, text="TEXTO:", font=("Segoe UI", 12, "bold"), fg="#5f6368", bg="#ffffff").pack(side="left", anchor="nw", padx=(0, 10), pady=4)

        scroll_texto = tk.Scrollbar(linha_texto, orient="vertical", takefocus=0)
        scroll_texto.pack(side="right", fill="y")

        self.txt_visor = tk.Text(
            linha_texto, height=2, wrap="word", font=("Consolas", 22, "bold"),
            fg="#202124", bg="#ffffff", relief="flat", bd=0, highlightthickness=0,
            padx=4, pady=2, state="disabled", cursor="arrow", takefocus=0,
            yscrollcommand=scroll_texto.set,
        )
        self.txt_visor.tag_configure("atual", foreground="#1a73e8", background="#e8f0fe")
        self.txt_visor.pack(side="left", fill="x", expand=True)
        scroll_texto.configure(command=self.txt_visor.yview)

        painel_botoes = tk.Frame(self.root, bg="#f4f6f9", pady=8)
        painel_botoes.pack(side="bottom", fill="x", padx=14, pady=(4, 10))
        for col in range(3):
            painel_botoes.columnconfigure(col, weight=1)

        estilo_btn = dict(font=("Segoe UI", 12, "bold"), fg="#ffffff", activeforeground="#ffffff", relief="flat", padx=16, pady=11, cursor="hand2", takefocus=0)
        self.btn_letra = tk.Button(painel_botoes, text="Escrever / Avançar Letra  [ESPAÇO]", command=self.acao_alternar_letra, bg="#1a73e8", activebackground="#1557b0", **estilo_btn)
        self.btn_letra.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        tk.Button(painel_botoes, text="Concluir Palavra  [ENTER]", command=self.acao_concluir_palavra, bg="#1e8e3e", activebackground="#137333", **estilo_btn).grid(row=0, column=1, sticky="ew", padx=8)
        tk.Button(painel_botoes, text="Refazer Última Letra  [BACKSPACE]", command=self.acao_refazer_letra, bg="#e37400", activebackground="#b06000", **estilo_btn).grid(row=0, column=2, sticky="ew", padx=(8, 0))

        painel_centro = tk.Frame(self.root, bg="#ffffff", bd=1, relief="solid")
        painel_centro.pack(side="top", fill="both", expand=True, padx=14, pady=4)

        self.fig = Figure(figsize=(13.2, 6.0), dpi=100, facecolor="#ffffff")
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], wspace=0.24, hspace=0.36)
        self.ax_acc = self.fig.add_subplot(gs[0, 0])
        self.ax_gyr = self.fig.add_subplot(gs[1, 0], sharex=self.ax_acc)
        self.ax_out = self.fig.add_subplot(gs[0, 1])
        self.ax_cls = self.fig.add_subplot(gs[1, 1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=painel_centro)
        self.canvas.get_tk_widget().configure(takefocus=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _configurar_graficos(self) -> None:
        self.linhas_acc = {k: self.ax_acc.plot(self._x_idx, self.dados_plot[k], label=k, lw=1.25)[0] for k in ("ax", "ay", "az")}
        self.ax_acc.set_title("1. Aceleração ao Vivo (g)", fontsize=10.5, fontweight="bold")
        self.ax_acc.set_xlim(0, JANELA_AMOSTRAS - 1)
        self.ax_acc.set_ylim(-2.5, 2.5)
        self.ax_acc.set_ylabel("Aceleração (g)")
        self.ax_acc.grid(True, alpha=0.3)
        self.ax_acc.legend(loc="upper right", ncol=3, fontsize=8)

        self.linhas_gyr = {k: self.ax_gyr.plot(self._x_idx, self.dados_plot[k], label=k, lw=1.25)[0] for k in ("gx", "gy", "gz")}
        self.ax_gyr.set_title("2. Rotação ao Vivo (deg/s)", fontsize=10.5, fontweight="bold")
        self.ax_gyr.set_xlim(0, JANELA_AMOSTRAS - 1)
        self.ax_gyr.set_ylim(-250, 250)
        self.ax_gyr.set_xlabel("Amostras recentes")
        self.ax_gyr.set_ylabel("Vel. angular (deg/s)")
        self.ax_gyr.grid(True, alpha=0.3)
        self.ax_gyr.legend(loc="upper right", ncol=3, fontsize=8)

        for ln in (*self.linhas_acc.values(), *self.linhas_gyr.values()):
            ln.set_animated(True)

        self._desenhar_paineis_vazios()

    def _vincular_eventos(self) -> None:
        self.canvas.mpl_connect("resize_event", self._on_resize)
        atalhos = {
            "<KeyPress-space>": self.acao_alternar_letra,
            "<Return>": self.acao_concluir_palavra,
            "<BackSpace>": self.acao_refazer_letra,
            "<Escape>": self.acao_cancelar_captura,
            "<F2>": self.acao_recalibrar,
            "<F5>": self.acao_ler_frase,
            "<F6>": self.acao_alternar_voz,
            "<Delete>": self.acao_limpar_tudo,
        }
        for tecla, fn in atalhos.items():
            self.root.bind(tecla, lambda _e, f=fn: (f(), "break")[1])
        self.root.protocol("WM_DELETE_WINDOW", self.fechar)

    def _on_amostra_serial(self, am: AmostraIMU) -> None:
        with self._seg_lock:
            if self.gravando:
                self._seg_t.append(am.t_s)
                self._seg_a.append([am.ax, am.ay, am.az])
                self._seg_g.append([am.gx, am.gy, am.gz])

    def _on_resize(self, _event) -> None:
        self._bg_acc = self._bg_gyr = None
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
        for ax, bg, linhas in ((self.ax_acc, self._bg_acc, self.linhas_acc), (self.ax_gyr, self._bg_gyr, self.linhas_gyr)):
            self.canvas.restore_region(bg)
            for ln in linhas.values():
                ax.draw_artist(ln)
            self.canvas.blit(ax.bbox)

    def _desenhar_paineis_vazios(self) -> None:
        self.ax_out.clear()
        self.ax_out.set_title("3. Sinal Filtrado da Letra", fontsize=10.5, fontweight="bold")
        self.ax_out.text(0.5, 0.5, "O sinal processado da letra aparecerá aqui.", ha="center", va="center", color="#5f6368", transform=self.ax_out.transAxes)
        self.ax_out.set_xticks([])
        self.ax_out.set_yticks([])

        self.ax_cls.clear()
        self.ax_cls.set_title("4. Letra Reconhecida", fontsize=10.5, fontweight="bold")
        self.ax_cls.text(0.5, 0.5, "[ESPAÇO] grava letra | [ENTER] conclui palavra | [BACKSPACE] refaz", ha="center", va="center", color="#5f6368", transform=self.ax_cls.transAxes)
        self.ax_cls.set_xticks([])
        self.ax_cls.set_yticks([])
        self._precisa_full_draw = True

    def _desenhar_sinal_saida(self, assinatura: np.ndarray, letra: str, dur: float, n_pts: int) -> None:
        self.ax_out.clear()
        t_norm = np.linspace(0.0, 1.0, len(assinatura))
        for c, (cor, nome) in enumerate(zip(("#aecbfa", "#f6aea9", "#a8dab5"), ("ax_w", "ay_w", "az_w"))):
            self.ax_out.plot(t_norm, assinatura[:, c], color=cor, ls="--", lw=1.1, label=nome)
        for c, (cor, nome) in enumerate(zip(("#1a73e8", "#d93025", "#1e8e3e"), ("gx_w", "gy_w", "gz_w"))):
            self.ax_out.plot(t_norm, assinatura[:, 3 + c], color=cor, lw=1.6, label=nome)
        self.ax_out.set_title(f"3. Sinal Filtrado — '{letra}' ({dur:.2f}s)", fontsize=10.2, fontweight="bold")
        self.ax_out.set_xlim(0.0, 1.0)
        self.ax_out.set_xlabel("Tempo normalizado (0 a 1)")
        self.ax_out.set_ylabel("Amplitude norm.")
        self.ax_out.grid(True, alpha=0.3)
        self.ax_out.legend(loc="upper right", ncol=3, fontsize=7.5)
        self._precisa_full_draw = True

    def _desenhar_classificacao(self, letra: str, conf: float, ranking: list[tuple[str, float, float]], dist: float) -> None:
        self.ax_cls.clear()
        top = ranking[:5]
        letras = [r[0] for r in top][::-1]
        probs = [r[1] for r in top][::-1]
        dists = [r[2] for r in top][::-1]
        cor = "#1e8e3e" if conf >= 65.0 else ("#e37400" if conf >= 40.0 else "#5f6368")
        barras = self.ax_cls.barh(letras, probs, color=["#bdc1c6"] * (len(top) - 1) + [cor], height=0.58)
        self.ax_cls.set_xlim(0, 145)
        self.ax_cls.set_xlabel("Confiança (%)")
        self.ax_cls.set_title(f"4. Letra: '{letra}' ({conf:.1f}%)", fontsize=10.2, fontweight="bold", color=cor)
        self.ax_cls.grid(True, axis="x", alpha=0.3)
        for barra, p, d in zip(barras, probs, dists):
            self.ax_cls.text(min(p + 2.0, 102.0), barra.get_y() + barra.get_height() / 2, f"{p:.0f}% (d={d:.2f})", va="center", fontsize=8.8)
        self.ax_cls.text(0.88, 0.50, letra, ha="center", va="center", fontsize=50, fontweight="bold", color=cor, transform=self.ax_cls.transAxes, bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f9fa", edgecolor=cor, lw=1.8))
        self._precisa_full_draw = True

    def _atualizar_visor_texto(self) -> None:
        frase = " ".join(self.palavras_concluidas)
        atual = "".join(self.palavra_atual) + ("*" if self.gravando else "_")
        self.txt_visor.configure(state="normal")
        self.txt_visor.delete("1.0", "end")
        if frase:
            self.txt_visor.insert("end", frase + " ")
        self.txt_visor.insert("end", f" {atual} ", "atual")
        self.txt_visor.see("end")
        self.txt_visor.configure(state="disabled")

    def _definir_status(self, texto: str, fg: str, bg: str) -> None:
        self.lbl_badge.configure(text=texto, fg=fg, bg=bg)

    def _texto_botao_voz(self) -> str:
        if not self.locutor.disponivel:
            return "Voz indisponível"
        return "Voz pt-PT (F6)" if self.locutor.ativo else "Voz muda (F6)"

    def acao_alternar_letra(self) -> None:
        if not self.gravando:
            self.bias_g_local = estimar_bias_local(self._recentes_gyr, self.bias_g)
            with self._seg_lock:
                self._seg_t, self._seg_a, self._seg_g = [], [], []
                self.gravando = True
            self.btn_letra.configure(text="Finalizar Letra  [ESPAÇO]", bg="#d93025", activebackground="#a50e0e")
            self._definir_status("GRAVANDO LETRA... carregue ESPAÇO ao terminar", "#c5221f", "#fce8e6")
            self._atualizar_visor_texto()
            return

        with self._seg_lock:
            self.gravando = False
            seg_t, seg_a, seg_g = list(self._seg_t), list(self._seg_a), list(self._seg_g)
        self.btn_letra.configure(text="Escrever / Avançar Letra  [ESPAÇO]", bg="#1a73e8", activebackground="#1557b0")

        if len(seg_t) < 16 or not self.modelo.labels:
            msg = "Modelo vazio" if not self.modelo.labels else f"Captura muito curta ({len(seg_t)} pts)"
            self._definir_status(msg, "#b06000", "#fef7e0")
            self._atualizar_visor_texto()
            return

        t_arr, a_arr, g_arr = np.asarray(seg_t, float), np.asarray(seg_a, float), np.asarray(seg_g, float)
        dur = float(t_arr[-1] - t_arr[0])
        assinatura = preprocessar_bruto(t_arr, a_arr, g_arr, bias_g_local=self.bias_g_local, n_pontos=N_PONTOS)
        letra, conf, ranking, dist = self.modelo.classificar(assinatura)

        self.palavra_atual.append(letra)
        self._atualizar_visor_texto()
        self._desenhar_sinal_saida(assinatura, letra, dur, len(seg_t))
        self._desenhar_classificacao(letra, conf, ranking, dist)

        if dist > LIMIAR_CONFIANCA_DIST and conf < 40.0:
            self._definir_status(f"Baixa confiança em '{letra}' ({conf:.0f}%) — BACKSPACE refaz", "#b06000", "#fef7e0")
        else:
            self._definir_status(f"Letra '{letra}' ({conf:.1f}%) — ESPAÇO próxima | ENTER conclui", "#137333", "#e6f4ea")

    def acao_concluir_palavra(self) -> None:
        if self.gravando:
            self.acao_cancelar_captura()
            return
        if not self.palavra_atual:
            return
        palavra = "".join(self.palavra_atual)
        self.palavras_concluidas.append(palavra)
        self.palavra_atual.clear()
        self._atualizar_visor_texto()
        self.locutor.falar(palavra)
        self._definir_status(f"Palavra '{palavra}' concluída", "#137333", "#e6f4ea")

    def acao_refazer_letra(self) -> None:
        if self.gravando:
            self.acao_cancelar_captura()
            return
        if self.palavra_atual:
            removida = self.palavra_atual.pop()
            self._definir_status(f"Letra '{removida}' removida", "#b06000", "#fef7e0")
        elif self.palavras_concluidas:
            self.palavra_atual = list(self.palavras_concluidas.pop())
            self._definir_status("Última palavra reaberta", "#b06000", "#fef7e0")
        self._atualizar_visor_texto()

    def acao_cancelar_captura(self) -> None:
        if self.gravando:
            with self._seg_lock:
                self.gravando = False
                self._seg_t.clear(); self._seg_a.clear(); self._seg_g.clear()
            self.btn_letra.configure(text="Escrever / Avançar Letra  [ESPAÇO]", bg="#1a73e8", activebackground="#1557b0")
            self._atualizar_visor_texto()
            self._definir_status("Captura cancelada", "#5f6368", "#f1f3f4")

    def acao_ler_frase(self) -> None:
        partes = list(self.palavras_concluidas) + (["".join(self.palavra_atual)] if self.palavra_atual else [])
        frase = " ".join(partes)
        if frase:
            self.locutor.falar(frase)
            self._definir_status(f"Lendo: '{frase}'", "#1a73e8", "#e8f0fe")

    def acao_alternar_voz(self) -> None:
        if not self.locutor.disponivel:
            return
        ativo = self.locutor.alternar_mudo()
        self.btn_voz.configure(text=self._texto_botao_voz(), fg="#1a73e8" if ativo else "#5f6368", bg="#e8f0fe" if ativo else "#f1f3f4")

    def acao_limpar_tudo(self) -> None:
        self.acao_cancelar_captura()
        self.palavras_concluidas.clear()
        self.palavra_atual.clear()
        self._atualizar_visor_texto()
        self._desenhar_paineis_vazios()
        self._definir_status("Texto limpo", "#137333", "#e6f4ea")

    def acao_recalibrar(self) -> None:
        if self.gravando:
            return
        self._definir_status("Calibrando IMU (mantenha parada)...", "#b06000", "#fef7e0")
        self.root.update_idletasks()
        self.g0, self.bias_g, fs = self.leitor.calibrar(TEMPO_CALIBRACAO)
        self._definir_status(f"Recalibrado (~{fs:.0f} Hz)", "#137333", "#e6f4ea")

    def _loop_interface(self) -> None:
        lote = self.leitor.drenar()
        b0, b1, b2 = float(self.bias_g[0]), float(self.bias_g[1]), float(self.bias_g[2])
        for am in lote:
            self._recentes_gyr.append([am.gx, am.gy, am.gz])
            self.dados_plot["ax"].append(am.ax); self.dados_plot["ay"].append(am.ay); self.dados_plot["az"].append(am.az)
            self.dados_plot["gx"].append(am.gx - b0); self.dados_plot["gy"].append(am.gy - b1); self.dados_plot["gz"].append(am.gz - b2)

        agora = time.perf_counter()
        if agora - self._ultimo_status_hz >= 2.0:
            self.lbl_info.configure(
                text=f"Taxa: {self.leitor.taxa_hz_estimada:.0f} Hz | Modelo: {len(self.modelo.labels)} letras | F5: Ler | F2: Calibrar | DEL: Limpar"
            )
            self._ultimo_status_hz = agora

        if self._precisa_full_draw or lote:
            for k, ln in (*self.linhas_acc.items(), *self.linhas_gyr.items()):
                ln.set_ydata(np.fromiter(self.dados_plot[k], dtype=float, count=JANELA_AMOSTRAS))
            if self._precisa_full_draw:
                self._redesenhar_completo()
            else:
                self._desenhar_curvas_blit()

        self.root.after(INTERVALO_UI_MS, self._loop_interface)

    def fechar(self) -> None:
        self.leitor.definir_callback(None)
        self.leitor.fechar()
        self.locutor.fechar()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Caneta IMU — Escrita de Palavras")
    parser.add_argument("--usuario", default="todos", help="Usuário em dados/brutos/<usuario>/ (ou 'todos')")
    args = parser.parse_args()

    usuario_ativo, pastas_leitura, _, cache_sig, cache_dtw = resolver_caminhos_usuario(args.usuario)
    t0 = time.perf_counter()
    templates, _ = carregar_base_bruta(pastas_leitura, caminho_cache=cache_sig)
    modelo = ClassificadorCaneta(usar_augmentation=True)
    if templates:
        modelo.ajustar(templates, usar_cache=True, caminho_cache=cache_dtw)
    print(f"Modelo [{usuario_ativo}] pronto em {(time.perf_counter() - t0) * 1e3:.0f} ms ({len(modelo.labels)} letras).")

    locutor = LocutorVoz()
    leitor = LeitorSerialIMU()
    leitor.iniciar()
    print(f"Conectando em {leitor.porta}... mantenha a caneta PARADA ({TEMPO_CALIBRACAO:.1f}s)...")
    if leitor.aguardar_primeira_amostra(timeout=8.0):
        g0, bias_g, fs_cal = leitor.calibrar(TEMPO_CALIBRACAO)
        print(f"Calibração OK (~{fs_cal:.0f} Hz) | bias_g={np.round(bias_g, 2)} dps")
    else:
        print("Aviso: nenhuma amostra recebida em 8s.")
        g0, bias_g = np.array([0.0, 0.0, 1.0]), np.zeros(3)

    root = tk.Tk()
    AplicacaoEscritaPalavras(root, leitor, modelo, g0, bias_g, locutor, usuario_ativo)
    root.mainloop()


if __name__ == "__main__":
    main()
