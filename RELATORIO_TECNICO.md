# Relatório Técnico Completo — Caneta Instrumentada com IMU para Reconhecimento de Escrita em Tempo Real

**Unidade Curricular:** Fundamentos de Bioinstrumentação — Licenciatura em Engenharia Biomédica (LEBiom, IST)  
**Âmbito do Documento:** Documentação técnica e científica integral do sistema, explicando em detalhe o hardware, a engenharia de aquisição a 400 Hz, o condicionamento digital de sinais, a fusão sensorial por quatérnios, os algoritmos de classificação *Multi-Kernel DTW-KRR*, as otimizações de tempo real, a interface de escrita com voz neural e os resultados experimentais multi-utilizador.

---

## 1. Visão Geral da Arquitetura do Sistema

Um sistema de bioinstrumentação para análise de movimento fino da mão (escrita manuscrita) é composto por uma **cadeia de medição e decisão em tempo real**. Cada bloco resolve um problema físico ou computacional específico — desde a conversão do movimento mecânico em grandeza elétrica até à classificação da letra e síntese de voz.

```mermaid
flowchart TB
    subgraph HW["1. Hardware & Firmware (Arduino Nano 33 BLE + BMI270)"]
        A1["Movimento Biomecânico\n(Escrita no Papel)"] --> A2["Transdutor MEMS 6-DoF\nAccel ±4g | Gyro ±2000 dps\nODR = 400 Hz"]
        A2 --> A3["I²C Fast Mode 400 kHz\nPoll 1B STATUS -> Burst 12B"]
        A3 --> A4["Subtracção Offset Gyro\n+ Pacote Binário 18 B\n0xAA55 + micros()"]
    end

    subgraph ACQ["2. Aquisição Assíncrona (imu_pipeline.py)"]
        A4 -->|USB CDC| B1["Thread Dedicada\nLeitorSerialIMU"]
        B1 --> B2["Sincronismo Duplo 0xAA55\nUnpack <HI6h + Escala Física"]
        B2 --> B3["Calibração Estática (1,5s)\n+ Bias Adaptativo Pré-Traço"]
    end

    subgraph DSP["3. Condicionamento Digital & Fusão Sensorial (World-6D)"]
        B3 --> C1["Grade Uniforme 200 Hz\n(Interpolação Linear)"]
        C1 --> C2["Butterworth 3ª Ordem\nPassa-Baixa 18 Hz (filtfilt)"]
        C2 --> C3["Filtro Mahony (Quatérnios)\nRemoção de Gravidade -> World-6D"]
        C3 --> C4["Recorte por Energia (80 ms)\n+ Reamostragem 48 pts + RMS 3D"]
    end

    subgraph ML["4. Classificação Multi-Kernel DTW-KRR"]
        C4 --> D1["Separação de 3 Canais\nacc (3D) | gyr (3D) | dω/du (3D)\n+ Rampa 0,85 -> 1,15"]
        D1 --> D2["3 Matrizes DTW em Lote\nBLAS float32 + Antidiagonais\n(Sakoe-Chiba w=18 + 8% Direto)"]
        D2 --> D3["Kernel RBF Multi-Sensor\nK = exp(-γg Dg² - γd Dd² - γa Da²)"]
        D3 --> D4["Kernel Ridge Balanceado\nSoftmax Calibrado -> Letra + Conf."]
    end

    subgraph UI["5. Aplicações & Saída"]
        D4 --> E1["caneta.py\nTreino + LOOCV + Blitting"]
        D4 --> E2["caneta_palavras.py\nEscrita de Palavras + 4 Gráficos"]
        E2 --> E3["LocutorVoz (edge-tts)\nVoz Neural pt-PT + Cache MP3"]
    end
```

### Estrutura dos Ficheiros (`Projeto/`)

| Ficheiro | Responsabilidade na Arquitetura |
| :--- | :--- |
| `arduino/caneta_imu/caneta_imu.ino` | Firmware embarcado no nRF52840 (Nano 33 BLE Rev2): configura o BMI270 a `400 Hz`, calibra o *bias* inicial do giroscópio, lê acelerômetro e giroscópio por *burst* I²C otimizado e transmite pacotes binários de `18 bytes`. |
| `imu_pipeline.py` | **Núcleo do sistema:** thread de aquisição binária sem perdas, condicionamento de sinal (`200 Hz` + Butterworth `18 Hz` + Mahony), *data augmentation* físico por rotação, motor DTW vetorizado em BLAS, classificador *Multi-Kernel KRR*, LOOCV analítico de Schur/Woodbury, gestão multi-utilizador e caches `.npz`. |
| `caneta.py` | **Aplicação de treino e teste de letras:** captura manual por `ESPAÇO`, gráficos ao vivo com *Blitting*, gravação dos CSVs brutos em `dados/brutos/<usuario>/letras/`, atualização incremental $O(M)$ e validação LOOCV em tempo real. |
| `caneta_palavras.py` | **Aplicação principal de apresentação:** escrita de palavras completas letra a letra, 4 gráficos científicos simultâneos (acelerômetro bruto, giroscópio compensado, assinatura `World-6D` filtrada e ranking DTW-KRR) e leitura em voz alta neural `pt-PT`. |
| `treinar_modelo.py` | **Auditoria e avaliação offline:** verifica taxa real e buracos temporais nos CSVs, executa ablação por sensor (`D_acc`, `D_gyr`, `D_dgyr`, fusão), imprime matriz de confusão e exporta gráficos PNG em `resultados/`. |
| `registrar_sinal.py` | **Gravador de laboratório:** regista sinais brutos contínuos com marcas de evento (`AR`, `PAPEL`, `TOQUE`) para caracterização metrológica. |

### Organização Multi-Utilizador dos Dados e Caches
```text
Projeto/
├── dados/brutos/
│   ├── goncalo/letras/   (A_001.csv, A_002.csv, ...)
│   ├── maria/letras/
│   └── rafael/letras/
├── modelos/
│   ├── cache_assinaturas_<usuario>_world6d.npz   (assinaturas World-6D por ficheiro)
│   ├── cache_dtw_<usuario>_world6d.npz           (matrizes D_acc, D_gyr, D_dgyr)
│   └── cache_voz_pt/                             (áudios MP3 pt-PT já sintetizados)
└── resultados/
    ├── matriz_confusao_<usuario>.png
    └── importancia_sensores_<usuario>.png
```
Cada utilizador tem a sua própria pasta e os seus próprios caches `.npz` (a chave de cache usa o caminho relativo + `mtime_ns` + tamanho em bytes, impedindo colisões entre `goncalo/letras/A_001.csv` e `maria/letras/A_001.csv`). O modo `--usuario todos` agrega automaticamente todos os utilizadores existentes em modo somente-leitura.

---

## 2. Transdução MEMS e Engenharia de Aquisição a 400 Hz

### 2.1. Física do Sensor Bosch BMI270
O **Arduino Nano 33 BLE Rev2** incorpora a unidade de medição inercial (IMU) **Bosch BMI270** ligada ao barramento interno `Wire1` (endereço I²C `0x68`), contendo dois transdutores MEMS de 16 bits:

1. **Acelerômetro triaxial capacitivo (`ax, ay, az`):**
   - Baseia-se numa micro-massa de prova suspensa por molas de silício cujo deslocamento altera a capacitância diferencial de eletrodos fixos.
   - Mede a **força específica** $\vec{f} = \vec{a}_{\text{linear}} - \vec{g}_{\text{inercial}}$ (ou seja, em repouso lê $+1g \approx 9{,}81\text{ m/s}^2$ apontando para cima).
   - Configurado em **$\pm 4g$** (`BMI2_ACC_RANGE_4G`), oferecendo resolução de:
     $$\Delta a = \frac{4g}{32768} \approx 0{,}122\text{ mg/LSB}$$
     suficiente para captar micro-acelerações da escrita sem saturar em toques bruscos da ponta na folha.
2. **Giroscópio triaxial vibratório (`gx, gy, gz`):**
   - Usa uma massa vibratória acionada eletrostaticamente; quando a caneta roda a uma velocidade angular $\vec{\omega}$, surge uma **força de Coriolis** $\vec{F}_c = -2m(\vec{\omega} \times \vec{v})$ perpendicular à vibração, detetada capacitivamente.
   - Configurado em **$\pm 2000^\circ/\text{s}$** (`BMI2_GYR_RANGE_2000`), com resolução de:
     $$\Delta \omega = \frac{2000^\circ/\text{s}}{32768} \approx 0{,}061^\circ/\text{s/LSB}$$

### 2.2. Como Conseguimos Passar de ~154 Hz (com Buracos) para 400 Hz Reais

Na primeira versão do protótipo, a taxa efetiva ficava presa em **`~150–168 Hz`** com buracos de até **`171 ms`**. Havia **quatro gargalos físicos e de software**, todos eliminados sistematicamente:

| Gargalo Original | Causa Técnica | Solução Implementada |
| :--- | :--- | :--- |
| **1. Configuração padrão da biblioteca** | A biblioteca oficial `Arduino_BMI270_BMM150` inicia o sensor em `ODR = 99,84 Hz` e cada chamada `readAcceleration()` / `readGyroscope()` faz transações I²C separadas e bloqueantes. | Criámos a subclasse **`FastBMI270 : public BoschSensorClass`** fazendo *override* de `configure_sensor()` para configurar diretamente os registos Bosch em **`BMI2_ACC_ODR_400HZ`**, **`BMI2_GYR_ODR_400HZ`** e `BMI2_PERF_OPT_MODE`. |
| **2. Tráfego I²C excessivo** | Ler os sensores separadamente ou fazer *burst* de 21 bytes (`0x03..0x17`, incluindo 8 bytes vazios do sensor auxiliar `AUX`) gastava `~650 µs` por tentativa; com guarda de `2100 µs`, uma leitura antecipada falhava `DRDY` e empurrava o período para `~2850 µs` (`~345–350 Hz`). | Configurámos o I²C em **Fast Mode (`400 kHz`)**. Em `readImuBurst()`, fazemos primeiro um *poll* mínimo de **`1 byte`** no registo `REG_STATUS (0x03)` (`~60 µs`); apenas quando `(status & 0xC0) == 0xC0` (ambos `drdy_acc` e `drdy_gyr` prontos) lemos em *burst* único os **`12 bytes` úteis** (`0x0C..0x17`, `~350 µs`), com guarda de **`2350 µs`** para o período alvo de `2500 µs` (`400 Hz`). |
| **3. Sobrecarga de texto ASCII na USB** | Enviar texto formatado `ax:0.1234\tay:...` gera `~65–75 bytes/amostra` (`~28 KB/s` a 400 Hz) e consome CPU do MCU a converter *floats* em texto (`snprintf`/`dtostrf`). | Criámos o **pacote binário empacotado de 18 bytes** (`ImuPacket` com `__attribute__((packed))`, apenas **`7,2 KB/s`** a 400 Hz), enviando os inteiros `int16_t` brutos diretamente por `Serial.write()` sem nenhuma conversão para *float* no microcontrolador. |
| **4. Bloqueio da interface gráfica no Python** | Ler a porta serial dentro do mesmo ciclo que redesenhava o Matplotlib travava a leitura durante `50–170 ms`, acumulando dezenas de amostras no *buffer* e atribuindo-lhes todas o mesmo relógio do PC. | Implementámos **`LeitorSerialIMU`** numa **thread dedicada** que drena a porta serial continuamente e usa o `ts_us = micros()` gravado no próprio cristal do microcontrolador. |

### 2.3. Estrutura do Pacote Binário (`18 Bytes`) e Sincronismo sem Falsos Positivos

```text
Offset (bytes):   0..1       2..5        6..7    8..9   10..11   12..13  14..15  16..17
Campo:         [ header ] [  ts_us  ] [  ax  ][  ay  ][  az  ] [  gx  ][  gy  ][  gz  ]
Tipo (little):  uint16_t   uint32_t    int16   int16   int16    int16   int16   int16
Valor:           0xAA55     micros()    ±4g (×4/32768)           ±2000 dps (×2000/32768)
```

- **Proteção contra falso sincronismo:** em binário puro, a sequência de bytes `0x55 0xAA` pode ocorrer por acaso no meio dos dados de `ts_us` ou de um eixo `int16_t`. Por isso, `LeitorSerialIMU._loop_leitura()` só considera o fluxo sincronizado quando encontra `0x55 0xAA` na posição `pos` **e confirma outro `0x55 0xAA` exatamente 18 bytes à frente** (`pos + 18`). Se algum byte se perder na linha, perde o sincronismo e ressincroniza automaticamente no pacote seguinte.
- **Proteção de *wrap-around* de `micros()`:** o contador `uint32_t` dá a volta ao fim de $2^{32}\ \mu\text{s} \approx 71{,}6\text{ min}$. O leitor calcula diferenças com máscara de 32 bits `delta = (ts_us - ultimo_ts) & 0xFFFFFFFF` e acumula tempo monotónico contínuo `t_s` em segundos.

### 2.4. Calibração em Dois Níveis do *Bias* do Giroscópio
Todo giroscópio MEMS sofre de *zero-rate offset* (desvio não nulo em repouso) e deriva térmica lenta:
1. **Calibração Estática no Arranque:**
   - **No Arduino (`calibrarGiroscopio(800)`):** com o `LED_BUILTIN` aceso (`~2 s` parado), calcula a média de 800 amostras em `int64_t` e subtrai `offsetG_raw` com saturação segura `clampInt16()` antes de transmitir.
   - **No Python (`leitor.calibrar(1.5)`):** mede a gravidade média `g0`, o *bias* residual fino `bias_g` e a frequência real de receção.
2. **Calibração Adaptativa Local (`estimar_bias_local`):**
   - Sempre que o utilizador carrega em `ESPAÇO` para iniciar uma letra, o Python inspeciona as amostras imediatamente anteriores (`recentes_gyr`). Se o desvio padrão máximo nos 3 eixos for $< 10^\circ/\text{s}$ (caneta momentaneamente parada antes de começar o traço), atualiza `bias_g_local` com essa média recente, eliminando qualquer deriva térmica acumulada ao longo da sessão.

---

## 3. Condicionamento Digital de Sinais e Fusão Sensorial (`World-6D`)

Cada letra gravada é um segmento temporal $(t, \vec{a}, \vec{\omega})$ de duração típica entre `0,6 s` e `1,8 s` (`~200` a `700` amostras brutas). A função `preprocessar_bruto()` transforma esse sinal bruto numa **assinatura padronizada `World-6D` de shape `(48, 6)`** através de 6 estágios:

### Estágio 1 — Reamostragem em Grade Temporal Uniforme (`200 Hz`)
- Filtros digitais IIR pressupõem um intervalo de amostragem $\Delta t$ rigorosamente constante.
- A função `reamostrar_uniforme()` remove eventuais *timestamps* duplicados e interpola linearmente $(\vec{a}, \vec{\omega})$ sobre `t_s` real para uma grade uniforme de **$f_s = 200\text{ Hz}$** ($\Delta t = 5\text{ ms}$).
- **Teorema de Nyquist e compatibilidade 345 Hz ↔ 400 Hz:** a escrita manuscrita concentra mais de 99% da sua energia entre `1 Hz` e `15 Hz`. Tanto `345 Hz` quanto `400 Hz` sobreamostram a banda útil por um fator superior a `19×`. Como todos os ficheiros passam por esta reamostragem a `200 Hz` seguida do filtro a `18 Hz`, gravações feitas a `345 Hz` e a `400 Hz` são **matematicamente equivalentes e totalmente compatíveis na mesma base**.

### Estágio 2 — Filtro Passa-Baixa Butterworth de 3ª Ordem e Fase Zero (`18 Hz`)
- Aplicado por `filtrar_butter_lp()` via `scipy.signal.butter(3, wn, 'low')` + `scipy.signal.filtfilt()`.
- **Por que Butterworth?** Tem resposta em magnitude **maximamente plana** na banda passante (`0–18 Hz`), sem ondulações (*ripple*) que distorçam o traço, atenuando vibrações mecânicas da ponta no papel e ruído branco acima de `20 Hz`.
- **Por que `filtfilt` (fase zero)?** Filtrar para a frente e depois para trás dobra a ordem efetiva para 6ª ordem ($-120\text{ dB/década}$) e cancela exatamente o atraso de fase em todas as frequências ($\phi(\omega) \equiv 0$). Assim, picos do acelerômetro e do giroscópio mantêm alinhamento temporal perfeito e cantos vivos das letras não sofrem distorção assimétrica.
- **Ablação verificada:** removemos qualquer média móvel extra após o Butterworth porque borrar cantos agudos fazia cair a precisão em letras como `E/F` e `D/P`.

### Estágio 3 — Fusão Sensorial por Quatérnios: Filtro Complementar de Mahony (`estimar_sinais_mundo`)
Este é o coração físico do processamento. No referencial solidário com a caneta (*body frame*), o acelerômetro mede:
$$\vec{a}_{\text{corpo}}(t) = R^T(t)\,\big(\vec{a}_{\text{linear}}(t) + \vec{g}_{\text{mundo}}\big)$$

Se a caneta inclinar apenas $15^\circ$ durante a escrita, a gravidade projeta $1g \cdot \sin(15^\circ) \approx 0{,}26g$ nos eixos X/Y — **maior que a própria aceleração linear da escrita**. Além disso, segurar a caneta mais deitada ou mais vertical muda completamente a orientação dos eixos do chip face ao papel.

**Como o filtro de Mahony resolve o problema passo a passo:**
1. **Alinhamento inicial ($q_0$):** estima a direção inicial da gravidade $\vec{g}_{\text{init}}$ nos primeiros instantes do traço e calcula o quatérnio unitário $q_0 = [w, x, y, z]$ que roda $\vec{g}_{\text{init}} / \|\vec{g}_{\text{init}}\|$ para o eixo vertical do mundo $\vec{e}_z = [0, 0, 1]^T$. Usamos **quatérnios** em vez de ângulos de Euler para evitar singularidades (*gimbal lock*) e garantir estabilidade numérica.
2. **Predição pelo giroscópio + correção gated pelo acelerômetro:** em cada passo $i$ com $\Delta t = t_i - t_{i-1}$:
   - Se a norma medida estiver próxima da gravidade ($|\|\vec{a}_i\| - g_{\text{mag}}| < 0{,}25\,g_{\text{mag}}$), calcula-se a gravidade esperada no corpo $\hat{\vec{g}}_{\text{corpo}} = R^T(q)\vec{e}_z$ e o erro vetorial de orientação $\vec{e} = (\vec{a}_i / \|\vec{a}_i\|) \times \hat{\vec{g}}_{\text{corpo}}$.
   - Corrige-se a velocidade angular: $\vec{\omega}_{\text{corr}} = \vec{\omega}_i + k_p \vec{e}$ (com $k_p = 0{,}6$). Durante picos fortes de aceleração linear, a correção é automaticamente suspensa para não "puxar" a vertical erradamente.
   - Integra-se o quatérnio: $q \leftarrow q + \frac{1}{2}(q \otimes [0, \vec{\omega}_{\text{corr}}])\Delta t$, renormalizando $\|q\| = 1$.
3. **Projeção para o referencial do mundo (`World-6D`) e remoção de gravidade:**
   $$\vec{a}_{\text{lin, mundo}}(t) = R(q_t)\,\vec{a}_{\text{corpo}}(t) - \begin{bmatrix}0 \\ 0 \\ g_{\text{mag}}\end{bmatrix}, \qquad \vec{\omega}_{\text{mundo}}(t) = R(q_t)\,\vec{\omega}_{\text{corpo}}(t)$$

> **Por que não fazemos dupla integração $\iint \vec{a}_{\text{lin}}\,dt^2$ para desenhar a trajetória $(x, y)$?**  
> Um erro minúsculo de inclinação de apenas $0{,}5^\circ$ deixa uma aceleração residual de $g \sin(0{,}5^\circ) \approx 0{,}086\text{ m/s}^2$. Ao integrar duas vezes durante $1{,}5\text{ s}$, isso cria um deslocamento falso de $\frac{1}{2} (0{,}086)(1{,}5)^2 \approx 9{,}7\text{ cm}$ — maior do que a própria letra! Classificar diretamente as assinaturas dinâmicas `World-6D` evita completamente a deriva quadrática.

### Estágio 4 — Recorte Automático de Silêncio por Envoltória de Energia (`recortar_movimento`)
Como o utilizador aciona `ESPAÇO` manualmente antes e depois de escrever, existem sempre tempos mortos nas extremidades:
- Calcula-se a energia instantânea combinada normalizada pelo percentil 95:
  $$E(t) = 0{,}25\,\frac{\|\vec{a}_{\text{lin}}(t)\|}{P_{95}(\|\vec{a}_{\text{lin}}\|)} + 0{,}75\,\frac{\|\vec{\omega}(t)\|}{P_{95}(\|\vec{\omega}\|)}$$
- Aplica-se uma janela móvel de `80 ms` para obter a envoltória suavizada $E_s(t)$.
- Mantém-se o intervalo entre o **primeiro** e o **último** instante onde $E_s(t) \ge 0{,}14 \max(E_s)$, acrescentando uma margem de segurança de `40 ms` em cada extremidade.
- **Vantagem crucial:** apenas o silêncio externo é cortado; as breves pausas **internas** quando se levanta a caneta em letras multi-traço (`A, E, F, H, K, T, X`) ficam intactas.

### Estágio 5 — Normalização Temporal (`48` Pontos) e Normalização RMS Vetorial 3D
1. O traço recortado é interpolado para $u \in [0, 1]$ em **`N = 48` pontos equidistantes** (invariância à velocidade global da escrita).
2. Remove-se a média residual de $\vec{a}_{\text{lin}}$ dentro do traço e normalizam-se os dois trios de eixos pelo seu **RMS vetorial 3D**:
   $$\hat{\vec{a}}(u) = \frac{\vec{a}(u)}{\sqrt{\frac{1}{N}\sum_{k=1}^{N}\|\vec{a}(u_k)\|^2}}, \qquad \hat{\vec{\omega}}(u) = \frac{\vec{\omega}(u)}{\sqrt{\frac{1}{N}\sum_{k=1}^{N}\|\vec{\omega}(u_k)\|^2}}$$
   Normalizar os 3 eixos em conjunto (em vez de eixo a eixo) torna a assinatura invariante ao tamanho da letra e à força do traço **sem amplificar o ruído de eixos quase parados** e preservando as proporções geométricas reais entre X, Y e Z.

### Estágio 6 — *Data Augmentation* Físico no Plano do Papel (`gerar_augmentations_assinatura`)
Como a fusão de Mahony já garantiu que o eixo $Z$ está alinhado à vertical (perpendicular à folha), rodar $\hat{\vec{a}}$ e $\hat{\vec{\omega}}$ por uma matriz de rotação $R_z(\theta)$ com **$\theta \in \{-12^\circ, -6^\circ, +6^\circ, +12^\circ\}$** equivale exatamente a o utilizador rodar ligeiramente o caderno ou o punho sobre a mesa.
- Cada gravação real gera **5 sequências fisicamente válidas** (1 real + 4 rodadas), todas marcadas com o mesmo identificador `source_id` para impedir qualquer vazamento de dados na validação cruzada.

---

## 4. Algoritmos de Classificação: Multi-Kernel DTW + Kernel Ridge Regression

### 4.1. Por que *Dynamic Time Warping* (DTW) e Não Classificadores Estáticos?
Mesmo após normalizar a duração total para 48 pontos, o ritmo interno de cada letra varia de tentativa para tentativa (ex.: demorar um pouco mais na haste vertical do `B` e acelerar nas curvas). Classificadores que comparam índice fixo com índice fixo (SVM linear, Regressão Logística, MLP simples sobre o vetor achatado) sofrem penalizações severas por desalinhamento temporal (`~54–73%` de acurácia).

O **DTW multivariado** encontra o caminho de alinhamento elástico ótimo $\pi = \{(i_1, j_1), \dots, (i_L, j_L)\}$ entre duas sequências $P, Q \in \mathbb{R}^{48 \times 3}$ por programação dinâmica:
$$C(i, j) = \|P_i - Q_j\|_2 + \min\big\{C(i-1, j),\; C(i, j-1),\; C(i-1, j-1)\big\}$$
restrito à **banda de Sakoe-Chiba** $|i - j| \le w = 18$ (que evita alinhamentos degenerados onde um ponto se estica por metade da letra) e combinado com **8% de alinhamento direto** (diagonal $i = j$) para preservar proporções relativas entre sub-traços:
$$D(P, Q) = 0{,}92 \cdot \frac{C(N, M)}{\max(N, M)} + 0{,}08 \cdot \frac{1}{N}\sum_{k=1}^{N}\|P_k - Q_k\|_2$$

### 4.2. Separação de Canais (`D_acc`, `D_gyr`, `D_dgyr`) e Rampa de Final de Traço
Na versão anterior, todos os canais entravam juntos numa única matriz DTW. Ao investigarmos os erros multi-utilizador, descobrimos dois factos físicos fundamentais:
1. O acelerômetro depende fortemente da força e do atrito com o papel — num utilizador de mão leve (`maria`), o acelerômetro isolado atinge apenas `65,2%`, degradando o alinhamento do giroscópio quando misturados num único DTW.
2. A **derivada do giroscópio** $\frac{d\vec{\omega}}{du}$ (*Derivative DTW*, aceleração angular) isola exatamente os pontos de inflexão e inversões bruscas de direção, sendo sozinha a *feature* mais discriminativa do sistema (**`94,8%`** em ambos os utilizadores!).

Em `preparar_canais_dtw()`, separamos cada assinatura em **3 representações independentes**, todas multiplicadas pela **rampa linear de fim de traço** $r(u) = 0{,}85 + 0{,}30\,u$ (que dá maior peso ao terço final onde pares como `P/D`, `B/R`, `C/G/O/U` e `E/F` divergem):
- **`acc` `(48, 3)`:** aceleração linear $\hat{\vec{a}}(u) \cdot r(u)$ → produz matriz de distância **`D_acc`**
- **`gyr` `(48, 3)`:** velocidade angular $\hat{\vec{\omega}}(u) \cdot r(u)$ → produz matriz de distância **`D_gyr`**
- **`dgyr` `(48, 3)`:** aceleração angular normalizada $\widehat{\frac{d\vec{\omega}}{du}}(u) \cdot r(u)$ → produz matriz de distância **`D_dgyr`**

### 4.3. Classificador *Multi-Kernel Ridge Regression* (KRR) Balanceado
Cada distância é convertida numa similaridade Gaussiana normalizada pela própria escala mediana do canal ($\gamma_c = \frac{w_c}{\text{mediana}(D_c)^2}$), formando o **produto de kernels RBF** (Multi-Kernel):

$$K_{ij} = \exp\!\Big(-\gamma_g\,D_{\text{gyr},ij}^2 \;-\; \gamma_d\,D_{\text{dgyr},ij}^2 \;-\; \gamma_a\,D_{\text{acc},ij}^2\Big)$$

com pesos calibrados fisicamente: **`w_gyr = 0.85`**, **`w_dgyr = 1.05`**, **`w_acc = 0.12`**.

Para treinar o classificador linear no espaço de Hilbert induzido pelo kernel, resolvemos o sistema regularizado com ponderação inversa ao número de exemplos de cada classe (`1.0` para exemplos reais, `0.65` para cópias sintéticas):

$$(K W + \lambda I)\,\alpha = Y_{\text{one-hot}}, \qquad \lambda = 0{,}03, \qquad W_{\alpha} = W\,\alpha$$

Na inferência de uma nova letra $x$, calculam-se os vetores $(d_{\text{acc}}, d_{\text{gyr}}, d_{\text{dgyr}})$ contra os $M$ templates, obtém-se $\vec{s} = k(x)^T W_{\alpha}$ e aplicam-se:
- **Softmax calibrado** com temperatura $T = 0{,}18$ para estimar probabilidades percentuais por letra.
- **Atenuação fora-de-distribuição:** se a menor distância composta exceder `LIMIAR_CONFIANCA_DIST = 1.15`, a confiança decai exponencialmente e a UI sinaliza incerteza (`?`).

---

## 5. Otimizações Computacionais para Tempo Real

Com 26–29 letras e *augmentation* `5×`, a base combinada atinge **$M = 1640$ sequências**. Quatro otimizações de engenharia tornam todo o sistema instantâneo em Python puro + NumPy:

1. **DTW Vetorizado por BLAS (`float32`) + Frente de Onda Antidiagonal (`dtw_lote`):**
   - A matriz de custos euclidianos de 1 consulta contra $B$ templates é calculada num único produto matricial BLAS usando $\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2 a\cdot b$ em `float32`.
   - Na programação dinâmica, todas as células na mesma antidiagonal $s = i + j$ são independentes entre si e são atualizadas em paralelo por *slices* contíguos vetorizados em todos os $B$ templates simultaneamente.
   - **Resultado:** classificar 1 letra contra `865` sequências (`goncalo`) demora apenas **`~78 ms`**.
2. **Atualização Incremental $O(M)$ no Treino ao Vivo (`adicionar_exemplo_incremental`):**
   - Ao gravar 1 nova letra no `caneta.py`, apenas as 5 novas linhas/colunas de `D_acc`, `D_gyr` e `D_dgyr` são calculadas (`~0,6 s`) em vez de reconstruir toda a matriz $O(M^2)$.
3. **LOOCV Analítico em Bloco — Complemento de Schur / Woodbury (`avaliar_loocv`):**
   - Para avaliar a acurácia real **sem vazamento**, cada exemplo real $i$ tem de ser removido juntamente com as suas 4 cópias rodadas (bloco $S$ de tamanho $|S| = 5$). Re-resolver o sistema $M \times M$ para cada exemplo demoraria dezenas de segundos.
   - Invertendo $A = KW + \lambda I$ **uma única vez** ($B = A^{-1}$, $\alpha_{\text{full}} = B Y$), forçar $\alpha_S = 0$ reduz-se exatamente a um sistema minúsculo $5 \times 5$ por exemplo:
     $$\text{scores}(i) = Y_i - \Big[(B_{S,S})^{-1}\,\alpha_{\text{full},S}\Big]_{\text{pos}(i)}$$
   - **Ganho:** mais de **`100×` mais rápido**, permitindo validação LOOCV completa em menos de `1 segundo`.
4. **Caches `.npz` em Dois Níveis + *Blitting* Gráfico:**
   - **Cache de assinaturas + Cache de matrizes DTW (com *fingerprint* SHA-256):** abertura a quente em **`233 ms`**.
   - **Matplotlib *Blitting* (`animated=True` + `copy_from_bbox` + `restore_region` + `blit`):** atualiza apenas as 6 curvas dos sensores (`~6 ms/quadro` vs. `162 ms` de redesenho completo), garantindo gráficos fluidos a `25–28 FPS` sem perda de amostras seriais.

---

## 6. Interface de Escrita de Palavras e Síntese de Voz Neural (`caneta_palavras.py`)

A aplicação de demonstração (`Tkinter` + `FigureCanvasTkAgg`) reúne toda a cadeia de bioinstrumentação num único ecrã:
- **Visor superior:** frase concluída + palavra atual em destaque + estado do sensor (`Hz` ao vivo) + botão de voz.
- **4 painéis científicos em tempo real:**
  1. Acelerômetro bruto ao vivo (`g`) — *Blitting*.
  2. Giroscópio sem *bias* ao vivo (`°/s`) — *Blitting*.
  3. Sinal de saída condicionado (`World-6D` filtrado, 48 pts) da última letra escrita.
  4. Classificação DTW-KRR com ranking Top-5, confiança percentual e distância `d`.
- **Operação em 3 botões principais (ou teclado):**
  - `[ESPAÇO]` inicia/finaliza a gravação de uma letra, classifica e anexa à palavra atual.
  - `[ENTER]` conclui a palavra, adiciona espaço e **pronuncia-a em voz alta**.
  - `[BACKSPACE]` apaga a última letra (ou reabre a palavra anterior / cancela gravação).
- **Motor de voz `LocutorVoz`:** usa **`edge-tts`** com a voz neural europeia **`pt-PT-RaquelNeural`** e reprodução por **`pygame.mixer`** numa thread dedicada não bloqueante. Cada palavra sintetizada é guardada em cache local MP3 (`modelos/cache_voz_pt/`), permitindo reprodução imediata (`< 5 ms`) em repetições mesmo sem internet. Atalhos extras: `[F5]` lê a frase completa, `[F6]` alterna mudo, `[F2]` recalibra, `[DEL]` limpa tudo.

---

## 7. Resultados Experimentais Completos e Discussão Científica

Todos os resultados abaixo foram medidos sobre os dados reais recolhidos com a caneta (`~345 Hz` via protocolo binário `0xAA55`) usando **LOOCV estritamente sem vazamento** (*Leave-One-Real-Sample-Out*, excluindo sempre as 4 rotações sintéticas da amostra testada).

### 7.1. Ablação por Canal de Sensor e Evolução de Desempenho

| Base de Dados | Exemplos (Classes) | `D_acc` (Acel.) | `D_gyr` (Giro.) | `D_dgyr` (Deriv. Giro) | DTW Único (Antes) | **Multi-Kernel (Atual)** | Ganho |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`goncalo`** | 173 (`A–Z` + `1, 2, Ç`) | 85,5% (`148/173`) | 91,9% (`159/173`) | 94,8% (`164/173`) | 94,8% (`164/173`) | **96,0%** (`166/173`) | **`+1,2%`** |
| **`maria`** | 155 (`A–Z`) | 65,2% (`101/155`) | 93,5% (`145/155`) | 94,8% (`147/155`) | 93,5% (`145/155`) | **94,8%** (`147/155`) | **`+1,3%`** |
| **`todos`** *(Gonçalo + Maria)* | 328 (`29 classes`) | 73,8% (`242/328`) | 87,2% (`286/328`) | 92,1% (`302/328`) | 90,9% (`298/328`) | **94,5%** (`310/328`) | **`+3,6%`** |

- **No Gonçalo (`96,0%`):** **25 das 29 classes atingiram `100,0%` de acerto** (`1, 2, A–H, J–N, Q–V, X–Z, Ç`). Os 7 erros totais concentram-se em apenas 4 letras (`I→J: 2`, `O→U: 2`, `P→D: 2`, `W→N: 1`).
- **Na Maria (`94,8%`):** **21 das 26 letras atingiram `100,0%` de acerto** (incluindo `D, P, O, I, J, W, N` todos a `100%`). Os 8 erros totais vêm sobretudo de 2 letras ruidosas (`G→O/Q: 3`, `U→I: 2`, além de `F→K: 1`, `K→F: 1`, `S→J: 1`).
- **Na base combinada `todos` (`94,5%`):** a separação dos canais corrigiu **`+12` letras** face ao DTW único (`298/328 → 310/328`).

### 7.2. Generalização Entre Utilizadores (*Writer-Dependent* vs. *Writer-Independent*)

| Protocolo de Teste (`A–Z`) | Treino | Teste | Acurácia | Interpretação Biomecânica |
| :--- | :--- | :--- | :---: | :--- |
| **Writer-Independent (0-shot)** | `goncalo` (156) | `maria` (155) | **40,6%** (`63/155`) | Diferenças na ordem/sentido dos traços (ex.: sentido de rotação em `O`/`G`, sequência de hastes) invertem o sinal do giroscópio entre pessoas. |
| **Writer-Independent (0-shot)** | `maria` (155) | `goncalo` (156) | **37,8%** (`59/156`) | Confirma simetria do fenómeno entre utilizadores distintos. |
| **Multi-Utilizador Combinado** | `todos` (LOOCV) | `todos` (328) | **94,5%** (`310/328`) | O classificador não-paramétrico DTW-KRR acomoda naturalmente estilos distintos de múltiplos utilizadores na mesma base. |
| **Writer-Dependent (Calibrado)** | Próprio (~6 ex./letra) | Próprio (LOOCV) | **94,8% – 96,0%** | Análogo à calibração individual de próteses mioelétricas (EMG) em Engenharia Biomédica: poucos minutos de calibração atingem desempenho clínico/prático ótimo. |

### 7.3. Resumo Metrológico e de Desempenho Computacional

| Métrica | Valor Medido |
| :--- | :--- |
| Frequência de amostragem configurada / medida | `400 Hz` (firmware atual `1B+12B`) / `345,2 Hz` mediana (CSVs gravados) |
| Banda útil da escrita / Corte Butterworth | `< 15 Hz` / `18 Hz` (3ª ordem fase zero, grade `200 Hz`) |
| Duração média de uma letra | `1,05 s` (Gonçalo) · `1,31 s` (Maria) |
| Abertura a quente (com cache `.npz`) | `~233 ms` |
| Latência de classificação ao vivo (1 letra) | `~78 ms` |
| Atualização incremental de 1 exemplo no treino | `~596 ms` |
| Taxa de atualização gráfica (Blitting) | `25–28 FPS` (`~6 ms/quadro`) |

### 7.4. Figuras Geradas para Relatório e Slides (`Projeto/resultados/`)
- **Importância dos sensores:** `importancia_sensores.png`, `importancia_sensores_goncalo.png`, `importancia_sensores_maria.png`.
- **Matrizes de confusão:** `matriz_confusao.png`, `matriz_confusao_goncalo.png`, `matriz_confusao_maria.png`.

---

## 8. Limitações Conhecidas e Próximas Etapas

1. **Fechar a base dos 3 utilizadores (`rafael`):** regravar o firmware atualizado (`caneta_imu.ino` a `400 Hz`) na placa e recolher `~6–8` amostras por letra em `dados/brutos/rafael/letras/` (`python Projeto/caneta.py --usuario rafael`), além de decidir se as 3 classes extras do Gonçalo (`1`, `2`, `Ç`) permanecem ou são removidas para uniformizar `A–Z`.
2. **Revisão cirúrgica de outliers:** os ficheiros mais distantes já sinalizados por `treinar_modelo.py` (`G_001/G_003/G_006` e `U_001/U_002` na Maria; `I_002/I_003` no Gonçalo) podem ser regravados para empurrar ambas as bases acima de `97%`.
3. **Métricas de usabilidade em tempo real (`caneta_palavras.py`):** contabilizar automaticamente **palavras por minuto (WPM)**, **tempo médio por letra** e **taxa de correção (`BACKSPACE`)** durante sessões de escrita de frases para a secção de validação com utilizadores.
4. **Segmentação automática futura (trabalho futuro):** substituir a tecla `ESPAÇO` por deteção automática de contacto no papel (via energia de alta frequência do acelerômetro ou micro-interruptor piezoelétrico na ponta da caneta).

---

## 9. Guia Rápido de Execução

```powershell
# 1. Treinar / gravar amostras de um utilizador (ESPAÇO grava, TAB reconhece)
python Projeto\caneta.py --usuario rafael --porta COM10

# 2. Demonstração de escrita de palavras com voz neural pt-PT
python Projeto\caneta_palavras.py --usuario goncalo --porta COM10
python Projeto\caneta_palavras.py --usuario todos --porta COM10

# 3. Auditoria de amostragem, LOOCV, gráficos de sensores e matriz de confusão
python Projeto\treinar_modelo.py --usuario goncalo
python Projeto\treinar_modelo.py --usuario maria
python Projeto\treinar_modelo.py --usuario todos
```
