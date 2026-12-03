# Relatório Técnico e Didático — Caneta Instrumentada com IMU para Reconhecimento de Escrita

**Unidade Curricular:** Fundamentos de Bioinstrumentação (LEBiom — IST)  
**Objetivo do Documento:** Explicar de forma clara, física e didática toda a cadeia de medição, condicionamento digital de sinais, fusão sensorial e classificação implementada no projeto, justificando cada escolha de engenharia.

---

## 1. Visão Geral da Cadeia de Medição

Em Bioinstrumentação, qualquer sistema de medição de movimento humano é composto por uma **cadeia sequencial**: o movimento biomecânico da mão é convertido em grandezas elétricas por transdutores inerciais, digitalizado, transmitido, filtrado para remoção de ruído/artefatos, referenciado fisicamente e interpretado.

```mermaid
flowchart LR
    A["Movimento Biomecânico\n(Escrita no Papel)"] --> B["Transdutor MEMS 6-DoF\n(BMI270: Acel. + Giro.)"]
    B --> C["Microcontrolador\n(Nano 33 BLE + micros)"]
    C --> D["Aquisição Assíncrona\n(Thread Serial Dedicada)"]
    D --> E["Condicionamento Digital\n(Grade 200 Hz + Butterworth 18 Hz)"]
    E --> F["Fusão Sensorial Mahony\n(Separação da Gravidade)"]
    F --> G["Recorte de Energia &\nNormalização RMS (World-6D)"]
    G --> H["Classificador Elástico\n(DTW Multivariado + KRR)"]
    H --> I["Formação de Palavras\n(caneta_palavras.py)"]
```

### Estrutura Modular dos Arquivos na Pasta `Projeto/`

| Arquivo | Papel na Arquitetura |
| :--- | :--- |
| `arduino/caneta_imu/caneta_imu.ino` | Firmware embarcado: configura o BMI270 a 400 Hz, calibra *offset* inicial do giroscópio e transmite amostras com timestamp de hardware (`micros()`). |
| `imu_pipeline.py` | **Núcleo científico e de engenharia**: thread de leitura serial sem perdas, filtro complementar de Mahony por quatérnios, filtro Butterworth de fase zero, *data augmentation* físico, DTW acelerado por BLAS, LOOCV analítico de Woodbury e sistema de cache em disco. |
| `caneta.py` | Ferramenta de **bancada e treinamento** de letras individuais (`A–Z`), salvando sempre os sinais brutos em `dados/brutos/letras/`. |
| `caneta_palavras.py` | **Interface principal de apresentação**: permite escrever palavras completas letra por letra com 3 botões principais (Avançar Letra, Concluir Palavra, Refazer Letra) e exibe simultaneamente os 4 gráficos da cadeia de sinal. |
| `treinar_modelo.py` | Auditoria offline da qualidade de amostragem, validação cruzada sem vazamento de dados e geração da matriz de confusão (`resultados/matriz_confusao.png`). |
| `registrar_sinal.py` | Gravador auxiliar de laboratório para ensaios de ruído estático, contato no papel vs. ar e caracterização metrológica. |

---

## 2. Transdução e Aquisição de Sinais (Hardware & Firmware)

### 2.1. O Sensor MEMS BMI270
A placa **Arduino Nano 33 BLE** integra a unidade de medição inercial (IMU) **Bosch BMI270**, que combina dois transdutores microeletromecânicos (MEMS):
1. **Acelerômetro triaxial (`ax, ay, az` em unidades de $g \approx 9{,}81\text{ m/s}^2$):** massa de prova suspensa por micro-molas de silício cujo deslocamento gera variação capacitiva proporcional à **força específica** (soma da aceleração linear da caneta com a reação à gravidade terrestre). Configurado na faixa de **$\pm 4g$** para evitar saturação em toques bruscos mantendo boa resolução ($\sim 0{,}12\text{ mg/LSB}$ em 16 bits).
2. **Giroscópio triaxial (`gx, gy, gz` em graus por segundo, $^\circ/\text{s}$):** estrutura vibratória que mede a **velocidade angular** nos três eixos pelo **efeito de Coriolis**. Configurado em **$\pm 2000^\circ/\text{s}$** com taxa de amostragem interna (*Output Data Rate*, ODR) de **400 Hz** e barramento I²C rápido (`400 kHz`).

### 2.2. Por que calibramos o *bias* do giroscópio duas vezes?
Todo giroscópio MEMS apresenta um **erro de zero (*zero-rate offset* ou *bias*)**: mesmo com a caneta imóvel, ele lê um pequeno valor não nulo (ex.: $+0{,}8^\circ/\text{s}$) que deriva lentamente com a temperatura do chip.
- **1ª Calibração (no Arduino e ao abrir o Python):** mede a média com a caneta parada por $1{,}5\text{ s}$ e subtrai esse *offset* estático.
- **2ª Calibração Adaptativa Local (antes de cada letra):** usa a primeira metade da janela imediatamente anterior ao clique em `ESPAÇO` (quando a caneta já está posicionada no papel, parada, antes de começar o traço) para corrigir qualquer deriva térmica ocorrida durante a sessão.

### 2.3. Teorema de Nyquist, *Jitter* Serial e Thread Dedicada
A escrita cursiva/manuscrita humana tem componentes fundamentais entre **$1\text{ Hz}$ e $8\text{ Hz}$**, com detalhes de cantos vivos e mudanças bruscas de direção chegando até cerca de **$12\text{--}15\text{ Hz}$**. Pelo **Teorema da Amostragem de Nyquist-Shannon**, precisaríamos de $f_s > 30\text{ Hz}$; na prática, para preservar a forma de onda no domínio do tempo sem distorção de fase, usa-se $f_s \ge 10 \times f_{\max} \approx 150\text{--}400\text{ Hz}$.

**O problema que existia antes:** quando a leitura da porta USB-Serial ficava dentro do mesmo *loop* que desenhava os gráficos na tela, cada atualização visual bloqueava o Python por $50\text{--}170\text{ ms}$. Nesse intervalo, dezenas de amostras acumulavam no *buffer* serial e recebiam todas o mesmo *timestamp* do computador ao serem lidas de uma só vez, criando "degraus" artificiais no tempo.

**Como resolvemos:**
1. No firmware (`caneta_imu.ino`), cada amostra recebe `t:<micros()>` diretamente do relógio de hardware do microcontrolador.
2. No Python (`LeitorSerialIMU` em `imu_pipeline.py`), uma **thread dedicada em segundo plano** drena continuamente a porta serial em tempo real, independente da interface gráfica. Na auditoria dos **159 arquivos gravados (`A–Z`)**, obtivemos **zero buracos $> 20\text{ ms}$ em 100% dos arquivos**.

---

## 3. Condicionamento Digital de Sinais e Fusão Sensorial

Quando o usuário escreve uma letra, o segmento bruto $(t, \vec{a}, \vec{\omega})$ passa pela função `preprocessar_bruto()` em **6 estágios físicos bem definidos**:

### Estágio 1 — Reamostragem em Grade Temporal Uniforme (`200 Hz`)
Filtros digitais recursivos (IIR) exigem intervalo de amostragem $\Delta t$ estritamente constante. Por isso, interpolamos linearmente os sinais brutos sobre os *timestamps* reais para uma grade uniforme exata de **$f_s = 200\text{ Hz}$** ($\Delta t = 5\text{ ms}$).

### Estágio 2 — Filtro Passa-Baixa Butterworth de Fase Zero (`18 Hz`)
Aplicamos um filtro **Butterworth de 3ª ordem** com frequência de corte **$f_c = 18\text{ Hz}$** usando filtragem bidirecional (`scipy.signal.filtfilt`):
- **Por que Butterworth?** Possui resposta em frequência **maximamente plana na banda passante** ($0\text{--}18\text{ Hz}$), não introduzindo ondulações (*ripple*) artificiais no formato do traço, enquanto atenua vibrações mecânicas do atrito da ponta com o papel e ruído eletrônico acima de $20\text{ Hz}$.
- **Por que Fase Zero (`filtfilt`)?** Um filtro causal comum atrasa frequências diferentes por tempos diferentes (*atraso de grupo não-linear*), deformando picos agudos. Passando o filtro para frente e para trás (`filtfilt`), o deslocamento de fase líquido é **exatamente zero** em todas as frequências, preservando perfeitamente o alinhamento temporal entre acelerômetro e giroscópio.
- **Por que evitamos suavizações extras depois?** Nos nossos testes de ablação reais, aplicar uma média móvel adicional após o Butterworth borrava os cantos vivos que distinguem letras parecidas (como o traço final de `E` vs `F`), derrubando a acurácia em $\sim 5\%$.

### Estágio 3 — Fusão Sensorial por Quatérnios (Filtro Complementar de Mahony)
Este é o passo físico mais importante do projeto. O acelerômetro **não mede apenas aceleração linear**; no referencial do chip preso à caneta, ele mede:

$$\vec{a}_{\text{corpo}}(t) = R^T(t)\,\big(\vec{a}_{\text{linear}}(t) + \vec{g}_{\text{mundo}}\big)$$

onde $\vec{g}_{\text{mundo}} = [0, 0, +1g]^T$ é a gravidade vertical e $R(t)$ é a orientação 3D instantânea da caneta.
- Se apenas subtrairmos a média de $\vec{a}_{\text{corpo}}$, qualquer inclinação de $10^\circ\text{--}20^\circ$ da caneta durante a escrita projeta $1g \cdot \sin(15^\circ) \approx 0{,}26g$ nos eixos laterais — um sinal espúrio **maior que a própria aceleração linear da escrita**!
- Além disso, se o usuário segurar a caneta mais inclinada em um dia do que no outro, os eixos do chip mudam em relação à folha de papel.

**Solução (`estimar_orientacao_e_sinais_mundo`):**
1. Nos primeiros instantes antes do movimento, medimos o vetor gravidade médio inicial e construímos o **quatérnio unitário** $q_0$ que alinha o eixo vertical do mundo ($+Z$) com a direção real da gravidade (usamos quatérnios $q = [w, x, y, z]$ para evitar *gimbal lock* e manter estabilidade numérica).
2. Ao longo da letra, integramos a velocidade angular do giroscópio $\dot{q} = \frac{1}{2} q \otimes [0, \vec{\omega}]$ com realimentação proporcional (`kp_acc = 0.6`) do acelerômetro sempre que $|\vec{a}| \approx 1g$.
3. Rodamos tanto a aceleração quanto a velocidade angular para esse **referencial alinhado à gravidade (`World-6D`)** e subtraímos $[0, 0, |g|]^T$:

$$\vec{a}_{\text{lin, mundo}}(t) = R(q_t)\,\vec{a}_{\text{corpo}}(t) - \begin{bmatrix}0 \\ 0 \\ |g|\end{bmatrix}, \qquad \vec{\omega}_{\text{mundo}}(t) = R(q_t)\,\vec{\omega}_{\text{corpo}}(t)$$

*(Nota importante: por que não integramos $\vec{a}_{\text{lin, mundo}}$ duas vezes para tentar desenhar $(x, y)$? Porque na dupla integração $\iint a\,dt^2$, um erro residual minúsculo de $0{,}5^\circ$ na inclinação acumula $\frac{1}{2}(g\sin 0{,}5^\circ)t^2 \approx 10\text{ cm}$ de deriva em $1{,}5\text{ s}$, destruindo o sinal. Classificar diretamente $\vec{a}_{\text{lin, mundo}}$ e $\vec{\omega}_{\text{mundo}}$ evita essa deriva quadrática.)*

### Estágio 4 — Recorte Automático das Pausas de Início e Fim (`recortar_movimento`)
Como o acionamento é feito pela tecla `ESPAÇO`, sempre existe uma pequena pausa antes de a mão começar a escrever e depois de terminar. Calculamos um envelope suavizado ($80\text{ ms}$) da energia combinada ($75\%$ giroscópio + $25\%$ acelerômetro) e recortamos apenas as bordas externas abaixo de $14\%$ do pico (mantendo margem de $40\text{ ms}$). Assim, **pausas breves no meio de letras multi-traço** (como levantar a caneta para cortar o `A`, `E`, `F`, `T`, `X`) **são preservadas**, enquanto os tempos mortos inicial e final são descartados.

### Estágio 5 — Reamostragem para `48` Pontos e Normalização RMS por Grupo
1. O tempo do traço recortado é mapeado para $u \in [0, 1]$ com $N = 48$ pontos equidistantes — tornando a assinatura **invariante à duração total** (escrever uma letra em $0{,}8\text{ s}$ ou $1{,}8\text{ s}$ gera o mesmo comprimento).
2. Normalizamos os 3 eixos de aceleração juntos pelo seu valor eficaz ($\text{RMS}_a$) e os 3 eixos do giroscópio juntos pelo seu valor eficaz ($\text{RMS}_\omega$):

$$\hat{\vec{a}}(u) = \frac{\vec{a}(u)}{\sqrt{\frac{1}{N}\sum_{k=1}^N \|\vec{a}(u_k)\|^2}}, \qquad \hat{\vec{\omega}}(u) = \frac{\vec{\omega}(u)}{\sqrt{\frac{1}{N}\sum_{k=1}^N \|\vec{\omega}(u_k)\|^2}}$$

**Por que normalizar o grupo 3D junto e não cada eixo separado?** Se normalizássemos `gx`, `gy` e `gz` separadamente, um eixo que quase não se moveu teria seu ruído amplificado para a mesma escala do eixo principal! Normalizando pelo RMS vetorial 3D, tornamos o sinal invariante ao tamanho/força da letra **preservando exatamente a proporção geométrica entre X, Y e Z**.

### Estágio 6 — *Data Augmentation* Físico no Plano do Papel
Como a assinatura `World-6D` já tem o eixo $Z$ alinhado à vertical (perpendicular à mesa), girar os vetores $\hat{\vec{a}}$ e $\hat{\vec{\omega}}$ por uma matriz $R_z(\theta)$ com $\theta \in \{-12^\circ, -6^\circ, +6^\circ, +12^\circ\}$ equivale fisicamente a o usuário **escrever com o caderno ou o punho ligeiramente rodado sobre a mesa**. Com isso, apenas **6 gravações reais por letra** geram **30 exemplos fisicamente consistentes**, aumentando a robustez sem esforço extra de coleta.

---

## 4. Reconhecimento de Padrões: DTW Multivariado + Kernel Ridge

### 4.1. Por que *Dynamic Time Warping* (DTW) supera modelos estáticos?
Mesmo depois de normalizar a duração total para 48 pontos, nunca fazemos as partes internas de uma letra exatamente no mesmo ritmo (por exemplo, fazer a haste vertical do `B` mais devagar e as barrigas mais rápido). Modelos que comparam ponto fixo com ponto fixo (como SVM ou Regressão Logística achatando os 48 pontos) caem para $\sim 54\text{--}73\%$ de acerto.

O **DTW multivariado** encontra o alinhamento elástico não-linear ótimo entre duas sequências $P$ e $Q$ minimizando a soma das distâncias euclidianas passo a passo dentro de uma **banda de Sakoe-Chiba** ($w = 18$, que impede alinhamentos patológicos):

$$D_{\text{DTW}}(P, Q) = \frac{1}{\max(N, M)} \min_{\pi} \sum_{(i, j) \in \pi} \|P_i - Q_j\|_2$$

Na entrada do DTW, aplicamos três refinamentos cinemáticos (`preparar_para_dtw` e `dtw_lote`):
1. **Ponderação física por transdutor:** peso `1.0` ao giroscópio e `0.35` ao acelerômetro linear (a velocidade angular $\vec{\omega}$ é idêntica em todo o corpo rígido da caneta, enquanto a aceleração linear sofre mais atrito de superfície e efeito de alavanca).
2. ***Derivative DTW* (aceleração angular $\frac{d\vec{\omega}}{du}$, peso `0.30`):** enfatiza pontos de inflexão e cantos agudos do traço, eliminando confusões como `J ↔ D` e `P ↔ D`.
3. **Rampa de final de traço (`0.85 → 1.15`) + 8% de alinhamento temporal direto:** valoriza o terço final da escrita (onde letras de início idêntico como `D/P`, `C/G/O/U`, `B/R` e `E/F` divergem) e preserva a proporção relativa de duração entre sub-traços (impedindo que o DTW estique excessivamente o laço curto do `P` até imitar o `D`).

### 4.2. Kernel Ridge Regression (KRR) sobre Distância DTW
Em vez de decidir apenas pelo vizinho mais próximo (`1-NN`), transformamos as distâncias DTW em uma matriz de similaridade Gaussiana (RBF):

$$K_{ij} = \exp\!\left(-\gamma \, D_{\text{DTW}}(X_i, X_j)^2\right), \qquad \gamma = \frac{1{,}5}{\text{mediana}(D)^2}$$

e resolvemos o classificador linear regularizado com pesos inversamente proporcionais ao número de amostras por classe ($W$), compensando qualquer desbalanceamento:

$$(K W + \lambda I)\,\alpha = Y_{\text{one-hot}}$$

A saída contínua para uma nova letra passa por um *softmax* calibrado para fornecer a **confiança percentual** de cada letra candidata e sinalizar incerteza caso a menor distância DTW ultrapasse o limiar (`LIMIAR_CONFIANCA_DIST = 1.15`).

### 4.3. Otimizações Computacionais para Tempo Real
Com 26 letras (`159` gravações reais $\times 5 = 795$ sequências), três otimizações garantem operação instantânea:
1. **DTW por Frente de Onda Antidiagonal + BLAS (`float32`):** a matriz de custos euclidianos usa identidade algébrica $\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2 a\cdot b$ via `matmul` (BLAS), e a programação dinâmica caminha pelas antidiagonais $s = i + j$ em *slices* contíguos, classificando uma letra contra as 795 referências em **$\sim 45\text{ ms}$**.
2. **LOOCV Analítico em Bloco (Complemento de Schur / Woodbury):** para validar o modelo sem vazamento (*Leave-One-Real-Sample-Out*, removendo simultaneamente o exemplo real e suas 4 rotações sintéticas, $|S| = 5$), invertemos $A = KW + \lambda I$ **uma única vez** ($B = A^{-1}$) e usamos a identidade exata de submatrizes para cada grupo $S$:
   $$\text{scores}(i) = Y_i - \big[(B_{S,S})^{-1}\alpha_S\big]_0$$
   Isso reduz 159 sistemas $790\times 790$ (`38,3 s`) para 159 sistemas minúsculos $5\times 5$ (**`0,34 s` — mais de $110\times$ mais rápido**).
3. **Blitting Gráfico + Cache Incremental:** os sinais ao vivo usam *blitting* de regiões (`~6 ms/quadro` vs. `162 ms` de redesenho completo), e os caches `.npz` em `modelos/` permitem abrir o sistema em **`~0,6 s`**.

---

## 5. Resultados Experimentais e Discussão Crítica

### 5.1. Desempenho nas 26 Letras do Alfabeto (`A–Z`)
Avaliando os **159 arquivos brutos** gravados cobrindo todas as 26 letras maiúsculas (`6 a 8` exemplos por letra) por validação cruzada *Leave-One-Out* estritamente sem vazamento:

- **World-6D + DDTW sem *augmentation*:** `157 / 159` (**`98,7%`**)
- **World-6D + DDTW com *augmentation* físico (`±6°, ±12°`):** **`158 / 159` (`99,4%`)**
- **25 das 26 letras atingiram `100,0%` de acerto** (`A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, V, W, X, Y, Z`), restando apenas 1 outlier isolado em todo o conjunto (`U_003.csv`).

### 5.2. Considerações Biomédicas: *Writer-Dependent* vs. *Writer-Independent*
Do ponto de vista científico de Bioinstrumentação, este sistema opera no paradigma **dependente do utilizador (*Writer-Dependent*)** — análogo à calibração individual utilizada em próteses mioelétricas (EMG) ou interfaces motoras personalizadas:
- A altíssima acurácia (`98,1%`) deve-se à consistência biomecânica intra-sujeito (ordem dos traços, pega e dinâmica articular) aliada à remoção de gravidade e invariância de rotação horizontal do pipeline `World-6D`.
- Entre utilizadores distintos (*Writer-Independent*), a literatura reporta quedas significativas principalmente porque pessoas diferentes executam a mesma letra com **topologias/ordens de traço distintas** (ex.: traçar `O` no sentido horário vs. anti-horário inverte o sinal do giroscópio). Nesses cenários, uma calibração rápida de poucos minutos por utilizador (6 exemplos por letra) restaura o desempenho ótimo.

---

## 6. Como Executar na Apresentação

1. **Para demonstrar a escrita de palavras completas (interface principal de apresentação):**
   ```powershell
   python Projeto\caneta_palavras.py --porta COM10
   ```
   - **Botão 1 / `[ESPAÇO]`:** 1º toque inicia a gravação da letra; 2º toque encerra, mostra o sinal filtrado `World-6D`, classifica e adiciona a letra à palavra atual.
   - **Botão 2 / `[ENTER]`:** conclui a palavra atual (insere espaço), **pronuncia a palavra com voz Neural em Português de Portugal (`pt-PT-RaquelNeural` / `pt-PT-DuarteNeural` via `edge-tts` + cache local MP3)** e inicia a próxima palavra.
   - **Botão 3 / `[BACKSPACE]`:** apaga a última letra caso queira refazê-la (ou cancela uma gravação em andamento).
   - **`[F5]`:** lê toda a frase em voz alta | **`[F6]`:** ativa/silencia a voz | **`[F7]`:** alterna entre voz feminina (`Raquel`) e masculina (`Duarte`) `pt-PT` | **`[F2]`:** recalibra a IMU | **`[DEL]`:** limpa toda a frase.

2. **Para treinar novas letras ou ajustar exemplos individuais (mantido intacto):**
   ```powershell
   python Projeto\caneta.py --porta COM10
   ```

3. **Para auditar os dados e regenerar a matriz de confusão para os slides/relatório:**
   ```powershell
   python Projeto\treinar_modelo.py
   ```
