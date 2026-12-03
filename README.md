# Reconhecimento de sinais isolados de Libras como classificação de séries temporais

Trabalho final da disciplina **Tópicos Especiais em ESSC II — IA Aplicada a Séries Temporais** (PPgCC UERN/UFERSA, 2026).
Autor: Magnus Victor Lopes Felinto de Oliveira.

Cada vídeo do **MINDS-Libras** (20 palavras, 12 sinalizantes, 1.158 vídeos) vira uma **série temporal multivariada** de keypoints do MediaPipe Holistic: **32 instantes × 321 canais**. O objetivo é reconhecer a palavra **em pessoas que nunca apareceram no treino** e descobrir **com que fração do sinal** isso já é possível.

- **Relatório técnico:** [`relatorio/relatorio_tecnico_libras.pdf`](relatorio/relatorio_tecnico_libras.pdf)
- **Vídeo da demonstração:** https://youtu.be/aQ1xyGICamw
- **Repositório:** https://github.com/MagnusFelinto/Series-Temporais-em-LIBRAS

## Do vídeo à série

| Parte | Pontos | × 3 (x, y, z) | Canais |
|---|---|---|---|
| Corpo | 25 | × 3 | 75 |
| Mão dominante: posição (onde a mão está, em relação aos ombros) | 21 | × 3 | 63 |
| Mão dominante: formato (dedos medidos a partir do pulso) | 20 | × 3 | 60 |
| Outra mão: posição | 21 | × 3 | 63 |
| Outra mão: formato | 20 | × 3 | 60 |
| **Total por instante** | | | **321** |

O trecho ativo do sinal (sem o repouso do começo e do fim) é reamostrado em 32 instantes, cerca de 10 por segundo. As coordenadas são normalizadas pelo centro e pela largura dos ombros, e a mão dominante fica sempre nas mesmas colunas. Mão não detectada vira 0 (10,8% dos instantes da mão dominante e 42% da outra).

## Principais resultados

Média de 12 avaliações (4 rodadas por sinalizante × 3 sementes), sempre com sinalizantes ausentes do treino:

| Família | Modelo | F1 macro (%) | Acurácia balanceada (%) |
|---|---|---|---|
| Baseline ingênua | Classe majoritária | 0,5 | 5,0 |
| Baseline clássica | 1-NN + DTW | 61,5 ± 6,0 | 61,8 |
| A · Tabular (32 lags × 321) | Árvore de Decisão | 71,2 ± 2,7 | 72,2 |
| | Random Forest | 89,0 ± 3,6 | 89,8 |
| | XGBoost | 87,6 ± 3,7 | 88,1 |
| B · Convolucional | CNN-1D | 91,6 ± 2,0 | 92,0 |
| | WaveNet | 88,1 ± 2,7 | 88,7 |
| C · Recorrente | SimpleRNN | 50,1 ± 6,4 | 51,5 |
| | LSTM | 79,9 ± 3,7 | 80,9 |
| | GRU | 84,4 ± 3,7 | 85,1 |
| D · Híbrido | Conv1D + GRU | 89,0 ± 2,4 | 89,6 |
| **Melhor combinação** | **CNN-1D sobre a 1ª diferença (Δ)** | **92,6 ± 3,6** | **93,2** |
| E · Bônus I | Transformer de patches multicanal | 90,4 ± 1,9 | 91,0 |
| | PatchTST | 79,0 ± 8,3 | 80,0 |
| E · Bônus II | FCN | 90,8 ± 2,5 | 91,3 |
| | ResNet | 84,7 ± 5,9 | 85,5 |
| | InceptionTime | 87,3 ± 3,2 | 88,0 |

- **Pré-processamento (ablação, um modelo por família: Random Forest, CNN-1D, GRU e Conv1D + GRU):** média móvel e FFT ficam dentro do ruído e pioram a GRU em até 7 pontos. A 1ª diferença melhora só a CNN-1D (+2,2 pontos, Wilcoxon pareado p = 0,034) e derruba os demais em 12,5 a 15,6 pontos, porque apaga a locação da mão. Posição + Δ recupera os demais.
- **Horizonte (classificação antecipada):** com 50% do sinal (~1,5 s), a CNN-1D já tem 90,3% de F1 (91,2% com o sinal inteiro). Com 25%, a estratégia direta (um modelo por horizonte) sobe de 58,0% para 69,6%.
- **Interpretação (CAM):** a evidência está nos instantes 8 a 24, o núcleo do gesto; os dedos da mão dominante têm 1,6× a relevância média por canal.
- **Calibração de hiperparâmetros** e **aumento de dados** não trouxeram ganho; o conjunto de 3 sementes ganha ~1 ponto ao triplo do custo.

Tabelas completas em `resultados/08_tabela_geral.csv`, `resultados/08_resumo_ablacao.csv` e `resultados/08_tabela_horizonte.csv`; figuras do relatório em `figuras/08_*.png`.

## Estrutura

```
notebooks/            00 a 10b, na ordem de execução (cada um é autocontido)
dados/minds_st.npz    séries prontas (gerado pelo notebook 00)
resultados/           tabelas .csv de cada notebook, pesos da CNN-1D (09_pesos) e dados da demo (10_demo)
figuras/              figuras de cada notebook (08_* = versão do relatório)
relatorio/            relatório técnico (.pdf e .docx)
pipeline_keypoints/   código que transforma os vídeos do MINDS nas séries (opcional)
```

| Notebook | Conteúdo | Treino |
|---|---|---|
| 00_preparacao_dados | séries do MINDS, divisão em 4 grupos de sinalizantes, `minds_st.npz` | — |
| 01_analise_exploratoria | caracterização temporal, estacionariedade (ADF/KPSS), ACF/PACF, espectro, RF × XGBoost, agrupamento com DTW | CPU, minutos |
| 02_baselines_arvores | classe majoritária, 1-NN + DTW, Árvore de Decisão, Random Forest, XGBoost | CPU, ~35 min |
| 03_redes_profundas | CNN-1D, WaveNet, SimpleRNN, LSTM, GRU, Conv1D + GRU, curvas de aprendizado | GPU, ~35 min |
| 04_ablacao | média móvel e FFT (com e sem), teste de Wilcoxon pareado | GPU, ~1h45 |
| 05_horizonte | classificação antecipada (12,5% a 100% do sinal): sem adaptação × estratégia direta × modelo único | GPU, ~1h15 |
| 06_calibracao_diferencas | calibração de hiperparâmetros das redes + 1ª diferença (Δ e posição + Δ) | GPU, ~2h30 |
| 07_bonus_patchtst | Bônus I: PatchTST e Transformer de patches multicanal × CNN-1D (ganho × custo) | GPU, ~1h |
| 08_tabela_geral_figuras | tabela geral, resumo da ablação, figuras e tabelas do relatório | — |
| 09_bonus_cnns_aumento_cam | Bônus II: FCN, ResNet, InceptionTime, aumento de dados, conjunto de sementes, CAM e relevância por parte do corpo | GPU |
| 10a_demo_previsoes | previsão ao vivo e CAM de cada vídeo da demonstração (CNN-1D do notebook 09, modelo da rodada em que a pessoa era teste) | ~2 min |
| 10b_demo_video | vídeos da demonstração: esqueleto do MediaPipe + 5 palavras mais prováveis a cada instante | CPU |

## Protocolo (resumo)

- **Divisão por sinalizante** (equivalente, para séries independentes, à divisão cronológica): 4 rodadas; em cada uma, 3 sinalizantes no teste, 2 na validação e 7 no treino. Cada pessoa é testada uma vez e nunca há sorteio aleatório de vídeos.
- **Sem vazamento:** z-score ajustado só no treino de cada rodada; as técnicas de pré-processamento são aplicadas série a série.
- **Hiperparâmetros** escolhidos só na validação; *early stopping* na validação; o teste é usado uma vez.
- **Métricas:** F1 macro, acurácia balanceada e teste de Wilcoxon pareado sobre as 12 avaliações.
- **Sementes fixas** (0, 1, 2). Os treinos em GPU não são bit a bit determinísticos: o mesmo modelo varia cerca de 1 ponto de F1 entre execuções.

## Como reproduzir

```
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_analise_exploratoria.ipynb   # e assim por diante
```

Os notebooks gravam cada treino assim que ele termina e **continuam de onde pararam** se forem interrompidos.

- **Google Colab:** copie a pasta para `Meu Drive/trabalho_series_temporais`. Se o Drive não montar, a primeira célula pede o envio do `minds_st.npz` e a última baixa os resultados em `.zip`.
- **GPU no Windows:** o TensorFlow não usa a GPU no Windows nativo. Use o WSL2 (Ubuntu) com `pip install "tensorflow[and-cuda]"` e aponte o `LD_LIBRARY_PATH` para as bibliotecas NVIDIA do ambiente:
  ```
  export LD_LIBRARY_PATH=$(find <venv>/lib/python3*/site-packages/nvidia -name lib -type d | paste -sd:):/usr/lib/wsl/lib
  ```

### Demonstração (notebooks 10a e 10b)

O **10a** roda no mesmo ambiente dos outros notebooks e usa os pesos em `resultados/09_pesos`. O **10b** precisa do MediaPipe 0.10.14, que exige `numpy < 2`, por isso usa um ambiente separado:

```
python -m venv venv_demo
source venv_demo/bin/activate
pip install -r requirements_demo.txt
python -m ipykernel install --user --name libras
```

O 10b também precisa dos ZIPs originais do MINDS-Libras (ver abaixo); o caminho é definido na variável `ZIPS` do notebook. Os vídeos gerados (`resultados/10_demo/*.mp4`) não vão para o repositório por causa do tamanho; as imagens de cada clipe ficam em `resultados/10_demo/clipes/`, e o vídeo-resumo está no YouTube.

### Dos vídeos às séries (opcional)

O `minds_st.npz` já está no repositório. Para gerá-lo a partir dos vídeos originais (MINDS-Libras, Zenodo, registro 2667329, ~65 GB):

```
cd pipeline_keypoints
pip install -r requirements.txt
python minds_baixar.py --raiz <pasta> --so_minds         # baixa os 12 zips
python minds_extrair.py --raiz <pasta> --sem_malta       # MediaPipe Holistic: 32 frames por vídeo
python montar_dataset.py --raiz <pasta> --so_familia MINDS_ --k_suavizar 1 --saida ../dados/minds_bruto_k1.npz
```

Depois rode o notebook 00. Os zips do MINDS com mais de 4 GB têm deslocamentos internos de 32 bits estourados; o `minds_extrair.py` corrige isso ao abrir cada zip.

## Referências principais

- Rezende, T. M. et al. (2021). Development and validation of a Brazilian sign language database for human gesture recognition. *Neural Computing and Applications*.
- Bontempi, G.; Ben Taieb, S.; Le Borgne, Y.-A. (2013). Machine learning strategies for time series forecasting.
- Nielsen, A. (2019). *Practical Time Series Analysis*. O'Reilly.
- Ismail Fawaz, H. et al. (2019). Deep learning for time series classification: a review. *Data Mining and Knowledge Discovery*.
- Nie, Y. et al. (2023). A time series is worth 64 words: long-term forecasting with Transformers (PatchTST). *ICLR*.
- Kong, X. et al. (2025). Deep learning for time series forecasting: a survey.
