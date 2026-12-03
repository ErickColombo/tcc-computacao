# Etapa (c) — Modelagem Computacional

Este diretório contém o notebook `treinar_modelos.ipynb`, responsável pelo treinamento, validação e teste das Redes Neurais Convolucionais (**ResNet50**, **EfficientNetV2-M** e **ConvNeXtV2-Base**) nas diferentes representações cromáticas avaliadas no estudo.

---

## 1. Preparação dos Arquivos e Upload

Como o treinamento exige aceleração por GPU, o fluxo foi estruturado para execução no **Google Colaboratory** integrado ao **Google Drive**:

1. **Compactação da Base de Dados:**
   Após concluir as etapas `(a)` e `(b)` do *pipeline*, compacte a pasta contendo os *patches* (`dataset_preparado/`) juntamente com a pasta `outputs/` (que contém o arquivo `patches_master_atualizado.csv`) em um único arquivo nomeado exatamente como:
   ```text
   tcc_dataset_novo.rar
   ```
2. **Upload no Google Drive e Google Colab:**
   * Faça o upload do arquivo `tcc_dataset_novo.rar` na raiz do seu **Google Drive** (`Meu Drive/tcc_dataset_novo.rar`).
   * Baixe o arquivo `treinar_modelos.ipynb` desta pasta, acesse o [Google Colab](https://colab.research.google.com/) e faça o upload do notebook.
   * No Google Colab, configure o ambiente de execução para utilizar **GPU** (*Ambiente de execução > Alterar o tipo de ambiente de execução > GPU T4*).

---

## 2. Estrutura do Notebook (Execução Sequencial dos 4 Blocos)

O notebook está dividido em **4 células principais** que devem ser executadas em sequência:

### Bloco 1 (Célula 0) — Montagem do Drive e Extração do `.rar`
* Conecta o Google Colab ao Google Drive (`/content/drive`).
* Localiza o arquivo `/content/drive/MyDrive/tcc_dataset_novo.rar` e extrai todo o seu conteúdo para o disco local da máquina virtual (`/content/projeto_tcc/`), garantindo leitura rápida de I/O durante o treinamento.
* Verifica automaticamente a presença do arquivo `patches_master_atualizado.csv`.

### Bloco 2 (Célula 1) — Seleção de Modelos, Representações e Hiperparâmetros
* Define o dicionário global `CONFIG` utilizado nos Experimentos 1 e 2.
* **`fila_treinamento`:** Permite descomentar quais combinações de arquitetura (`resnet50`, `efficientnet_v2`, `convnext_v2`) e representação cromática (`canal_r`, `canal_g`, `canal_b`, `rgb`, `grayscale`) serão treinadas em fila:
  * **Experimento 1:** `resnet50` com `canal_r`, `canal_g` e `canal_b`.
  * **Experimento 2:** `resnet50`, `efficientnet_v2` e `convnext_v2` com `rgb`, `grayscale` e `canal_g`.
* **`hiperparametros`:** Centraliza os hiperparâmetros padronizados do estudo (`resolucao: 256`, `batch_size: 16`, `epochs_max: 50`, `patience_early_stopping: 5`, `patience_scheduler: 3`, `lr_backbone: 1e-5`, `lr_classifier: 1e-4` e `weight_decay: 1e-4`).

### Bloco 3 (Célula 2) — Treinamento e Avaliação ao Nível de *Patch* (Experimentos 1 e 2)
* Executa automaticamente a fila configurada na célula anterior.
* Realiza a adaptação da primeira camada convolucional para entradas monocromáticas (soma dos pesos pré-treinados $W_R + W_G + W_B$), aplica *Data Augmentation* no treino e executa o ciclo de otimização com *Early Stopping*.
* Salva automaticamente no Google Drive (`/content/drive/MyDrive/resultados_tcc_novo/`):
  * Os melhores pesos de cada modelo (`.pth`);
  * O histórico de perda por época (`historico_epocas.csv`) e logs detalhados (`log_treinamento.txt`);
  * A tabela consolidada (`tabela_resumo_patch.csv`) e o arquivo `relatorio_metricas.txt` contendo as métricas (Acurácia, Sensibilidade, Especificidade, Precisão, *F1-Score*, AUC-ROC, VP, VN, FP e FN) e as **linhas já formatadas para tabelas LaTeX**.

### Bloco 4 (Célula 4) — Treinamento e Avaliação ao Nível de *Patch* e Paciente/Lâmina (Experimento 3[EXP. REMOVIDO DA VERSÃO FINAL DO ARTIGO, SUGESTÃO DE APROFUNDAR EM UM ARTIGO A PARTE COM DEMAIS EXPERIMENTOS CORRELACIONADOS])
* Bloco independente dedicado à validação clínica consolidada por lâmina/paciente (**Experimento 3**).
* Basta definir em seu dicionário `CONFIG` o melhor modelo monocromático selecionado no Experimento 2 (`"modelo_escolhido": "convnext_v2"` e `"modo_imagem": "canal_g"`) e apontar para o CSV extraído (`patches_master_atualizado.csv`).
* Realiza o treinamento e avalia o conjunto de teste tanto ao **nível de *patch*** ($n = 4.414$) quanto ao **nível de lâmina/paciente** ($n = 25$) via **Votação Suave (*Soft Voting*)** e *Hard Voting*.
* Exporta o detalhamento individual por lâmina (`diagnostico_por_lamina.csv`) e o painel comparativo com matrizes de confusão e curvas ROC.

---

## 3. Integração com o Artigo e com a Etapa (d)

Os relatórios e arquivos CSV gerados na saída dos Blocos 3 e 4 foram utilizados diretamente para a construção das tabelas de resultados e análises estatísticas do TCC.

Além disso, os valores de métricas, matrizes de confusão e pontuações de AUC-ROC obtidos nesta etapa podem ser diretamente incorporados ao script `geracao_figuras_tcc.py`, localizado na pasta **`(d) Avaliação do desempenho`**, para gerar as figuras finais padronizadas do artigo.
