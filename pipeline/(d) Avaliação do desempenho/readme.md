## Metodologia: Avaliação e Geração de Gráficos 

O foco deste script é a etapa final da metodologia: a **Avaliação de Resultados e Geração de Gráficos**. Ele é responsável por pegar as métricas e matrizes de confusão obtidas na fase de inferência dos modelos (Resultados do (c) Modelagem computacional, obtido no Google Colab) e transformá-las em figuras vetorizadas de alta resolução, prontas para publicação no documento final do TCC.

### Principais Funcionalidades

1. Formatação ABNT
2. Geração de Curva ROC
3. Matrizes de Confusão
4. Exportação Vetorial (PDF)

### Arquivos Gerados

Ao ser executado, o script produzirá dois arquivos na raiz do diretório:

* `avaliacao_patch_vs_paciente2.pdf`: Um painel contendo a Matriz de Confusão por *Patch*, a Matriz de Confusão por Paciente e a Curva ROC comparativa entre os dois níveis.
* `curvas_roc_experimento2_painel.pdf`: Um painel triplo exibindo as curvas ROC comparativas das representações cromáticas (RGB, GrayScale e Canal G) para as três arquiteturas testadas (ResNet50, EfficientNetV2-M e ConvNeXtV2-Base).

## Tecnologias Utilizadas e Dependências

Embora o script tenha sido escrito no Python 3.13.1, ele é perfeitamente retrocompatível com a versão 3.12+ utilizada nos passos anteriores. As dependências específicas para este arquivo são focadas em visualização de dados e métricas:

* **NumPy**
* **Matplotlib**
* **Seaborn**
* **Scikit-learn** (Módulo `metrics`)

```bash
pip install numpy matplotlib seaborn scikit-learn
```
