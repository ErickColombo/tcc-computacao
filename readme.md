# Influência das Variações Cromáticas na Classificação de Imagens Histopatológicas de Câncer de Mama Usando Redes Neurais Convolucionais

Repositório contendo o *pipeline* computacional desenvolvido para o Trabalho de Conclusão de Curso (TCC) em Ciência da Computação na **Universidade do Extremo Sul Catarinense (UNESC)**.

* **Autor:** Erick Colombo (`erickcolombo@unesc.net`)
* **Orientador:** Prof. Marlon de Matos de Oliveira (`marlon.oliveira@unesc.net`)

---

## Sobre o Projeto

Este estudo avalia comparativamente o impacto de diferentes representações cromáticas (**RGB**, **Escala de Cinza** e canais isolados **R**, **G** e **B**) na classificação binária de imagens histopatológicas mamárias coradas por H&E, utilizando as arquiteturas **ResNet50**, **EfficientNetV2-M** e **ConvNeXtV2-Base**, com validação diagnóstica ao nível de *patch* e de lâmina/paciente (*Soft Voting*).

---

## Estrutura do Repositório

O código está organizado na pasta `pipeline/`, espelhando exatamente as quatro etapas metodológicas descritas no artigo. **Cada diretório possui seu próprio `README.md` com instruções detalhadas de execução:**

```text
tcc-erickcolombo/
├── figs/                                  # Figuras e gráficos gerados para o artigo
├── pipeline/
│   ├── (a) Aquisição e processamento/     # Extração de tiles, reconstrução de WSIs e geração de rótulos por máscara
│   │   └── readme_parte_1_prepara_o_do_dataset.md
│   │
│   ├── (b) Estruturação dos dados/        # Inventário, divisão estrita por paciente (treino/val/teste) e geração dos patches
│   │   └── readme_parte_2_cria_o_do_dataset.md
│   │
│   ├── (c) Modelagem computacional/       # Notebook de treinamento e inferência (Experimentos 1, 2 e 3)
│   │   └── treinar_modelos.ipynb
│   │
│   └── (d) Avaliação do desempenho/       # Scripts para consolidação de métricas, matrizes de confusão e curvas ROC
│       └── readme_parte_4_avalia_o_e_gr_ficos.md
└── readme.md
```