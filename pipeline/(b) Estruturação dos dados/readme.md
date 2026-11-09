## Metodologia e Pipeline de Dados: Criação do Dataset para Treinamento

O foco dos scripts presentes neste repositório é a etapa de **Criação do Dataset para treinamento**, que processa as imagens previamente extraídas e rotuladas, preparando-as de forma estruturada para consumo pelos modelos de aprendizado profundo (*Deep Learning*).

O pipeline de **Criação do Dataset para treinamento** é composto por 3 etapas automatizadas (numeradas de 6 a 8):

6. **Inventário e Caracterização dos Pacientes:**
   Realiza a varredura completa da estrutura do dataset gerado na etapa anterior, identificando automaticamente todos os pacientes disponíveis. Para cada paciente, são contabilizados os patches pertencentes às classes `NORMAL`, `BORDA` e `TUMOR`, além da classificação diagnóstica da lâmina (`MGN` para maligno e `BGN` para benigno). O resultado é consolidado em um arquivo `pacientes.csv`, utilizado como base para as etapas posteriores de balanceamento e divisão dos dados.

7. **Separação Estratificada dos Pacientes (Train/Validation/Test):**
   Executa a divisão do conjunto de pacientes em três subconjuntos independentes: treinamento, validação e teste. Diferentemente de abordagens baseadas em patches individuais, a separação é realizada em nível de paciente, evitando vazamento de informação (*data leakage*) entre os conjuntos. Além disso, o algoritmo considera a quantidade de patches disponíveis em cada paciente, buscando uma distribuição equilibrada tanto do número de amostras quanto das classes diagnósticas entre os subconjuntos.

8. **Consolidação dos Patches e Metadados:**
   Integra as informações provenientes dos arquivos de inventário, dos arquivos de divisão dos pacientes e dos arquivos de rotulagem gerados durante a preparação do dataset. Nesta etapa é criado um arquivo mestre (`patches_master.csv`) contendo todas as informações necessárias para o treinamento dos modelos, incluindo identificação do paciente, classificação diagnóstica, coordenadas espaciais do patch, percentual tumoral, classe do patch, conjunto de pertencimento (treino, validação ou teste) e caminho completo da imagem correspondente.

## Tecnologias Utilizadas e Dependências

As dependências para execução desta etapa são as **mesmas do pipeline anterior (arquivos 1 ao 5)**, fundamentadas em:

- **Python 3.12.9**
- **NumPy**
- **Pillow (PIL)**

*Recomenda-se a utilização do mesmo ambiente virtual (`venv`) configurado anteriormente, com os pacotes do `requirements.txt` instalados.*

## Instruções de Execução

Os scripts de **Criação do Dataset para treinamento** devem ser executados rigorosamente seguindo a ordem numérica de sua nomenclatura (do script 6 ao 8), pois cada etapa depende diretamente dos arquivos e metadados (`.csv`) gerados pela etapa imediatamente anterior.
