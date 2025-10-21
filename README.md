[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/spMezNpy)
# mt-lab-session-similaridade-loss

## Aluno
- ANDREZA FALCAO - andreza.mcfalcao@ufrpe.br

## Prerequisites:
* Python

## Overview
1. Nesta atividade prática, você irá aplicar o que aprendeu sobre o **Sentence-BERT (sBERT)** e suas variações de funções de perda (*loss functions*).
2. Seu objetivo é treinar um modelo sBERT para avaliar similaridade de sentenças utilizando alguma outra função de perda, além de justificar sua escolha com base no comportamento que ela incentiva no modelo.
3. Com o modelo treinado, você deve prever o grau de similaridade entre pares de sentenças, gerando um arquivo `submission.csv` com as predições.

## Descrição da atividade
1. Carregar o dataset fornecido [`train.csv`](data/train.csv);
2. Treinar um modelo **sBERT** com alguma *loss*;
3. Gerar embeddings e prever a similaridade entre pares de sentença no conjunto de teste [`test.csv`](data/test.csv);
4. Salvar as previsões no formato solicitado em [`submission.csv`](data/submission.csv).
  - Em caso de dúvidas do formato, acesse o arquivo [`sample_submission.csv`](data/sample_submission.csv).

## Entrega
Cada aluno deve entregar:
- O notebook de treino (`.ipynb`);
- O arquivo de submissão (`submission.csv`);
  - Formato obrigatório:
  ```csv
    index,predictions
    0,4.8123
    1,1.2214
    2,3.9098
  ```

## Avaliação:
Os critérios para a avaliação serão:
- Organização dos notebooks e metodologia experimental
- Técnicas utilizadas no treinamento do modelo sBERT
- Apresentação dos resultados

### Dica: documente bem cada etapa com comentários e markdowns explicativos no notebook, isso conta pontos na avaliação.
