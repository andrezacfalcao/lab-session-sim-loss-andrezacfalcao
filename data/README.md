# Dados (`data/`)

Gestão centralizada de dados: brutos, processados e externos.

## Estrutura

```
data/
├── train.csv          ← Dados de treino com rótulos
├── test.csv           ← Dados de teste (sem rótulos)
├── sample_submission.csv
├── raw/               ← Cópias de fontes originais (se houver)
├── processed/         ← Dados depois de limpeza e split
└── external/          ← Vocabulários, word embeddings, etc.
```

## Requisitos para `train.csv` e `test.csv`

### `train.csv`
```
sentence1, sentence2, similarity_score
```
- `sentence1` (string): primeira sentença
- `sentence2` (string): segunda sentença
- `similarity_score` (float): rótulo de 0 a 5

### `test.csv`
```
sentence1, sentence2
```
- `sentence1` (string): primeira sentença
- `sentence2` (string): segunda sentença
- Sem rótulo (queremos prever!)

## O que é `processed/`?

Depois de rodar `prepare_data.py`, aqui fica:
- `train_processed.parquet`: treino com colunas normalizadas (`sentence1_norm`, `sentence2_norm`) e `fold` (para validação cruzada)
- `test_processed.parquet`: teste limpo
- `embeddings/`: pasta com `u_train.npy`, `v_train.npy`, `u_test.npy`, `v_test.npy`

Não versionamos dados processados (veja `.gitignore`).

## Dica

Se seus CSVs têm encoding especial ou delimitadores estranhos, edite `src/data_processing.py` na função `load_train_test()`.
