# Scripts CLI (`scripts/`)

Pipeline modular: cada script é responsável por uma etapa.

## Scripts

### 1. `prepare_data.py`
**Propósito**: Leitura, normalização e estratificação dos dados.

```bash
PYTHONPATH=. python scripts/prepare_data.py --config config/config.yaml
```

O que faz:
- Lê `train.csv` e `test.csv`
- Normaliza texto (lower, strip, NFKC)
- Cria splits estratificados por bins do rótulo (K-Fold)
- Salva em `data/processed/train_processed.parquet` e `test_processed.parquet`

### 2. `train_sbert.py`
**Propósito**: Fine-tuning do sBERT base com CosineSimilarityLoss.

```bash
PYTHONPATH=. python scripts/train_sbert.py --config config/config.yaml --fold 0
```

O que faz:
- Carrega modelo base (`all-MiniLM-L6-v2`)
- Usa fold 0 como validação, resto como treino
- Fine-tuning com `CosineSimilarityLoss`
- Salva modelo em `models/minilm6v2_finetuned/`

Dica: rodando múltiplos folds (0, 1, 2...) você treina modelos diferentes para ensemble.

### 3. `encode_pairs.py`
**Propósito**: Gera embeddings dos pares (treino + teste) com o modelo fine-tuned.

```bash
PYTHONPATH=. python scripts/encode_pairs.py --config config/config.yaml --batch_size 128
```

O que faz:
- Carrega modelo de `models/minilm6v2_finetuned/`
- Codifica todas as sentenças em embeddings 384-dim
- Salva `.npy` em `data/processed/embeddings/`

### 4. `train_regressor.py`
**Propósito**: Extrai features dos embeddings e treina MLPRegressor com K-Fold.

```bash
PYTHONPATH=. python scripts/train_regressor.py --config config/config.yaml
```

O que faz:
- Carrega embeddings `u_train.npy`, `v_train.npy`
- Computa 10 features por par
- Treina 5 MLPRegressors com K-Fold (cada fold usa 4 partes treino, 1 validação)
- Salva pipeline (5 modelos + scaler) em `models/regressor_mlp.joblib`
- Imprime **MSE OOF** (out-of-fold)

### 5. `predict.py`
**Propósito**: Predição no teste usando pipeline treinado.

```bash
PYTHONPATH=. python scripts/predict.py --config config/config.yaml
```

O que faz:
- Carrega sBERT e regressor
- Codifica pares de teste
- Computa features
- Prediz com média dos 5 regressores
- Salva `submission.csv` com colunas `index,predictions`

### 6. `make_submission.py`
**Propósito**: Valida formato do submission.

```bash
python scripts/make_submission.py --path submission.csv
```

O que faz:
- Lê `submission.csv`
- Verifica se tem colunas `index` e `predictions`
- Printa primeiras linhas

## Fluxo Completo

```bash
PYTHONPATH=. python scripts/prepare_data.py --config config/config.yaml
PYTHONPATH=. python scripts/train_sbert.py --config config/config.yaml --fold 0
PYTHONPATH=. python scripts/encode_pairs.py --config config/config.yaml --batch_size 128
PYTHONPATH=. python scripts/train_regressor.py --config config/config.yaml
PYTHONPATH=. python scripts/predict.py --config config/config.yaml
python scripts/make_submission.py --path submission.csv
```

Cada script é independente (dentro da sequência) e reutiliza `config.yaml`.
