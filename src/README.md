# Módulos (`src/`)

Código reutilizável em Python, organizado por responsabilidade.

## Módulos

### `utils.py`
Funções utilitárias compartilhadas:
- `load_config(path)`: carrega YAML de configuração
- `seed_everything(seed)`: fixa seeds para reprodutibilidade
- `get_device(prefer_cuda)`: detecta e retorna device (CPU/GPU)
- `ensure_dir(path)`: cria diretório se não existir

### `data_processing.py`
Preparo e validação de dados:
- `normalize_text(text)`: limpeza: lower, strip, NFKC unicode
- `load_train_test(train_path, test_path)`: lê CSVs
- `apply_basic_clean(df)`: adiciona colunas normalizadas
- `stratified_split(df, n_splits, bins)`: split estratificado por bins do rótulo
- `prepare_data()`: orquestrador que reutiliza os anteriores

### `feature_engineering.py`
Embeddings e features para o regressor:
- `encode_pairs(model, df, batch_size)`: gera embeddings com SentenceTransformer
- `cosine_similarity(u, v)`: cosseno entre pares
- `pair_features(u, v)`: 10 features: cosine, dot, L1, L2, Hadamard (mean/std/max), abs_diff (mean/std/max)
- `scale_features(X)`: StandardScaler
- `transform_with_scaler(X, scaler)`: aplica scaler salvo

### `models.py`
Construção e treino de modelos:
- `build_sbert(model_name, max_seq_length)`: carrega modelo base
- `make_examples(df, scale)`: cria InputExample para treino
- `finetune_sbert()`: fine-tuning com CosineSimilarityLoss e validação
- `build_regressor()`: MLPRegressor com hiperparâmetros padrão

## Padrão

Importar dentro dos scripts:
```python
from src.utils import load_config
from src.data_processing import prepare_data
from src.feature_engineering import encode_pairs
from src.models import build_sbert, finetune_sbert
```
