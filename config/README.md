# Configuração (`config/`)

Aqui reside `config.yaml`, o arquivo central que controla todo o pipeline.

## O que tem aqui?

**`config.yaml`**: Um único arquivo YAML que reúne:
- Caminhos (`paths`): onde estão dados, modelos, saídas
- Modelo base (`model`): qual sBERT usar, tamanho de sequência, normalização
- Treino (`training`): epochs, batch size, learning rate, warmup
- Perda (`loss`): tipo e escala de rótulos
- Avaliação (`eval`): número de folds, bins para estratificação
- Device (`device`): se usa GPU ou CPU

## Como editar?

Basta abrir `config.yaml` e mudar os valores. Por exemplo:
- Mais epochs? Mude `training.num_epochs` de 3 para 5.
- Batch maior? Mude `training.train_batch_size`.
- Outro modelo? Mude `model.base` para outro da [HuggingFace](https://huggingface.co/sentence-transformers).

## Padrão

O arquivo usa caminhos **relativos** ao raiz do projeto, então:
- `data` → `data/`
- `processed_dir` → `data/processed/`
- `models_dir` → `models/`

Tudo fica robusto e portável.
