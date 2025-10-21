# Notebooks (`notebooks/`)

Espaço para análise exploratória, documentação e reprodução do pipeline.

## `00_sbert_sts.ipynb`

Notebook principal end-to-end que:
1. Prepara dados (limpeza, splits)
2. Fine-tuna o sBERT
3. Gera embeddings
4. Treina regressor
5. Faz predições
6. Visualiza resultados

**Características**:
- Bem documentado com markdown explicativo
- Comentários nas células de código
- Gráficos interativos (distribuição, histograma, UMAP, rede de sentenças)
- Usa `config.yaml` (caminhos relativos)

**Como rodar**:
```bash
jupyter notebook notebooks/00_sbert_sts.ipynb
```

Selecione o kernel `Python (sbert-sts)` e execute as células em sequência.

**Dica**: Pode rodar parcialmente (ex: pule o fine-tuning se já treinou, rode só os gráficos).

## Futuro

Se quiser explorar:
- Análise de pares ambíguo (score meio, alta variância)
- Comparação com modelos diferentes
- Ablação de features
- Cross-encoder + ensemble

Crie novos notebooks em `notebooks/` e documente bem!
