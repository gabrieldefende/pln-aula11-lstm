# Aula 11 — LSTM para Detecção de Discurso de Ódio

## Objetivo da aula

Evoluir das RNNs simples para **LSTM (Long Short-Term Memory)** no PyTorch, aplicando a classificação de **discurso de ódio** com `Dataset`, `DataLoader`, Dropout, pré-processamento com regex e suporte a GPU (CUDA).

## Conteúdo do repositório

| Arquivo | Descrição |
|---------|-----------|
| `aula11.ipynb` | Notebook principal: LSTM, treinamento em batches e inferência |

## O que foi aprendido

- Diferença entre **Vanilla RNN** e **LSTM** (cell state, gates, gradiente)
- Pré-processamento com **regex** (`re.sub`) para limpeza de pontuação
- Classes **`Dataset`** e **`DataLoader`** do PyTorch
- Arquitetura `nn.LSTM` com `padding_idx=0` na camada de embedding
- **Dropout** como técnica de regularização
- Movimentação de tensores entre **CPU e GPU** com `.to(device)`
- Impacto de **OOV** (palavras fora do vocabulário) na generalização

## Dependências

```bash
pip install torch pandas numpy scikit-learn
```

## Como executar

1. Abra `aula11.ipynb` e execute as células sequencialmente.
2. O notebook usa um dataset pequeno de demonstração; resultados ilustram conceitos, não produção.
3. Se houver GPU NVIDIA com CUDA, o treinamento será acelerado automaticamente.

## Material complementar

Consulte `README_consulta.md` para teoria das portas LSTM, análise de falhas e questões de prova.
