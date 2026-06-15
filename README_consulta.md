# ⚡ Consulta Rápida: Aula 11 — LSTM & Dataset/DataLoader

Guia compacto contendo estruturação de `Dataset`/`DataLoader`, regularização por **Dropout**, limpeza robusta de texto por expressões regulares, classe `nn.LSTM` e roteamento de GPU/CPU (CUDA).

---

## 💻 1. Código Pronto (Drop-in)

### A. Limpeza por Regex e Pipelines `Dataset` / `DataLoader` no PyTorch

```python
import re
import torch
from torch.utils.data import Dataset, DataLoader

# 1. Limpeza robusta por regex (remove pontuações e mantém alfanuméricos)
def limpar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r'[^\w\s]', '', texto) # Remove pontuações
    return texto

def texto_para_sequencia(texto, vocab, max_len=15):
    tokens = limpar_texto(texto).split()
    seq = [vocab.get(token, vocab['<UNK>']) for token in tokens]
    if len(seq) < max_len:
        seq = seq + [vocab['<PAD>']] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

# 2. Classe Dataset para padronização de cargas
class TextoDataset(Dataset):
    def __init__(self, X_textos, y_labels, vocab, max_len=15):
        self.X = [texto_para_sequencia(t, vocab, max_len) for t in X_textos]
        self.y = y_labels

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # Retorna IDs como Long (int64) e Label como Float (float32)
        return torch.tensor(self.X[idx], dtype=torch.long), torch.tensor(self.y[idx], dtype=torch.float32)

# 3. Instanciação com batch_size=2 e pin_memory para aceleração
train_loader = DataLoader(TextoDataset(X_train, y_train, vocab), batch_size=2, shuffle=True, pin_memory=True)
```

### B. Arquitetura da Rede Neural LSTM (`ModeloHateSpeechLSTM`)

```python
import torch.nn as nn

class ModeloHateSpeechLSTM(nn.Module):
    def __init__(self, tamanho_vocab, dimensao_embedding=16, dimensao_oculta=32):
        super(ModeloHateSpeechLSTM, self).__init__()

        # padding_idx=0 blinda o token PAD de atualizações de gradientes
        self.embedding = nn.Embedding(tamanho_vocab, dimensao_embedding, padding_idx=0)

        # Camada LSTM (retorna lstm_out, (hidden, cell))
        self.lstm = nn.LSTM(dimensao_embedding, dimensao_oculta, batch_first=True)

        # Regularização por Dropout (desliga 20% das ativações aleatoriamente no treino)
        self.dropout = nn.Dropout(0.2)

        self.fc = nn.Linear(dimensao_oculta, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [B, T]
        x = self.embedding(x) # saída shape: [B, T, D]

        lstm_out, (hidden, cell) = self.lstm(x)
        # lstm_out shape: [B, T, H]
        # hidden shape: [1, B, H] (último estado oculto h_T)
        # cell shape: [1, B, H] (último estado de célula c_T)

        ultimo_hidden = hidden[-1] # shape: [B, H]

        out = self.dropout(ultimo_hidden)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out.squeeze() # Remove dimensão extra, retornando shape [B]
```

### C. Roteamento de Hardware e Ciclo de Treinamento Estocástico

```python
# 1. Configuração síncrona de GPU/CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
modelo = ModeloHateSpeechLSTM(tamanho_vocab).to(device) # Move pesos para hardware

criterio = nn.BCELoss()
otimizador = optim.Adam(modelo.parameters(), lr=0.01)

# 2. Loop de treino por lotes (batches)
for textos, labels in train_loader:
    # Mover síncronamente os tensores do lote de dados para o mesmo dispositivo
    textos, labels = textos.to(device), labels.to(device)

    otimizador.zero_grad() # 1. Zera gradientes
    previsoes = modelo(textos) # 2. Forward pass
    loss = criterio(previsoes, labels) # 3. Perda
    loss.backward() # 4. Backpropagation
    otimizador.step() # 5. Atualiza pesos
```

---

## 🛠️ 2. Diagnóstico de Erros Comuns (Aula 11)

- **Erro 1:** `RuntimeError: Expected all tensors to be on the same device...`
  - **Causa:** O modelo está na GPU, mas os tensores `textos` ou `labels` gerados pelo DataLoader permaneceram alocados na CPU (ou vice-versa).
  - **Solução:** Certifique-se de aplicar `.to(device)` síncronamente tanto no modelo quanto em todas as variáveis iteradas no loop do dataloader:
    ```python
    textos, labels = textos.to(device), labels.to(device)
    ```

- **Erro 2:** Falsos negativos de inferência de Hate Speech (comentários agressivos sendo classificados como neutros com alta confiança).
  - **Causa:** Ocorrência de OOV (Out-of-Vocabulary). As palavras agressivas de teste não constavam no vocabulário estruturado no treino, sendo mapeadas massivamente para o token genérico `<UNK>`.
  - **Solução:** Expandir o conjunto de dados para incluir mais variedade lexical ou usar embeddings pré-treinados estáticos robustos.

---

## ⚡ 2. Questões de Prova Prováveis (Respostas Rápidas)

**Q1: Qual é a principal vantagem de uma LSTM sobre uma RNN Vanilla?**  
_R:_ A principal vantagem é a sua capacidade de aprender dependências de longo prazo através de um mecanismo de **portões (gates)**. A LSTM possui um estado de célula (`cell state`) que atua como uma "esteira rolante" de informações, permitindo que a informação flua sem grandes alterações, enquanto os portões de entrada, esquecimento e saída regulam precisamente a adição ou remoção de informações, mitigando o problema do desaparecimento de gradientes.

**Q2: O que é Dropout e por que ele é usado em modelos de Deep Learning?**  
_R:_ Dropout é uma técnica de **regularização** que, durante o treinamento, "desliga" (zera) aleatoriamente uma fração das unidades de uma camada a cada passo de atualização. Isso força a rede a não depender excessivamente de neurônios específicos, aprendendo representações mais robustas e distribuídas. Na prática, previne o **overfitting** (sobreajuste) aos dados de treino.

**Q3: Para que serve a classe `DataLoader` no PyTorch e quais suas vantagens?**  
_R:_ A `DataLoader` é uma ferramenta que automatiza o processo de carregar dados em lotes (`batches`) para o treinamento. Suas principais vantagens são:

1.  **Batching:** Agrupa os dados em mini-lotes.
2.  **Shuffling:** Embaralha os dados a cada época para evitar que a ordem influencie o aprendizado.
3.  **Parallelism:** Pode usar múltiplos subprocessos (`num_workers`) para carregar os dados em paralelo, acelerando o treinamento.
4.  **Memory Pining (`pin_memory=True`):** Aloca os dados em memória "pinned", o que acelera a transferência de dados da CPU para a GPU.

**Q4: Qual a função do `padding_idx` na camada `nn.Embedding`?**  
_R:_ O `padding_idx` informa à camada `nn.Embedding` qual ID de token corresponde ao padding. Ao fazer isso, o vetor de embedding associado a esse token de padding não é atualizado durante o treinamento (seu gradiente é sempre zero). Isso economiza recursos e evita que o modelo aprenda uma representação para um token que não tem significado semântico.

---

## ⚡ 3. Questões de Prova Prováveis (Respostas Rápidas)

**Q1: O que muda fisicamente no fluxo do backpropagation ao migrar de RNN para LSTM?**  
_R:_ Na RNN Vanilla, as derivadas parciais envolvem multiplicações matriciais recorrentes cumulativas (provocando desvanecimento do gradiente). Na LSTM, introduz-se a esteira do _Cell State_ ($c_t$) onde as atualizações são lineares e aditivas ($c_t = f_t * c_{t-1} + i_t * \tilde{c}_t$). Na retropropagação, a derivada parcial flui aditivamente por esta esteira, preservando a integridade e magnitude dos gradientes ao longo do tempo.

**Q2: Qual o papel de `Dataset` e `DataLoader` no PyTorch e por que usá-los?**  
_R:_ O `Dataset` gerencia e formata os dados individuais (retorna a tupla processada no `__getitem__`). O `DataLoader` automatiza a logística de carga aglomerando em batches para otimizar hardware GPU, aplicando shuffling estocástico a cada época (embaralha dados de treino para evitar gradientes tendenciosos) e paralelizando em multithreading.

**Q3: Como atua a regularização por Dropout e onde ela é injetada?**  
_R:_ O Dropout zera e desativa aleatoriamente um percentual ($p$) de neurônios a cada batch de treino. Isso elimina co-adaptações espúrias e vícios entre pesos. Em LSTMs, deve ser injetado de forma ideal nas conexões verticais (entre a Embedding e a LSTM, ou entre a LSTM e a Linear).
