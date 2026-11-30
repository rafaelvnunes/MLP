---
sessionId: session-261123-014735-124u
---

# Visão Geral

### ✓ Step 1: Funções de perda trocáveis
### ✓ Step 2: Otimizador SGD com Decay
### ✓ Step 3: Hold-out e Validação Cruzada
### ✓ Step 4: Busca de Hiperparâmetros
### ✓ Step 5: Atualizar main() com exemplo integrado
### ✓ Step 6: Testes diretos sem divisão em main()

### Objetivo
Expandir o MLP em `mlp_numpy.py` com quatro capacidades:
1. **Busca de hiperparâmetros** — explorar combinações de learning rate, momentum, épocas, paciência, função de ativação, perda, otimizador e tamanho da camada escondida
2. **Otimizador SGD com Decay** — além do SGD com momentum, adicionar SGD com decay de learning rate
3. **Funções de perda alternativas** — além do MSE, adicionar Cross-Entropy e MAE
4. **Hold-out e validação cruzada** — dividir dados em treino/validação/teste e suportar k-fold

### Padrões Mantidos
- Terminologia Fausset (buffers para bias, sem vetor de bias)
- Treinamento online (amostra por amostra)
- Arquivo único `mlp_numpy.py`, foco em velocidade
- Funções de ativação como callbacks (padrão já existente)

# Design Técnico

### Implementação Atual
O arquivo `mlp_numpy.py` contém:
- Classe `MLP` com `feedforward()`, `backpropagation()`, `weights_update()`, `train()`, `test()`, `loss_function()` (MSE), `early_stop()`
- 6 funções de ativação + derivadas: bipolar_sigmoid, relu, softsign, swish, tanh, tanhshrink
- Leitura de dados: CSV, TXT, NPY
- `main()` com testes diretos de portas lógicas e das variantes de caracteres Fausett, sem divisão dos dados

### Alterações Propostas

**1. Funções de perda trocáveis**
- Adicionar `f_loss` e `f_loss_der` no `__init__()` do MLP
- Refatorar `backpropagation()` para usar a derivada da perda em vez de hardcodear `(y_target - y)`
- Implementar: `mse_loss`, `cross_entropy_loss`, `mae_loss` (com derivadas)

**2. Otimizador SGD com Decay**
- Adicionar `optimizer` no `__init__()` (valores: 'sgd', 'sgd_decay')
- Implementar `sgd_decay_update()` que reduz o learning rate por época: `α_t = α₀ / (1 + decay·epoch)`
- `weights_update()` delega ao otimizador escolhido
- Adicionar parâmetro `lr_decay` no `__init__()` (default: 0.0, sem decay)

**3. Hold-out e Validação Cruzada**
- Função `split_train_test(data, labels, train_ratio=0.8, val_ratio=0.1)` — retorna treino, validação, teste
- Método `cross_validate(k=5)` — k-fold, retorna lista de (acurácia, perda) por fold
- `train()` aceita `split_ratios` para divisão automática

**4. Busca de Hiperparâmetros**
- `grid_search(mlp_template, param_grid, x, y, split_ratios=(0.8, 0.1, 0.1))` — grid exaustivo
- `random_search(mlp_template, param_ranges, n_iter=50, ...)` — amostragem aleatória
- Retornam lista ordenada de resultados: `{params, accuracy, loss, time}`

**5. Testes diretos na `main()`**
- Importar `read_csv` de `file_loader.py` dentro de `main()`
- Treinar e avaliar os três CSVs de portas lógicas e as três variantes Fausett usando todas as amostras
- Não usar hold-out, splitting ou validação cruzada nesse fluxo; apresentar acertos e acurácia no próprio conjunto

### Diagrama de Arquitetura

```mermaid
graph LR
A[main] --> B[file_loader.read_csv]
B --> C[CSVs de portas lógicas e Fausett]
C --> D[treino no conjunto completo]
D --> E[MLP.test por amostra]
E --> F[acertos e acurácia]
```

### Riscos
- **Backprop com perda trocável**: a derivada da perda precisa ser compatível com a derivada da ativação na camada de saída. Cuidado para não duplicar ou omitir termos da regra da cadeia.
- **Cross-Entropy com saída bipolar**: a Cross-Entropy espera saídas em [0, 1], mas a `bipolar_sigmoid` produz [-1, 1]. Será necessário usar uma função de ativação de saída adequada (sigmoid padrão) ou ajustar a fórmula.
- **Grid search exaustivo**: pode ser lento. `random_search` será a recomendação para espaços grandes.