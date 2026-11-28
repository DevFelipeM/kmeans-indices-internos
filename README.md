# Índices internos de validação: silhueta, Davies-Bouldin e Calinski-Harabasz

Código e resultados do artigo "Índice de Silhueta, Davies-Bouldin e Calinski-Harabasz: o que Cada um Mede" (Tema 11, Machine Learning e Data Science, Universidade Tiradentes).

Autores: Felipe Machado Oliveira Moreira, Mario Pinheiro Borges Junior, Pedro Lovatto Zambon, Guilherme Fontes Santos Gonzales. Professor: Sergio Roberto Santos Santana.

## Estrutura

- `codigo/bases_tema11.py`: geração das cinco bases (compacta, alongada, desbalanceada, não convexa e Wine).
- `codigo/experimentos_tema11.py`: experimento principal (k-means com k de 2 a 8, 30 repetições, três índices internos e ARI).
- `codigo/experimentos_extra_tema11.py`: experimentos complementares (sobreposição, diagrama de silhueta, partição verdadeira e outros algoritmos, silhueta por amostragem e método do cotovelo).
- `resultados-tema11/`: resultados brutos em CSV.
- `figuras-tema11/`: figuras do artigo.
- `artigo-tema11-indices-internos.tex` e `.pdf`: fonte LaTeX (modelo SBC) e PDF do artigo.

## Como reproduzir

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python codigo/experimentos_tema11.py          # cerca de 1 minuto
python codigo/experimentos_extra_tema11.py    # cerca de 3 minutos
```

Os scripts gravam os resultados em `resultados-tema11/` e as figuras em `figuras-tema11/`. Todas as sementes aleatórias são fixas.
