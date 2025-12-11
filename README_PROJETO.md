# Projeto: NPCs de IA para Pacman

## 📋 Descrição

Este projeto implementa e compara duas técnicas de Inteligência Artificial para agentes NPCs (Non-Player Characters) jogarem Pacman de forma autônoma:

1. **Minimax com Poda Alpha-Beta**: Algoritmo de busca adversarial que assume jogada ótima dos fantasmas
2. **Q-Learning**: Algoritmo de aprendizado por reforço que aprende através de experiência

O objetivo é analisar o desempenho de cada técnica, comparar suas vantagens e limitações no contexto do jogo Pacman.

## 🎮 Técnicas de IA Implementadas

### 1. Minimax e Alpha-Beta

**Arquivo**: `multiAgents.py`

- **Minimax**: Algoritmo de busca adversarial que explora a árvore de jogo, alternando entre níveis MAX (Pacman) e MIN (fantasmas)
- **Alpha-Beta**: Otimização do Minimax que poda ramos que não podem afetar a decisão final
- **Função de Avaliação**: `betterEvaluationFunction()` que considera:
  - Distância para comida mais próxima
  - Quantidade de comida restante
  - Distância e estado dos fantasmas (perigosos ou assustados)
  - Cápsulas de poder disponíveis
  - Pontuação atual

### 2. Q-Learning

**Arquivo**: `agente_qlearning.py`

- Aprendizado por reforço baseado em experiência
- Tabela Q que mapeia (estado, ação) → valor esperado
- Estratégia epsilon-greedy (exploração vs. exploração)
- Features simplificadas do estado:
  - Região do Pacman no mapa
  - Direção para comida mais próxima
  - Presença de fantasmas próximos
  - Quantidade de comida restante
  - Cápsulas próximas

## 🚀 Como Executar

### Pré-requisitos

- Python 3.x
- Bibliotecas padrão (pickle, random, etc.)

### Executar Minimax

```bash
# Minimax profundidade 2
python pacman.py -p MinimaxAgent -a "depth=2,evalFn=better" -l mediumClassic

# Alpha-Beta profundidade 3
python pacman.py -p AlphaBetaAgent -a "depth=3,evalFn=better" -l mediumClassic

# Ver jogo graficamente (remover -q)
python pacman.py -p MinimaxAgent -a "depth=2,evalFn=better" -l smallClassic
```

### Treinar Q-Learning

```bash
# Treinamento básico (500 episódios)
python treinar_qlearning.py --episodios 500 --layout smallClassic --salvar modelo.pkl

# Treinamento avançado com parâmetros personalizados
python treinar_qlearning.py --episodios 2000 --layout mediumClassic --alpha 0.3 --gamma 0.9 --salvar modelo_avancado.pkl

# Continuar treinamento de modelo existente
python treinar_qlearning.py --episodios 1000 --continuar --salvar modelo.pkl
```

Opções do script de treinamento:
- `--episodios, -e`: Número de episódios de treinamento (default: 1000)
- `--layout, -l`: Layout do mapa (default: mediumClassic)
- `--salvar, -s`: Arquivo para salvar modelo (default: modelo_qlearning.pkl)
- `--continuar, -c`: Continuar de modelo existente
- `--alpha`: Taxa de aprendizado 0.0-1.0 (default: 0.3)
- `--gamma`: Fator de desconto 0.0-1.0 (default: 0.9)

### Testar Q-Learning Treinado

```bash
# Modo teste (sem exploração)
python pacman.py -p AgenteQLearningPacman -a "carregar=modelo.pkl,taxa_exploracao=0.0" -l smallClassic

# Executar 10 jogos
python pacman.py -p AgenteQLearningPacman -a "carregar=modelo.pkl,taxa_exploracao=0.0" -l mediumClassic -n 10 -q
```

### Comparar Agentes

```bash
# Comparação padrão
python comparar_agentes.py --jogos 20 --layouts smallClassic mediumClassic

# Comparação completa
python comparar_agentes.py --jogos 30 --layouts smallClassic mediumClassic openClassic --salvar-csv resultados/comparacao.csv

# Com modelo Q-Learning específico
python comparar_agentes.py --modelo-qlearning meu_modelo.pkl
```

Opções:
- `--jogos, -n`: Número de jogos por configuração (default: 20)
- `--layouts, -l`: Lista de layouts para testar
- `--modelo-qlearning`: Caminho do modelo Q-Learning treinado
- `--fantasmas`: Tipo de fantasma (RandomGhost ou DirectionalGhost)
- `--salvar-csv`: Arquivo CSV para resultados

## 📊 Resultados

Os resultados da comparação são salvos em formato CSV com as seguintes métricas:

- **Taxa de Vitória**: Porcentagem de jogos vencidos
- **Pontuação Média**: Pontuação média nos jogos
- **Tempo Médio**: Tempo médio por jogo
- **Pontuações Min/Max**: Melhor e pior desempenho

### Resultados Obtidos (Preliminares)

| Agente | Layout | Taxa de Vitória | Pontuação Média |
|--------|--------|-----------------|-----------------|
| Minimax (depth=2) | smallClassic | 80% | 1186 |
| AlphaBeta (depth=3) | mediumClassic | 100% | 1844 |
| Q-Learning (500ep) | smallClassic | *em treinamento* | *em treinamento* |

## 📁 Estrutura do Projeto

```
multiagent/
├── multiAgents.py           # Implementação Minimax e Alpha-Beta
├── agente_qlearning.py      # Implementação Q-Learning
├── treinar_qlearning.py     # Script de treinamento Q-Learning
├── comparar_agentes.py      # Script de comparação de agentes
├── pacman.py                # Engine do jogo Pacman
├── game.py                  # Classes base do jogo
├── ghostAgents.py           # Agentes fantasmas
├── layouts/                 # Mapas do jogo
│   ├── smallClassic.lay
│   ├── mediumClassic.lay
│   └── ...
├── resultados/              # Resultados das comparações (criado automaticamente)
└── modelo_*.pkl             # Modelos Q-Learning treinados
```

## 🧠 Conceitos de IA Aplicados

### Busca Adversarial (Minimax/Alpha-Beta)
- **Vantagens**:
  - Comportamento determinístico e previsível
  - Bom desempenho com função de avaliação adequada
  - Não requer treinamento prévio
  
- **Desvantagens**:
  - Custo computacional alto (árvore exponencial)
  - Assume oponente ótimo (pode ser pessimista demais)
  - Limitado pela profundidade de busca

### Aprendizado por Reforço (Q-Learning)
- **Vantagens**:
  - Aprende com experiência (melhora com o tempo)
  - Pode descobrir estratégias não óbvias
  - Adapta-se ao ambiente

- **Desvantagens**:
  - Requer muito treinamento
  - Performance depende da representação de estados
  - Não há garantias de optimalidade

## 🎓 Projeto Acadêmico

Este projeto faz parte da disciplina de Inteligência Artificial para Jogos e tem como objetivo:

1. Implementar técnicas de IA em ambiente de jogo real
2. Comparar abordagens determinísticas vs. aprendizado
3. Analisar trade-offs entre diferentes técnicas
4. Documentar e apresentar resultados

## 📝 Código em Português

Todo o código implementado (classes, funções, variáveis e comentários) está em **português brasileiro** para fins educacionais, facilitando o entendimento dos conceitos.

## 👥 Autor

Paulo Roberto Holanda

---

**Créditos**: Projeto base do Pacman desenvolvido pela UC Berkeley (cs188).
