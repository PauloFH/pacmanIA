# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        return successorGameState.getScore()

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Retorna a ação minimax do estado atual usando self.depth e self.evaluationFunction.
        
        Implementação em Português:
        - valor_max(): turno do Pacman (maximizador)
        - valor_min(): turno dos fantasmas (minimizadores)
        """
        
        def valor_max(estado, profundidade_atual):
            """
            Função MAX: Pacman quer maximizar a pontuação
            """
            # Condições de parada: vitória, derrota ou profundidade máxima
            if estado.isWin() or estado.isLose() or profundidade_atual == self.depth:
                return self.evaluationFunction(estado)
            
            acoes_legais = estado.getLegalActions(0)  # 0 = Pacman
            
            # Inicializa com valor muito baixo
            valor_maximo = float('-inf')
            
            # Testa todas as ações possíveis do Pacman
            for acao in acoes_legais:
                estado_sucessor = estado.generateSuccessor(0, acao)
                # Após Pacman jogar, é a vez do primeiro fantasma (agente 1)
                valor = valor_min(estado_sucessor, profundidade_atual, 1)
                valor_maximo = max(valor_maximo, valor)
            
            return valor_maximo
        
        def valor_min(estado, profundidade_atual, indice_agente):
            """
            Função MIN: Fantasmas querem minimizar a pontuação do Pacman
            """
            # Condições de parada
            if estado.isWin() or estado.isLose():
                return self.evaluationFunction(estado)
            
            acoes_legais = estado.getLegalActions(indice_agente)
            
            # Inicializa com valor muito alto
            valor_minimo = float('inf')
            
            # Testa todas as ações possíveis do fantasma atual
            for acao in acoes_legais:
                estado_sucessor = estado.generateSuccessor(indice_agente, acao)
                
                # Verifica se é o último fantasma
                if indice_agente == estado.getNumAgents() - 1:
                    # Último fantasma: volta para o Pacman e aumenta profundidade
                    valor = valor_max(estado_sucessor, profundidade_atual + 1)
                else:
                    # Ainda há fantasmas: passa para o próximo fantasma
                    valor = valor_min(estado_sucessor, profundidade_atual, indice_agente + 1)
                
                valor_minimo = min(valor_minimo, valor)
            
            return valor_minimo
        
        # Encontra a melhor ação para o Pacman no estado raiz
        acoes_legais = gameState.getLegalActions(0)
        melhor_acao = None
        melhor_valor = float('-inf')
        
        for acao in acoes_legais:
            estado_sucessor = gameState.generateSuccessor(0, acao)
            # Inicia com profundidade 0 e primeiro fantasma (agente 1)
            valor = valor_min(estado_sucessor, 0, 1)
            
            if valor > melhor_valor:
                melhor_valor = valor
                melhor_acao = acao
        
        return melhor_acao

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Retorna a ação minimax com poda alpha-beta usando self.depth e self.evaluationFunction.
        
        A poda alpha-beta elimina ramos da árvore que não podem afetar a decisão final,
        melhorando significativamente a performance sem alterar o resultado.
        """
        
        def valor_max_com_poda(estado, profundidade_atual, alpha, beta):
            """
            Função MAX com poda: Pacman quer maximizar a pontuação
            - alpha: melhor valor já encontrado para MAX no caminho até aqui
            - beta: melhor valor já encontrado para MIN no caminho até aqui
            """
            # Condições de parada
            if estado.isWin() or estado.isLose() or profundidade_atual == self.depth:
                return self.evaluationFunction(estado)
            
            acoes_legais = estado.getLegalActions(0)
            valor_maximo = float('-inf')
            
            for acao in acoes_legais:
                estado_sucessor = estado.generateSuccessor(0, acao)
                valor = valor_min_com_poda(estado_sucessor, profundidade_atual, 1, alpha, beta)
                valor_maximo = max(valor_maximo, valor)
                
                # Poda: se o valor máximo é maior que beta, MIN não escolherá este ramo
                if valor_maximo > beta:
                    return valor_maximo
                
                # Atualiza alpha (melhor garantia de MAX)
                alpha = max(alpha, valor_maximo)
            
            return valor_maximo
        
        def valor_min_com_poda(estado, profundidade_atual, indice_agente, alpha, beta):
            """
            Função MIN com poda: Fantasmas querem minimizar a pontuação do Pacman
            """
            # Condições de parada
            if estado.isWin() or estado.isLose():
                return self.evaluationFunction(estado)
            
            acoes_legais = estado.getLegalActions(indice_agente)
            valor_minimo = float('inf')
            
            for acao in acoes_legais:
                estado_sucessor = estado.generateSuccessor(indice_agente, acao)
                
                # Verifica se é o último fantasma
                if indice_agente == estado.getNumAgents() - 1:
                    valor = valor_max_com_poda(estado_sucessor, profundidade_atual + 1, alpha, beta)
                else:
                    valor = valor_min_com_poda(estado_sucessor, profundidade_atual, indice_agente + 1, alpha, beta)
                
                valor_minimo = min(valor_minimo, valor)
                
                # Poda: se o valor mínimo é menor que alpha, MAX não escolherá este ramo
                if valor_minimo < alpha:
                    return valor_minimo
                
                # Atualiza beta (melhor garantia de MIN)
                beta = min(beta, valor_minimo)
            
            return valor_minimo
        
        # Encontra a melhor ação com poda alpha-beta
        acoes_legais = gameState.getLegalActions(0)
        melhor_acao = None
        melhor_valor = float('-inf')
        alpha = float('-inf')
        beta = float('inf')
        
        for acao in acoes_legais:
            estado_sucessor = gameState.generateSuccessor(0, acao)
            valor = valor_min_com_poda(estado_sucessor, 0, 1, alpha, beta)
            
            if valor > melhor_valor:
                melhor_valor = valor
                melhor_acao = acao
            
            # Atualiza alpha no nível raiz
            alpha = max(alpha, melhor_valor)
        
        return melhor_acao

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

def betterEvaluationFunction(currentGameState: GameState):
    """
    Função de avaliação avançada que considera múltiplos fatores do jogo.
    
    DESCRIÇÃO:
    Esta função avalia um estado do jogo combinando:
    1. Pontuação atual (base)
    2. Distância para comida mais próxima (quanto mais perto, melhor)
    3. Quantidade de comida restante (menos comida é melhor)
    4. Distância para fantasmas (longe é melhor, a menos que estejam assustados)
    5. Cápsulas de poder disponíveis (menos é melhor, pois já foram usadas)
    
    Retorna um valor único que representa a qualidade do estado.
    Valores maiores = estados melhores para o Pacman.
    """
    # Informações básicas do estado
    posicao_pacman = currentGameState.getPacmanPosition()
    comidas = currentGameState.getFood()
    estados_fantasmas = currentGameState.getGhostStates()
    capsulas = currentGameState.getCapsules()
    pontuacao = currentGameState.getScore()
    
    # ===== FATOR 1: Distância para a comida mais próxima =====
    lista_comidas = comidas.asList()
    if len(lista_comidas) > 0:
        distancias_comida = [manhattanDistance(posicao_pacman, comida) for comida in lista_comidas]
        distancia_comida_proxima = min(distancias_comida)
    else:
        # Sem comida = já ganhou (valor muito alto)
        distancia_comida_proxima = 0
    
    # ===== FATOR 2: Quantidade de comida restante =====
    quantidade_comida = len(lista_comidas)
    
    # ===== FATOR 3: Distância para fantasmas =====
    perigo_fantasmas = 0
    bonus_fantasmas_assustados = 0
    
    for fantasma in estados_fantasmas:
        distancia_fantasma = manhattanDistance(posicao_pacman, fantasma.getPosition())
        
        if fantasma.scaredTimer > 0:
            # Fantasma assustado: é bom estar perto (bônus)
            if distancia_fantasma < fantasma.scaredTimer:
                bonus_fantasmas_assustados += 100 / (distancia_fantasma + 1)
        else:
            # Fantasma perigoso: quanto mais perto, maior o perigo
            if distancia_fantasma < 3:
                perigo_fantasmas += (3 - distancia_fantasma) * 50
    
    # ===== FATOR 4: Cápsulas de poder =====
    quantidade_capsulas = len(capsulas)
    
    # ===== COMBINAÇÃO DOS FATORES COM PESOS =====
    # Valores positivos aumentam a avaliação, negativos diminuem
    avaliacao = pontuacao  # Base: pontuação do jogo
    avaliacao -= distancia_comida_proxima * 2  # Penalidade por estar longe da comida
    avaliacao -= quantidade_comida * 10  # Penalidade por comida restante
    avaliacao -= perigo_fantasmas  # Penalidade por fantasmas próximos
    avaliacao += bonus_fantasmas_assustados  # Bônus por caçar fantasmas assustados
    avaliacao -= quantidade_capsulas * 15  # Penalidade leve por cápsulas não usadas
    
    return avaliacao

# Abbreviation
better = betterEvaluationFunction
