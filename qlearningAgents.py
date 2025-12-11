# agente_qlearning.py
# -------------------
# Implementação de um agente Pacman usando Q-Learning (Aprendizado por Reforço)
# Todo o código está em português para fins educacionais

from game import Agent, Directions
from pacman import GameState
from util import manhattanDistance
import random
import pickle
import os


class AgenteQLearningPacman(Agent):
    """
    Agente Pacman que aprende a jogar usando Q-Learning (Aprendizado por Reforço).
    
    O agente aprende através da experiência, atualizando uma tabela Q que mapeia
    pares (estado, ação) para valores esperados de recompensa.
    
    Hiperparâmetros:
    - taxa_aprendizado (alpha): quão rapidamente o agente aprende (0.0 a 1.0)
    - fator_desconto (gamma): importância de recompensas futuras (0.0 a 1.0)
    - taxa_exploracao (epsilon): probabilidade de exploração vs. exploração
    """
    
    def __init__(self, 
                 taxa_aprendizado=0.5,
                 fator_desconto=0.8, 
                 taxa_exploracao=1.0,
                 decaimento_epsilon=0.998,
                 carregar=None):
        """
        Inicializa o agente Q-Learning
        
        Args:
            taxa_aprendizado: alpha, controla velocidade de aprendizado
            fator_desconto: gamma, importância de recompensas futuras
            taxa_exploracao: epsilon inicial, probabilidade de ação aleatória
            decaimento_epsilon: fator de redução de epsilon após cada episódio
            carregar: caminho para arquivo com modelo Q treinado
        """
        super().__init__()
        
        # Hiperparâmetros
        self.taxa_aprendizado = float(taxa_aprendizado)
        self.fator_desconto = float(fator_desconto)
        self.taxa_exploracao = float(taxa_exploracao)
        self.decaimento_epsilon = float(decaimento_epsilon)
        
        # Tabela Q: mapeia (estado, acao) -> valor_q
        self.tabela_q = {}
        
        # Estado e ação anteriores (para atualização)
        self.estado_anterior = None
        self.acao_anterior = None
        
        # Contador de episódios
        self.episodios = 0
        
        # Carregar modelo pré-treinado se especificado
        if carregar:
            self.carregar_modelo(carregar)
    
    def extrair_features(self, estado_jogo):
        """
        Extrai features OTIMIZADAS do estado do jogo.
        
        OTIMIZAÇÃO: Features mais simples e focadas apenas no essencial:
        - Direção para comida próxima
        - Distância para fantasma mais próximo
        - Comida nas direções cardeais
        
        Returns:
            tupla hashable representando o estado
        """
        posicao_pacman = estado_jogo.getPacmanPosition()
        comidas = estado_jogo.getFood()
        fantasmas = estado_jogo.getGhostStates()
        paredes = estado_jogo.getWalls()
        
        x, y = int(posicao_pacman[0]), int(posicao_pacman[1])
        
        # Feature 1: Direções onde há COMIDA (até 2 células de distância)
        comida_norte = False
        comida_sul = False
        comida_leste = False
        comida_oeste = False
        
        for dist in range(1, 3):
            # Norte
            if y + dist < comidas.height and comidas[x][y + dist]:
                comida_norte = True
            # Sul  
            if y - dist >= 0 and comidas[x][y - dist]:
                comida_sul = True
            # Leste
            if x + dist < comidas.width and comidas[x + dist][y]:
                comida_leste = True
            # Oeste
            if x - dist >= 0 and comidas[x - dist][y]:
                comida_oeste = True
        
        # Feature 2: Distância para fantasma mais próximo (discretizada)
        distancia_min_fantasma = 999
        direcao_fantasma = None
        
        for fantasma in fantasmas:
            if fantasma.scaredTimer == 0:  # Só fantasmas perigosos
                gx, gy = fantasma.getPosition()
                dist = manhattanDistance((x, y), (gx, gy))
                if dist < distancia_min_fantasma:
                    distancia_min_fantasma = dist
                    # Determina direção do fantasma
                    if abs(gx - x) > abs(gy - y):
                        direcao_fantasma = 'L' if gx > x else 'O'
                    else:
                        direcao_fantasma = 'N' if gy > y else 'S'
        
        # Discretiza distância do fantasma
        if distancia_min_fantasma <= 1:
            dist_fantasma = 'MUITO_PERTO'  # PERIGO!
        elif distancia_min_fantasma <= 3:
            dist_fantasma = 'PERTO'
        elif distancia_min_fantasma <= 6:
            dist_fantasma = 'MEDIO'
        else:
            dist_fantasma = 'LONGE'
        
        # Feature 3: Paredes nas direções adjacentes
        parede_norte = paredes[x][y + 1] if y + 1 < paredes.height else True
        parede_sul = paredes[x][y - 1] if y - 1 >= 0 else True
        parede_leste = paredes[x + 1][y] if x + 1 < paredes.width else True
        parede_oeste = paredes[x - 1][y] if x - 1 >= 0 else True
        
        # Retorna tupla simplificada
        return (
            # Comida nas direções
            comida_norte, comida_sul, comida_leste, comida_oeste,
            # Informação de fantasma
            dist_fantasma, direcao_fantasma,
            # Paredes (para evitar becos sem saída)
            parede_norte, parede_sul, parede_leste, parede_oeste
        )
    
    def obter_valor_q(self, estado, acao):
        """
        Retorna o valor Q para o par (estado, ação).
        Se não existe na tabela, retorna 0.0
        """
        chave = (estado, acao)
        return self.tabela_q.get(chave, 0.0)
    
    def definir_valor_q(self, estado, acao, valor):
        """
        Define o valor Q para o par (estado, ação)
        """
        chave = (estado, acao)
        self.tabela_q[chave] = valor
    
    def escolher_acao(self, estado, acoes_legais):
        """
        Escolhe uma ação usando estratégia epsilon-greedy:
        - Com probabilidade epsilon: ação aleatória (exploração)
        - Caso contrário: melhor ação conhecida (exploração)
        """
        # Exploração: ação aleatória
        if random.random() < self.taxa_exploracao:
            return random.choice(acoes_legais)
        
        # Exploração: melhor ação
        valores_q = [self.obter_valor_q(estado, acao) for acao in acoes_legais]
        valor_maximo = max(valores_q)
        
        # Se há empate, escolhe aleatoriamente entre as melhores
        melhores_acoes = [acao for acao, valor in zip(acoes_legais, valores_q) 
                         if valor == valor_maximo]
        
        return random.choice(melhores_acoes)
    
    def atualizar_q(self, estado, acao, recompensa, proximo_estado, proximas_acoes):
        """
        Atualiza o valor Q usando a fórmula do Q-Learning:
        Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]
        
        Args:
            estado: estado atual
            acao: ação tomada
            recompensa: recompensa recebida
            proximo_estado: estado resultante
            proximas_acoes: ações possíveis no próximo estado
        """
        # Valor Q atual
        q_atual = self.obter_valor_q(estado, acao)
        
        # Melhor valor Q futuro
        if len(proximas_acoes) > 0:
            valores_q_futuros = [self.obter_valor_q(proximo_estado, proxima_acao) 
                                for proxima_acao in proximas_acoes]
            max_q_futuro = max(valores_q_futuros)
        else:
            # Estado terminal
            max_q_futuro = 0.0
        
        # Fórmula Q-Learning
        novo_q = q_atual + self.taxa_aprendizado * (
            recompensa + self.fator_desconto * max_q_futuro - q_atual
        )
        
        self.definir_valor_q(estado, acao, novo_q)
    
    def getAction(self, estado_jogo):
        """
        Método principal chamado a cada turno do jogo.
        
        OTIMIZAÇÃO: Reward shaping - recompensas intermediárias por aproximação
        """
        # Extrai features do estado atual
        estado_atual = self.extrair_features(estado_jogo)
        acoes_legais = estado_jogo.getLegalActions(0)  # 0 = Pacman
        
        # Remove STOP das ações (Pacman deve sempre se mover)
        if Directions.STOP in acoes_legais and len(acoes_legais) > 1:
            acoes_legais.remove(Directions.STOP)
        
        # Escolhe ação
        acao = self.escolher_acao(estado_atual, acoes_legais)
        
        # Atualiza Q-Learning com experiência anterior (se houver)
        if self.estado_anterior is not None:
            # Recompensa base (mudança na pontuação)
            recompensa = estado_jogo.getScore() - self.pontuacao_anterior
            
            # REWARD SHAPING: Recompensas intermediárias para guiar aprendizado
            # Bônus por se aproximar de comida
            comidas = estado_jogo.getFood().asList()
            if len(comidas) > 0:
                pos_atual = estado_jogo.getPacmanPosition()
                dist_comida_atual = min([manhattanDistance(pos_atual, c) for c in comidas])
                dist_comida_anterior = min([manhattanDistance(self.pos_anterior, c) for c in comidas])
                
                # Se aproximou da comida: recompensa pequena
                if dist_comida_atual < dist_comida_anterior:
                    recompensa += 1.0  # Bônus por aproximação
                elif dist_comida_atual > dist_comida_anterior:
                    recompensa -= 0.5  # Penalidade leve por afastamento
            
            # Penalidade por ficar parado ou voltar (evitar loops)
            if acao == Directions.STOP:
                recompensa -= 5.0
            
            # Atualiza tabela Q
            self.atualizar_q(self.estado_anterior, self.acao_anterior, 
                           recompensa, estado_atual, acoes_legais)
        
        # Armazena estado, ação E posição atuais para próxima atualização
        self.estado_anterior = estado_atual
        self.acao_anterior = acao
        self.pontuacao_anterior = estado_jogo.getScore()
        self.pos_anterior = estado_jogo.getPacmanPosition()
        
        return acao
    
    def final(self, estado_jogo):
        """
        Chamado quando o jogo termina.
        Faz atualização final e reduz epsilon.
        """
        # Atualização final com recompensa do estado terminal
        if self.estado_anterior is not None:
            recompensa = estado_jogo.getScore() - self.pontuacao_anterior
            
            # Bonus/penalidade por vitória/derrota
            if estado_jogo.isWin():
                recompensa += 500
            elif estado_jogo.isLose():
                recompensa -= 500
            
            # Atualização final (sem próximo estado)
            self.atualizar_q(self.estado_anterior, self.acao_anterior, 
                           recompensa, None, [])
        
        # Reseta estado para próximo episódio
        self.estado_anterior = None
        self.acao_anterior = None
        
        # Reduz epsilon (menos exploração com o tempo)
        self.taxa_exploracao *= self.decaimento_epsilon
        
        # Incrementa contador de episódios
        self.episodios += 1
    
    def salvar_modelo(self, arquivo):
        """
        Salva a tabela Q e parâmetros em arquivo
        """
        dados = {
            'tabela_q': self.tabela_q,
            'epsilon': self.taxa_exploracao,
            'episodios': self.episodios,
            'taxa_aprendizado': self.taxa_aprendizado,
            'fator_desconto': self.fator_desconto
        }
        
        with open(arquivo, 'wb') as f:
            pickle.dump(dados, f)
        
        print(f"Modelo salvo em {arquivo}")
        print(f"Episódios treinados: {self.episodios}")
        print(f"Tamanho da tabela Q: {len(self.tabela_q)} entradas")
        print(f"Epsilon atual: {self.taxa_exploracao:.4f}")
    
    def carregar_modelo(self, arquivo):
        """
        Carrega tabela Q e parâmetros de arquivo
        """
        if not os.path.exists(arquivo):
            print(f"Arquivo {arquivo} não encontrado. Iniciando do zero.")
            return
        
        with open(arquivo, 'rb') as f:
            dados = pickle.load(f)
        
        self.tabela_q = dados['tabela_q']
        self.taxa_exploracao = dados['epsilon']
        self.episodios = dados['episodios']
        
        print(f"Modelo carregado de {arquivo}")
        print(f"Episódios já treinados: {self.episodios}")
        print(f"Tamanho da tabela Q: {len(self.tabela_q)} entradas")
        print(f"Epsilon carregado: {self.taxa_exploracao:.4f}")
