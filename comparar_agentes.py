#!/usr/bin/env python
# comparar_agentes.py
# -------------------
# Script para comparar o desempenho de diferentes agentes de IA jogando Pacman

import argparse
import sys
import time
from pacman import runGames, ClassicGameRules
from multiAgents import MinimaxAgent, AlphaBetaAgent
from qlearningAgents import AgenteQLearningPacman
import layout
import ghostAgents
import textDisplay
import csv
import os


def testar_agente(nome_agente, agente, layout_nome, numero_jogos, fantasmas, display_grafico=False):
    """
    Testa um agente específico em um layout
    
    Returns:
        dict com estatísticas do desempenho
    """
    print(f"\n  Testando {nome_agente} em {layout_nome}...")
    
    # Carrega o layout
    mapa = layout.getLayout(layout_nome)
    if mapa is None:
        print(f"    ERRO: Layout '{layout_nome}' não encontrado!")
        return None
    
    # Configura display
    if display_grafico:
        import graphicsDisplay
        display = graphicsDisplay.PacmanGraphics(zoom=1.0, frameTime=0.05)
    else:
        display = textDisplay.NullGraphics()
    
    # Regras do jogo
    regras = ClassicGameRules()
    
    # Executa os jogos
    jogos = []
    tempos = []
    
    for i in range(numero_jogos):
        inicio = time.time()
        jogo = regras.newGame(mapa, agente, fantasmas, display, quiet=True, catchExceptions=False)
        jogo.run()
        tempo_decorrido = time.time() - inicio
        
        jogos.append(jogo)
        tempos.append(tempo_decorrido)
    
    # Coleta estatísticas
    pontuacoes = [jogo.state.getScore() for jogo in jogos]
    vitorias = [jogo.state.isWin() for jogo in jogos]
    
    num_vitorias = sum(vitorias)
    taxa_vitoria = (num_vitorias / numero_jogos) * 100
    pontuacao_media = sum(pontuacoes) / numero_jogos
    tempo_medio = sum(tempos) / numero_jogos
    
    estatisticas = {
        'agente': nome_agente,
        'layout': layout_nome,
        'jogos': numero_jogos,
        'vitorias': num_vitorias,
        'taxa_vitoria': taxa_vitoria,
        'pontuacao_media': pontuacao_media,
        'pontuacao_max': max(pontuacoes),
        'pontuacao_min': min(pontuacoes),
        'tempo_medio': tempo_medio,
        'tempo_total': sum(tempos)
    }
    
    print(f"    ✓ Vitórias: {num_vitorias}/{numero_jogos} ({taxa_vitoria:.1f}%)")
    print(f"    ✓ Pontuação média: {pontuacao_media:.1f}")
    print(f"    ✓ Tempo médio: {tempo_medio:.2f}s")
    
    return estatisticas


def main():
    parser = argparse.ArgumentParser(
        description='Comparar diferentes agentes de IA jogando Pacman',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--jogos', '-n',
        type=int,
        default=20,
        help='Número de jogos por configuração'
    )
    
    parser.add_argument(
        '--layouts', '-l',
        nargs='+',
        default=['smallClassic', 'mediumClassic'],
        help='Layouts para testar'
    )
    
    parser.add_argument(
        '--modelo-qlearning',
        type=str,
        default='modelo_qlearning_500.pkl',
        help='Arquivo do modelo Q-Learning treinado'
    )
    
    parser.add_argument(
        '--fantasmas',
        type=str,
        default='DirectionalGhost',
        choices=['RandomGhost', 'DirectionalGhost'],
        help='Tipo de fantasma'
    )
    
    parser.add_argument(
        '--salvar-csv',
        type=str,
        default='resultados/comparacao_agentes.csv',
        help='Arquivo CSV para salvar resultados'
    )
    
    parser.add_argument(
        '--display',
        action='store_true',
        help='Mostrar interface gráfica (apenas para debug)'
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print(" COMPARAÇÃO DE AGENTES PACMAN")
    print("=" * 80)
    print(f"\nConfiguração:")
    print(f"  - Jogos por configuração: {args.jogos}")
    print(f"  - Layouts: {', '.join(args.layouts)}")
    print(f"  - Tipo de fantasma: {args.fantasmas}")
    print(f"  - Arquivo de resultados: {args.salvar_csv}")
    print()
    
    # Configura fantasmas
    tipo_fantasma = getattr(ghostAgents, args.fantasmas)
    
    # Lista de agentes para testar
    configuracoes_agentes = [
        ('Minimax (depth=2)', MinimaxAgent(evalFn='better', depth='2')),
        ('Minimax (depth=3)', MinimaxAgent(evalFn='better', depth='3')),
        ('AlphaBeta (depth=3)', AlphaBetaAgent(evalFn='better', depth='3')),
        ('AlphaBeta (depth=4)', AlphaBetaAgent(evalFn='better', depth='4')),
    ]
    
    # Adiciona Q-Learning se modelo existe
    if os.path.exists(args.modelo_qlearning):
        agente_q = AgenteQLearningPacman(
            taxa_exploracao=0.0,  # Sem exploração (só exploitation) para testes
            carregar=args.modelo_qlearning
        )
        configuracoes_agentes.append(('Q-Learning (treinado)', agente_q))
    else:
        print(f"  AVISO: Modelo Q-Learning '{args.modelo_qlearning}' não encontrado.")
        print(f"         Q-Learning não será incluído na comparação.\n")
    
    # Executa testes
    todos_resultados = []
    
    for layout_nome in args.layouts:
        print(f"\n{'='*80}")
        print(f" Layout: {layout_nome}")
        print(f"{'='*80}")
        
        # Cria fantasmas para este layout
        mapa = layout.getLayout(layout_nome)
        if mapa is None:
            print(f"  ERRO: Layout '{layout_nome}' não encontrado!")
            continue
        
        fantasmas = [tipo_fantasma(i+1) for i in range(mapa.getNumGhosts())]
        
        for nome_agente, agente in configuracoes_agentes:
            resultado = testar_agente(
                nome_agente,
                agente,
                layout_nome,
                args.jogos,
                fantasmas,
                args.display
            )
            
            if resultado:
                todos_resultados.append(resultado)
    
    # Salva resultados em CSV
    if todos_resultados:
        os.makedirs(os.path.dirname(args.salvar_csv), exist_ok=True)
        
        with open(args.salvar_csv, 'w', newline='') as csvfile:
            campos = ['agente', 'layout', 'jogos', 'vitorias', 'taxa_vitoria',
                     'pontuacao_media', 'pontuacao_max', 'pontuacao_min',
                     'tempo_medio', 'tempo_total']
            
            writer = csv.DictWriter(csvfile, fieldnames=campos)
            writer.writeheader()
            writer.writerows(todos_resultados)
        
        print(f"\n{'='*80}")
        print(f" RESULTADOS SALVOS")
        print(f"{'='*80}")
        print(f"\n  ✓ Arquivo CSV: {args.salvar_csv}")
        print(f"  ✓ Total de testes: {len(todos_resultados)}")
        
        # Resumo geral
        print(f"\n{'='*80}")
        print(f" RESUMO GERAL")
        print(f"{'='*80}\n")
        
        for resultado in todos_resultados:
            print(f"  {resultado['agente']:25s} | {resultado['layout']:15s} | "
                  f"Vitórias: {resultado['taxa_vitoria']:5.1f}% | "
                  f"Pontuação: {resultado['pontuacao_media']:7.1f}")
        
        print()


if __name__ == '__main__':
    main()
