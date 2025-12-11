#!/usr/bin/env python
# treinar_qlearning.py
# --------------------
# Script para treinar o agente Q-Learning jogando Pacman

import sys
import argparse
from pacman import runGames, readCommand, ClassicGameRules
from qlearningAgents import AgenteQLearningPacman
import layout
import textDisplay
import ghostAgents


def treinar_agente(episodios=1000, layout_nome='mediumClassic', arquivo_modelo='modelo_qlearning.pkl',
                  continuar_treinamento=False, taxa_aprendizado=0.3, fator_desconto=0.9):
    """
    Treina o agente Q-Learning por um número especificado de episódios
    
    Args:
        episodios: número de partidas para treinar
        layout_nome: nome do mapa para treinar
        arquivo_modelo: arquivo para salvar o modelo treinado
        continuar_treinamento: se True, carrega modelo existente e continua treinando
        taxa_aprendizado: alpha (velocidade de aprendizado)
        fator_desconto: gamma (importância de recompensas futuras)
    """
    print("=" * 70)
    print(" TREINAMENTO DO AGENTE Q-LEARNING PARA PACMAN")
    print("=" * 70)
    print(f"\nConfiguração do Treinamento:")
    print(f"  - Episódios: {episodios}")
    print(f"  - Layout: {layout_nome}")
    print(f"  - Taxa de Aprendizado (α): {taxa_aprendizado}")
    print(f"  - Fator de Desconto (γ): {fator_desconto}")
    print(f"  - Arquivo do Modelo: {arquivo_modelo}")
    print(f"  - Continuar treinamento existente: {continuar_treinamento}")
    print()
    
    # Cria o agente
    if continuar_treinamento:
        agente = AgenteQLearningPacman(
            taxa_aprendizado=taxa_aprendizado,
            fator_desconto=fator_desconto,
            taxa_exploracao=1.0,
            decaimento_epsilon=0.995,
            carregar=arquivo_modelo
        )
    else:
        agente = AgenteQLearningPacman(
            taxa_aprendizado=taxa_aprendizado,
            fator_desconto=fator_desconto,
            taxa_exploracao=1.0,
            decaimento_epsilon=0.995
        )
    
    # Carrega o layout
    mapa = layout.getLayout(layout_nome)
    if mapa is None:
        print(f"ERRO: Layout '{layout_nome}' não encontrado!")
        return
    
    # Configuração dos fantasmas
    fantasmas = [ghostAgents.DirectionalGhost(i+1) for i in range(mapa.getNumGhosts())]
    
    # Display (sem interface gráfica para treinar mais rápido)
    display = textDisplay.NullGraphics()
    
    # Regras do jogo
    regras = ClassicGameRules()
    
    # Estatísticas de treinamento
    vitorias = 0
    pontuacoes = []
    intervalo_relatorio = max(1, episodios // 20)  # Relatório a cada 5%
    
    print("Iniciando treinamento...\n")
    
    # Loop de treinamento
    for episodio in range(1, episodios + 1):
        # Cria e executa jogo
        jogo = regras.newGame(mapa, agente, fantasmas, display, quiet=True, catchExceptions=False)
        jogo.run()
        
        # Coleta estatísticas
        pontuacao_final = jogo.state.getScore()
        pontuacoes.append(pontuacao_final)
        
        if jogo.state.isWin():
            vitorias += 1
        
        # Relatório periódico
        if episodio % intervalo_relatorio == 0 or episodio == episodios:
            taxa_vitoria = (vitorias / episodio) * 100
            pontuacao_media_recente = sum(pontuacoes[-intervalo_relatorio:]) / min(intervalo_relatorio, len(pontuacoes))
            
            print(f"Episódio {episodio}/{episodios}")
            print(f"  Taxa de Vitória: {vitorias}/{episodio} ({taxa_vitoria:.1f}%)")
            print(f"  Pontuação Média (últimos {min(intervalo_relatorio, episodio)}): {pontuacao_media_recente:.1f}")
            print(f"  Epsilon atual: {agente.taxa_exploracao:.4f}")
            print(f"  Tamanho da Tabela Q: {len(agente.tabela_q)} entradas")
            print()
    
    # Resumo final
    print("=" * 70)
    print(" TREINAMENTO CONCLUÍDO")
    print("=" * 70)
    print(f"\nResumo Final:")
    print(f"  Total de Episódios: {episodios}")
    print(f"  Vitórias: {vitorias}/{episodios} ({(vitorias/episodios)*100:.1f}%)")
    print(f"  Pontuação Média: {sum(pontuacoes)/len(pontuacoes):.1f}")
    print(f"  Pontuação Máxima: {max(pontuacoes):.1f}")
    print(f"  Pontuação Mínima: {min(pontuacoes):.1f}")
    print(f"  Epsilon final: {agente.taxa_exploracao:.4f}")
    print(f"  Entradas na Tabela Q: {len(agente.tabela_q)}")
    print()
    
    # Salva o modelo
    agente.salvar_modelo(arquivo_modelo)
    print(f"\n✓ Modelo salvo com sucesso!")
    print(f"\nPara testar o agente treinado, execute:")
    print(f"  python pacman.py -p AgenteQLearningPacman -a carregar={arquivo_modelo},taxa_exploracao=0.0 -l {layout_nome}")
    print()


def main():
    """
    Função principal com argumentos de linha de comando
    """
    parser = argparse.ArgumentParser(
        description='Treinar agente Q-Learning para jogar Pacman',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--episodios', '-e',
        type=int,
        default=1000,
        help='Número de episódios de treinamento'
    )
    
    parser.add_argument(
        '--layout', '-l',
        type=str,
        default='mediumClassic',
        help='Layout do mapa (smallClassic, mediumClassic, etc.)'
    )
    
    parser.add_argument(
        '--salvar', '-s',
        type=str,
        default='modelo_qlearning.pkl',
        help='Arquivo para salvar o modelo treinado'
    )
    
    parser.add_argument(
        '--continuar', '-c',
        action='store_true',
        help='Continuar treinamento de modelo existente'
    )
    
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.3,
        help='Taxa de aprendizado (0.0 a 1.0)'
    )
    
    parser.add_argument(
        '--gamma',
        type=float,
        default=0.9,
        help='Fator de desconto (0.0 a 1.0)'
    )
    
    args = parser.parse_args()
    
    # Valida argumentos
    if args.alpha < 0 or args.alpha > 1:
        print("ERRO: Taxa de aprendizado deve estar entre 0.0 e 1.0")
        sys.exit(1)
    
    if args.gamma < 0 or args.gamma > 1:
        print("ERRO: Fator de desconto deve estar entre 0.0 e 1.0")
        sys.exit(1)
    
    # Executa treinamento
    try:
        treinar_agente(
            episodios=args.episodios,
            layout_nome=args.layout,
            arquivo_modelo=args.salvar,
            continuar_treinamento=args.continuar,
            taxa_aprendizado=args.alpha,
            fator_desconto=args.gamma
        )
    except KeyboardInterrupt:
        print("\n\nTreinamento interrompido pelo usuário!")
        print("Progresso pode ter sido salvo parcialmente.")
    except Exception as e:
        print(f"\nERRO durante treinamento: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
