#!/usr/bin/env python
# demonstrar_agentes.py
# ---------------------
# Script para demonstrar visualmente os agentes jogando Pacman

import argparse
import subprocess
import sys


def demonstrar_agente(tipo_agente, layout='smallClassic', num_jogos=1, velocidade='normal'):
    """
    Demonstra um agente jogando Pacman com interface gráfica
    
    Args:
        tipo_agente: 'minimax', 'alphabeta' ou 'qlearning'
        layout: nome do layout
        num_jogos: quantos jogos executar
        velocidade: 'lenta', 'normal' ou 'rapida'
    """
    
    # Define frameTime baseado na velocidade
    frame_times = {
        'lenta': '0.3',
        'normal': '0.1',
        'rapida': '0.03'
    }
    frame_time = frame_times.get(velocidade, '0.1')
    
    print("=" * 70)
    print(f" DEMONSTRAÇÃO: {tipo_agente.upper()}")
    print("=" * 70)
    print(f"Layout: {layout}")
    print(f"Número de jogos: {num_jogos}")
    print(f"Velocidade: {velocidade}")
    print()
    print("🎮 Iniciando demonstração gráfica...")
    print()
    
    if tipo_agente == 'minimax':
        cmd = [
            'python', 'pacman.py',
            '-p', 'MinimaxAgent',
            '-a', 'depth=2,evalFn=better',
            '-l', layout,
            '-n', str(num_jogos),
            '--frameTime', frame_time
        ]
    
    elif tipo_agente == 'alphabeta':
        cmd = [
            'python', 'pacman.py',
            '-p', 'AlphaBetaAgent',
            '-a', 'depth=3,evalFn=better',
            '-l', layout,
            '-n', str(num_jogos),
            '--frameTime', frame_time
        ]
    
    elif tipo_agente == 'qlearning':
        cmd = [
            'python', 'pacman.py',
            '-p', 'AgenteQLearningPacman',
            '-a', 'carregar=modelo_qlearning_500.pkl,taxa_exploracao=0.0',
            '-l', layout,
            '-n', str(num_jogos),
            '--frameTime', frame_time
        ]
    
    else:
        print(f"ERRO: Tipo de agente '{tipo_agente}' inválido!")
        print("Use: minimax, alphabeta ou qlearning")
        sys.exit(1)
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\nErro ao executar demonstração: {e}")
    except KeyboardInterrupt:
        print("\n\nDemonstração interrompida pelo usuário.")
    except FileNotFoundError:
        print("\nERRO: pacman.py não encontrado!")
        print("Certifique-se de estar no diretório correto.")


def main():
    parser = argparse.ArgumentParser(
        description='Demonstrar agentes de IA jogando Pacman visualmente',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        'agente',
        choices=['minimax', 'alphabeta', 'qlearning', 'todos'],
        help='Tipo de agente para demonstrar'
    )
    
    parser.add_argument(
        '--layout', '-l',
        default='smallClassic',
        help='Layout do mapa'
    )
    
    parser.add_argument(
        '--jogos', '-n',
        type=int,
        default=1,
        help='Número de jogos para executar'
    )
    
    parser.add_argument(
        '--velocidade', '-v',
        choices=['lenta', 'normal', 'rapida'],
        default='normal',
        help='Velocidade da animação'
    )
    
    args = parser.parse_args()
    
    if args.agente == 'todos':
        print("\n🎬 DEMONSTRANDO TODOS OS AGENTES\n")
        for agente in ['minimax', 'alphabeta', 'qlearning']:
            demonstrar_agente(agente, args.layout, args.jogos, args.velocidade)
            print("\n" + "="*70 + "\n")
    else:
        demonstrar_agente(args.agente, args.layout, args.jogos, args.velocidade)


if __name__ == '__main__':
    main()
