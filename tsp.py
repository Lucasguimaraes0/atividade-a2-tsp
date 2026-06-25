import math
import time
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# INSTÂNCIAS REAIS DA TSPLIB
# ==============================================================================
INSTANCIAS_TSPLIB = {
    "eil51": {
        "otimo": 426,
        "tipo": "EUC_2D",
        "coordenadas": {
            0: (37, 52), 1: (49, 49), 2: (52, 64), 3: (20, 26), 4: (40, 30),
            5: (21, 47), 6: (17, 63), 7: (31, 62), 8: (52, 33), 9: (51, 21),
            10: (42, 41), 11: (31, 32), 12: (5, 25), 13: (12, 42), 14: (36, 16),
            15: (52, 41), 16: (27, 23), 17: (17, 33), 18: (13, 13), 19: (57, 58),
            20: (62, 42), 21: (42, 57), 22: (16, 57), 23: (8, 52), 24: (7, 38),
            25: (27, 68), 26: (30, 48), 27: (43, 67), 28: (58, 48), 29: (58, 27),
            30: (37, 69), 31: (38, 46), 32: (46, 10), 33: (61, 33), 34: (62, 63),
            35: (63, 69), 36: (32, 22), 37: (45, 35), 38: (59, 15), 39: (5, 6),
            40: (10, 17), 41: (21, 10), 42: (5, 64), 43: (30, 15), 44: (39, 10),
            45: (32, 39), 46: (25, 32), 47: (25, 55), 48: (48, 28), 49: (56, 37),
            50: (30, 40)
        }
    },
    "berlin52": {
        "otimo": 7542,
        "tipo": "EUC_2D",
        "coordenadas": {
            0: (565.0, 575.0), 1: (25.0, 185.0), 2: (345.0, 750.0), 3: (945.0, 685.0),
            4: (845.0, 655.0), 5: (880.0, 660.0), 6: (25.0, 230.0), 7: (525.0, 1000.0),
            8: (580.0, 1175.0), 9: (650.0, 1130.0), 10: (1605.0, 620.0), 11: (1220.0, 580.0),
            12: (1465.0, 200.0), 13: (1530.0, 5.0), 14: (845.0, 680.0), 15: (725.0, 370.0),
            16: (145.0, 665.0), 17: (415.0, 635.0), 18: (510.0, 875.0), 19: (560.0, 365.0),
            20: (300.0, 465.0), 21: (520.0, 585.0), 22: (480.0, 415.0), 23: (835.0, 625.0),
            24: (975.0, 580.0), 25: (1215.0, 245.0), 26: (1320.0, 315.0), 27: (1250.0, 400.0),
            28: (660.0, 180.0), 29: (410.0, 250.0), 30: (420.0, 555.0), 31: (575.0, 665.0),
            32: (1150.0, 1160.0), 33: (700.0, 580.0), 34: (685.0, 595.0), 35: (685.0, 610.0),
            36: (770.0, 610.0), 37: (795.0, 645.0), 38: (720.0, 635.0), 39: (760.0, 650.0),
            40: (475.0, 960.0), 41: (95.0, 260.0), 42: (875.0, 920.0), 43: (700.0, 500.0),
            44: (555.0, 815.0), 45: (830.0, 485.0), 46: (1170.0, 65.0), 47: (830.0, 610.0),
            48: (605.0, 625.0), 49: (595.0, 360.0), 50: (1340.0, 725.0), 51: (1740.0, 245.0)
        }
    }
}

# Função matriz de distância
def calcular_matriz_distancias(coordenadas):
    n = len(coordenadas)
    matriz = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                x1, y1 = coordenadas[i]
                x2, y2 = coordenadas[j]
                xd = x1 - x2
                yd = y1 - y2
                dist_real = math.sqrt(xd**2 + yd**2)
                matriz[i][j] = int(dist_real + 0.5)
    return matriz

# Função para calcular o custo
def calcular_custo(solucao, matriz_dist):
    custo_total = 0.0
    n = len(solucao)
    for i in range(n):
        custo_total += matriz_dist[solucao[i]][solucao[(i + 1) % n]]
    return custo_total

# Função para encontrar o vizinho mais próximo
def vizinho_mais_proximo(matriz_dist, cidade_inicial=0):
    n = len(matriz_dist)
    nao_visitadas = set(range(n))
    solucao = [cidade_inicial]
    nao_visitadas.remove(cidade_inicial)
    cidade_atual = cidade_inicial
    while nao_visitadas:
        proxima_cidade = min(nao_visitadas, key=lambda c: matriz_dist[cidade_atual][c])
        solucao.append(proxima_cidade)
        nao_visitadas.remove(proxima_cidade)
        cidade_atual = proxima_cidade
    return solucao

# Função para encontrar o vizinho mais próximo usando swap
def buscar_melhor_vizinho_swap(solucao, matriz_dist, custo_atual):
    n = len(solucao)
    melhor_solucao = list(solucao)
    melhor_custo = custo_atual
    for i in range(n):
        for j in range(i + 1, n):
            nova_solucao = list(solucao)
            nova_solucao[i], nova_solucao[j] = nova_solucao[j], nova_solucao[i]
            novo_custo = calcular_custo(nova_solucao, matriz_dist)
            if novo_custo < melhor_custo:
                melhor_custo = novo_custo
                melhor_solucao = nova_solucao
    return melhor_solucao, melhor_custo

# Função para encontrar o vizinho mais próximo usando 2opt
def buscar_melhor_vizinho_2opt(solucao, matriz_dist, custo_atual):
    n = len(solucao)
    melhor_solucao = list(solucao)
    melhor_custo = custo_atual
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            nova_solucao = solucao[:i] + solucao[i:j+1][::-1] + solucao[j+1:]
            novo_custo = calcular_custo(nova_solucao, matriz_dist)
            if novo_custo < melhor_custo:
                melhor_custo = novo_custo
                melhor_solucao = nova_solucao
    return melhor_solucao, melhor_custo

# Função execução vnd
def vnd(solucao_inicial, matriz_dist):
    solucao_atual = list(solucao_inicial)
    custo_atual = calcular_custo(solucao_atual, matriz_dist)
    k = 1
    while k <= 2:
        if k == 1:
            melhor_vizinho, melhor_custo = buscar_melhor_vizinho_swap(solucao_atual, matriz_dist, custo_atual)
        elif k == 2:
            melhor_vizinho, melhor_custo = buscar_melhor_vizinho_2opt(solucao_atual, matriz_dist, custo_atual)
            
        if melhor_custo < custo_atual - 1e-5:
            solucao_atual = melhor_vizinho
            custo_atual = melhor_custo
            k = 1
        else:
            k += 1
    return solucao_atual, custo_atual

# Função para plotar resultados (gráfico de colunas)
def plotar_resultados(resultados):
    instancias = list(resultados.keys())
    otimos = [resultados[i]['otimo'] for i in instancias]
    melhores_vnd = [resultados[i]['melhor_vnd'] for i in instancias]
    melhores_construcao = [resultados[i]['melhor_construcao'] for i in instancias]
    gaps = [resultados[i]['gap'] for i in instancias]
    tempos = [resultados[i]['tempo_medio'] for i in instancias]

    x = np.arange(len(instancias))
    width = 0.25

    plt.figure(figsize=(14, 10))

    # Gráfico 1: Custos
    plt.subplot(2, 2, 1)
    plt.bar(x - width, melhores_construcao, width, label='Vizinho Mais Próximo', color='orange', alpha=0.8)
    plt.bar(x, melhores_vnd, width, label='VND', color='green', alpha=0.8)
    plt.bar(x + width, otimos, width, label='Ótimo', color='blue', alpha=0.7)
    plt.xticks(x, instancias, fontsize=12)
    plt.ylabel('Custo')
    plt.title('Comparação de Custos')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    # Gráfico 2: GAP (%)
    plt.subplot(2, 2, 2)
    plt.bar(instancias, gaps, color='red', alpha=0.7)
    plt.ylabel('GAP (%)')
    plt.title('Gap em relação ao Ótimo')
    plt.grid(axis='y', alpha=0.3)
    for i, v in enumerate(gaps):
        plt.text(i, v + 0.5, f"{v:.2f}%", ha='center')

    # Gráfico 3: Tempo Médio
    plt.subplot(2, 2, 3)
    plt.bar(instancias, tempos, color='purple', alpha=0.7)
    plt.ylabel('Tempo (segundos)')
    plt.title('Tempo Médio do VND')
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()

# Função para plotar resultados (grafo de solução)
def plotar_rota(coordenadas, solucao, custo, nome_instancia, otimo):
    plt.figure(figsize=(10, 8))
    
    # Extrair coordenadas na ordem da solução
    x = [coordenadas[i][0] for i in solucao]
    y = [coordenadas[i][1] for i in solucao]
    x.append(x[0])  # fechar o ciclo
    y.append(y[0])
    
    # Plotar cidades
    plt.scatter([coord[0] for coord in coordenadas.values()], 
                [coord[1] for coord in coordenadas.values()], 
                color='blue', s=50, label='Cidades')
    
    # Plotar a rota
    plt.plot(x, y, 'r-', linewidth=2, label='Rota do Caixeiro Viajante')
    
    # Destacar cidade inicial
    plt.scatter([x[0]], [y[0]], color='green', s=100, label='Início')
    
    # Anotar números das cidades
    for i, city in enumerate(solucao):
        plt.annotate(str(city), 
                     (coordenadas[city][0] + 0.5, coordenadas[city][1] + 0.5),
                     fontsize=9)
    
    plt.title(f'Rota - {nome_instancia.upper()} | Custo: {custo:.0f} (Ótimo: {otimo})')
    plt.xlabel('Coordenada X')
    plt.ylabel('Coordenada Y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Função principal para executar o código
if __name__ == "__main__":
    NUM_EXECUCOES = 10
    resultados = {}
    melhores_solucoes = {}  

    print("Iniciando experimentos com instâncias reais da TSPLIB...\n")
    
    for nome, info in INSTANCIAS_TSPLIB.items():
        coordenadas = info["coordenadas"]
        num_cidades = len(coordenadas)
        matriz_dist = calcular_matriz_distancias(coordenadas)
        
        custos_construcao, custos_vnd, tempos_vnd = [], [], []
        melhor_solucao = None
        melhor_custo_vnd = float('inf')
        
        for idx in range(NUM_EXECUCOES):
            cidade_inicial = idx % num_cidades
            sol_ini = vizinho_mais_proximo(matriz_dist, cidade_inicial=cidade_inicial)
            
            t_start = time.perf_counter()
            sol_vnd, c_vnd = vnd(sol_ini, matriz_dist)
            tempos_vnd.append(time.perf_counter() - t_start)
            custos_vnd.append(c_vnd)
            custos_construcao.append(calcular_custo(sol_ini, matriz_dist))
            
            if c_vnd < melhor_custo_vnd:
                melhor_custo_vnd = c_vnd
                melhor_solucao = sol_vnd
        
        # Métricas
        melhor_construcao = min(custos_construcao)
        gap = ((melhor_custo_vnd - info["otimo"]) / info["otimo"]) * 100
        tempo_medio = sum(tempos_vnd) / NUM_EXECUCOES

        resultados[nome] = {
            'otimo': info["otimo"],
            'melhor_construcao': melhor_construcao,
            'melhor_vnd': melhor_custo_vnd,
            'gap': gap,
            'tempo_medio': tempo_medio
        }
        
        melhores_solucoes[nome] = {
            'solucao': melhor_solucao,
            'custo': melhor_custo_vnd,
            'coordenadas': coordenadas
        }

        print(f" INSTÂNCIA: {nome.upper()} ({num_cidades} cidades) ")
        print(f"└─ Ótimo: {info['otimo']}")
        print(f"└─ Melhor VND: {melhor_custo_vnd:.2f}")
        print(f"└─ GAP: {gap:.2f}%")
        print(f"└─ Tempo Médio: {tempo_medio:.4f} s")
        print("-" * 70)

    # Plotando gráficos de colunas
    print("\nGerando gráficos comparativos...")
    plotar_resultados(resultados)

    # Plotando gráfico de resultado 
    print("\nGerando mapas das rotas encontradas...")
    for nome, data in melhores_solucoes.items():
        print(f"→ Plotando rota para {nome.upper()}...")
        plotar_rota(
            data['coordenadas'], 
            data['solucao'], 
            data['custo'], 
            nome,
            INSTANCIAS_TSPLIB[nome]["otimo"]
        )