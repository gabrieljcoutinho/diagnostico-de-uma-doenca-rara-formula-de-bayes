# Importa a biblioteca para cálculos numéricos
import numpy as np

# --- 1. Definindo as Probabilidades a Priori ---

# A) Probabilidade a Priori: P(Doente)
# Probabilidade inicial de uma pessoa ter a doença (1% da população)
P_DOENTE = 0.01

# B) Probabilidade Condicional (Verossimilhança): P(Positivo | Doente)
# Sensibilidade do teste: Probabilidade de dar positivo SE a pessoa ESTÁ doente (95%)
P_POS_DADO_DOENTE = 0.95

# C) Taxa de Falso Positivo: P(Positivo | Não Doente)
# Probabilidade de dar positivo SE a pessoa NÃO ESTÁ doente (10%)
P_POS_DADO_NAO_DOENTE = 0.10


# --- 2. Implementando o Teorema de Bayes ---

def calcular_probabilidade_posterior(p_doente, p_pos_dado_doente, p_pos_dado_nao_doente):
    """
    Calcula P(Doente | Positivo) usando o Teorema de Bayes.
    """

    # 1. Calcular P(Não Doente)
    P_NAO_DOENTE = 1 - p_doente

    # 2. Calcular P(Positivo) - Probabilidade Total
    # P(Positivo) = P(Positivo|Doente)*P(Doente) + P(Positivo|Não Doente)*P(Não Doente)
    prob_verdadeiro_positivo = P_POS_DADO_DOENTE * p_doente
    prob_falso_positivo = P_POS_DADO_NAO_DOENTE * P_NAO_DOENTE

    P_POSITIVO = prob_verdadeiro_positivo + prob_falso_positivo

    # 3. Aplicar o Teorema de Bayes
    # P(Doente | Positivo) = P(Positivo | Doente) * P(Doente) / P(Positivo)
    P_POSTERIOR = prob_verdadeiro_positivo / P_POSITIVO

    return P_POSTERIOR, P_POSITIVO


# --- 3. Execução e Análise ---

resultado_posterior, P_POSITIVO = calcular_probabilidade_posterior(
    P_DOENTE,
    P_POS_DADO_DOENTE,
    P_POS_DADO_NAO_DOENTE
)

print("-" * 50)
print(f"Probabilidade Inicial (P(Doente)): {P_DOENTE:.2%}")
print(f"Probabilidade de Teste Positivo (P(Positivo)): {P_POSITIVO:.2%}")
print("-" * 50)
print(f"Probabilidade Posterior (P(Doente | Positivo)): {resultado_posterior:.2%}")
print("-" * 50)

# --- 4. Interpretação ---

if resultado_posterior < P_DOENTE:
    print("Resultado: A probabilidade diminuiu. (Isto não deveria acontecer em um teste positivo!)")
elif resultado_posterior > 0.5:
    print(
        "Resultado: A probabilidade de ter a doença, dado o teste positivo, é **maior que 50%**. A evidência é forte.")
else:
    print("Resultado: A probabilidade de ter a doença, dado o teste positivo, é **menor que 50%**.")
    print("Isso acontece porque a doença é muito rara e a taxa de falso positivo é relativamente alta.")
 