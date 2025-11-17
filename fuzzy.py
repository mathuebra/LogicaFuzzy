import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# ---------------------------
# 1. Definição das variáveis fuzzy
# ---------------------------
queue = ctrl.Antecedent(np.arange(0, 21, 1), 'queue')        # número de veículos
wait = ctrl.Antecedent(np.arange(0, 121, 1), 'wait')         # tempo médio de espera
green_adj = ctrl.Consequent(np.arange(-10, 31, 1), 'green_adj')  # ajuste de tempo verde

# ---------------------------
# 2. Funções de pertinência
# ---------------------------

queue['small'] = fuzz.trapmf(queue.universe, [0, 0, 5, 8])
queue['medium'] = fuzz.trimf(queue.universe, [5, 10, 15])
queue['large'] = fuzz.trapmf(queue.universe, [12, 15, 20, 20])

wait['short'] = fuzz.trapmf(wait.universe, [0, 0, 30, 45])
wait['medium'] = fuzz.trimf(wait.universe, [30, 60, 90])
wait['long'] = fuzz.trapmf(wait.universe, [75, 90, 120, 120])

green_adj['decrease'] = fuzz.trapmf(green_adj.universe, [-10, -10, -5, 0])
green_adj['nochange'] = fuzz.trimf(green_adj.universe, [-5, 0, 5])
green_adj['increase'] = fuzz.trimf(green_adj.universe, [5, 15, 20])
green_adj['bigincrease'] = fuzz.trapmf(green_adj.universe, [18, 22, 30, 30])

# ---------------------------
# 3. Regras fuzzy (Mamdani)
# ---------------------------
rule1 = ctrl.Rule(queue['small'] & wait['short'], green_adj['decrease'])
rule2 = ctrl.Rule(queue['small'] & wait['medium'], green_adj['nochange'])
rule3 = ctrl.Rule(queue['small'] & wait['long'], green_adj['increase'])
rule4 = ctrl.Rule(queue['medium'] & wait['short'], green_adj['nochange'])
rule5 = ctrl.Rule(queue['medium'] & wait['medium'], green_adj['increase'])
rule6 = ctrl.Rule(queue['medium'] & wait['long'], green_adj['bigincrease'])
rule7 = ctrl.Rule(queue['large'] & wait['short'], green_adj['increase'])
rule8 = ctrl.Rule(queue['large'] & wait['medium'], green_adj['bigincrease'])
rule9 = ctrl.Rule(queue['large'] & wait['long'], green_adj['bigincrease'])

# ---------------------------
# 4. Sistema de controle
# ---------------------------
green_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9])
green_sim = ctrl.ControlSystemSimulation(green_ctrl)

# ---------------------------
# 5. Exemplo de simulação
# ---------------------------
# Exemplo: fila = 12 veículos, espera = 70 s
green_sim.input['queue'] = 12
green_sim.input['wait'] = 70

green_sim.compute()
print(f"Ajuste de tempo verde sugerido: {green_sim.output['green_adj']:.2f} segundos")

# ---------------------------
# 6. Visualização das funções
# ---------------------------
queue.view()
wait.view()
green_adj.view()

# ---------------------------
# 7. Superfície 3D do controlador
# ---------------------------
q_range = np.arange(0, 21, 2)
w_range = np.arange(0, 121, 10)
Q, W = np.meshgrid(q_range, w_range)
Z = np.zeros_like(Q, dtype=float)

for i in range(len(q_range)):
    for j in range(len(w_range)):
        green_sim.input['queue'] = Q[j, i]
        green_sim.input['wait'] = W[j, i]
        green_sim.compute()
        Z[j, i] = green_sim.output['green_adj']

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(Q, W, Z, cmap='viridis')
ax.set_xlabel('Queue (veículos)')
ax.set_ylabel('Wait (s)')
ax.set_zlabel('Green Adj (s)')
ax.set_title('Superfície Fuzzy - Ajuste do Tempo Verde')
plt.show()
