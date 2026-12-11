import numpy as np
from tqdm import tqdm
from src.algorithm.other_tools import get_rho_T0, get_U0_ideal, exact_evolution, generalized_fidelity
from src.y_operator.construct_U0 import construct_U0k
from src.algorithm.algorithm_fun import one_iteration_order2
from src.y_operator.construct_Y import construct_Y_A, construct_Y_B
from src.y_operator.config import YOperatorConfig, build_derived
from dataclasses import replace


# calculation parameters
temperature0 = 1e-6
n = 30
iterations = 30
waist_um = 1.5
temp_name = 1
Q_INT_FLAG = True
W_INT_FLAG = True
path = f'data/tau/w{waist_um}/data_a/'


# configuration parameters
cfg = YOperatorConfig(
    W_INT_FLAG=W_INT_FLAG,
    Q_INT_FLAG=Q_INT_FLAG,
    w01=waist_um*1e-6,
    w02=waist_um*1e-6,
    om_hz=5e6,
    n=n
)
params = build_derived(cfg)


# INITIAL STATES
rho_S0 = np.zeros((9, 9), dtype=complex)
idx = [0, 1, 3, 4]
rho_S0[np.ix_(idx, idx)] = 1/4 * np.ones((4, 4))

rho_T0 = get_rho_T0(params, temperature0)

rho_elmotA_T0 = np.kron(rho_S0, rho_T0)
rho_elmotB_T0 = np.kron(rho_S0, rho_T0)
rho_el_T0 = np.copy(rho_S0)
rho_T0_A = np.copy(rho_T0)
rho_T0_B = np.copy(rho_T0)

rho_ideal = np.copy(rho_S0)


# EVOLUTION OPERATORS
print("=================================================================")
U0_ideal = get_U0_ideal(params)

U01 = construct_U0k(replace(params, xi=0.0), params.tau)
YA1 = construct_Y_A(replace(params, xi=0.0), 0.0, params.tau)
YB1 = construct_Y_B(replace(params, xi=0.0), 0.0, params.tau)

U02 = construct_U0k(params, params.tau)
YA2 = construct_Y_A(params, params.tau, 2 * params.tau)
YB2 = construct_Y_B(params, params.tau, 2 * params.tau)
print("=================================================================")


# DATA LISTS
fidelity_hybrid = []


for i in tqdm(range(iterations)):
    _, _, rho_el_T0, rho_T0_A, rho_T0_B = one_iteration_order2(rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B, U01, YA1, YB1)
    rho_elmotA_T0 = np.kron(rho_el_T0, rho_T0_A)
    rho_elmotB_T0 = np.kron(rho_el_T0, rho_T0_B)
    _, _, rho_el_T0, rho_T0_A, rho_T0_B = one_iteration_order2(rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B, U02, YA2, YB2)
    rho_elmotA_T0 = np.kron(rho_el_T0, rho_T0_A)
    rho_elmotB_T0 = np.kron(rho_el_T0, rho_T0_B)

    rho_elmotA_T0 /= np.trace(rho_elmotA_T0)
    rho_elmotB_T0 /= np.trace(rho_elmotB_T0)
    rho_el_T0 /= np.trace(rho_el_T0)
    rho_T0_A /= np.trace(rho_T0_A)
    rho_T0_B /= np.trace(rho_T0_B)


    # IDEAL SPIN DENSITY MATRIX EVOLUTION
    rho_ideal = exact_evolution(rho_ideal, U0_ideal)

    # Save info
    fidelity_hybrid.append(generalized_fidelity(rho_el_T0, rho_ideal))

np.savetxt(path + f'fidelity_hybrid_pulse_{temp_name}.txt', fidelity_hybrid, fmt='%.18f')