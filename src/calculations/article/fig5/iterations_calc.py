import os
import numpy as np
from tqdm import tqdm
from linear_regression import fit_temperature
from src.algorithm.other_tools import get_rho_T0
from src.algorithm.algorithm_fun import one_iteration_order2
from src.y_operator.construct_U0 import construct_U0k
from src.y_operator.construct_Y import construct_Y_A, construct_Y_B
from src.y_operator.config import YOperatorConfig, build_derived
from dataclasses import replace


# calculation parameters
T_muK = 1
n = 250
iterations = 200
waist_um = 1.5

path = f"data/tau/w{waist_um:g}/T{T_muK}/n{n}/"
os.makedirs(path, exist_ok=True)
temperature = T_muK * 1e-6

cfg = YOperatorConfig(
    om_hz=5e6,
    delta_rydberg_hz=50e6,
    w01=waist_um * 1e-6,
    w02=waist_um * 1e-6,
    n=n,
)
params = build_derived(cfg)
print('Tau = ', params.tau / 1e-9, ' ns')


# INITIAL STATES
if T_muK==0:
    rho_T0 = np.zeros((n, n), dtype=complex)
    rho_T0[0, 0] = 1.0
else:
    rho_T0 = get_rho_T0(params, temperature)

rho_S0 = np.zeros((9, 9), dtype=complex)
idx = [0, 1, 3, 4]
rho_S0[np.ix_(idx, idx)] = 1/4 * np.ones((4, 4))

rho_elmotA_T0 = np.kron(rho_S0, rho_T0)
rho_elmotB_T0 = np.kron(rho_S0, rho_T0)
rho_el_T0 = np.copy(rho_S0)
rho_T0_A = np.copy(rho_T0)
rho_T0_B = np.copy(rho_T0)

rho_ideal = np.copy(rho_S0)


# EVOLUTION OPERATORS
U01 = construct_U0k(replace(params, xi=0.0), params.tau)
YA1 = construct_Y_A(replace(params, xi=0.0), 0.0, params.tau)
YB1 = construct_Y_B(replace(params, xi=0.0), 0.0, params.tau)
U02 = construct_U0k(params, params.tau)
YA2 = construct_Y_A(params, params.tau, 2 * params.tau)
YB2 = construct_Y_B(params, params.tau, 2 * params.tau)
n_operator = np.diag(np.arange(0, params.n))


# DATA LISTS
density_matrix_diagonals = np.zeros((iterations, params.n), dtype=float)
fitted_temperatures = []
n_average = []
fitted_density_matrices = np.zeros((iterations, params.n), dtype=float)


for i in tqdm(range(iterations)):
    rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B = one_iteration_order2(rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B, U01, YA1, YB1)
    rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B = one_iteration_order2(rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B, U02, YA2, YB2)
    rho_elmotA_T0 /= np.trace(rho_elmotA_T0)
    rho_elmotB_T0 /= np.trace(rho_elmotB_T0)
    rho_el_T0 /= np.trace(rho_el_T0)
    rho_T0_A /= np.trace(rho_T0_A)
    rho_T0_B /= np.trace(rho_T0_B)

    density_matrix_diagonal = np.real(np.diag(rho_T0_A))
    fitted_temperature = fit_temperature(density_matrix_diagonal)
    approximate_density_matrix = get_rho_T0(params, fitted_temperature)

    density_matrix_diagonals[i] = density_matrix_diagonal
    fitted_temperatures.append(fitted_temperature)
    fitted_density_matrices[i] = np.diag(approximate_density_matrix)
    n_average.append(np.real(np.trace(n_operator @ rho_T0_A)))
    print('\n', '<n> = ', np.round(n_average[-1], 3), '\n')


np.savetxt(path + f'dm_diags_T{T_muK}.txt', density_matrix_diagonals, fmt='%.18f')
np.savetxt(path + f'fit_temps_T{T_muK}.txt', fitted_temperatures, fmt='%.18f')
np.savetxt(path + f'dm_fits_T{T_muK}.txt', fitted_density_matrices, fmt='%.18f')
np.savetxt(path + f'n_avg_T{T_muK}.txt', n_average, fmt='%.18f')