import numpy as np
from tqdm import tqdm
from src.algorithm.other_tools import get_U0_ideal, exact_evolution, generalized_fidelity
from src.algorithm.algorithm_fun import one_iteration_order2
from src.y_operator.construct_U0 import construct_U0
from src.y_operator.construct_Y import construct_Y_A, construct_Y_B
from src.y_operator.config import YOperatorConfig, YOperatorDerived, build_derived
from dataclasses import replace


def calc_optimal_om(cfg: YOperatorConfig, om_left_MHz, om_right_MHz, rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B, rho_ideal0, num_of_iter, num_of_omegas, path='data/fidelities/'):
    om_left_hz = om_left_MHz * 1e6
    om_right_hz = om_right_MHz * 1e6

    # DATA LISTS
    om_list = np.linspace(om_left_hz, om_right_hz, num_of_omegas)
    om_list = om_list[::-1]
    tau_list = []
    fidelities = []



    for om in tqdm(om_list):
        # CALCULATION
        cfg_om = replace(cfg, om_hz=om)
        params_om = build_derived(cfg_om)

        # EVOLUTION PROCESS
        U0 = construct_U0(params_om, 2 * params_om.tau)
        YA = construct_Y_A(params_om, 0.0, 2 * params_om.tau)
        YB = construct_Y_B(params_om, 0.0, 2 * params_om.tau)

        # print('================================')
        # print('F(rho_el_T0,rho_ideal0) = ', generalized_fidelity(rho_el_T0, rho_ideal0))
        rho_elmotA_T, rho_elmotB_T, rho_el_T, rho_T_A, rho_T_B = one_iteration_order2(rho_elmotA_T0, rho_elmotB_T0, rho_el_T0, rho_T0_A, rho_T0_B, U0, YA, YB)
        rho_el_T /= np.trace(rho_el_T)
        # print('F(rho_el_T0,rho_ideal0) = ', generalized_fidelity(rho_el_T0, rho_ideal0))
        # print('================================')

        # CALCULATING FIDELITY
        U0_ideal = get_U0_ideal(params_om)
        rho_ideal = exact_evolution(rho_ideal0, U0_ideal)

        # SAVING INFORMATION
        tau_list.append(params_om.tau)
        fidelities.append(generalized_fidelity(rho_el_T, rho_ideal))


    np.savetxt(path + f'fidelities_{num_of_iter}.txt', fidelities, fmt='%.18f')
    np.savetxt(path + f'omegas_{num_of_iter}.txt', om_list, fmt='%.18f')
    np.savetxt(path + f'taus_{num_of_iter}.txt', tau_list, fmt='%.18f')

    optimal_ind = np.argmax(fidelities)
    optimal_om = 2 * np.pi * om_list[optimal_ind]
    optimal_tau = tau_list[optimal_ind]

    print('___________________________________')
    print('Iteration number: ', num_of_iter)
    print('max fid = ', np.amax(fidelities))
    print('optimal tau = ', optimal_tau)
    print('optimal omega = ', optimal_om)
    print('___________________________________')

    return optimal_om