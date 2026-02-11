import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

plt.rcParams['font.size'] = 20
plt.rcParams['font.family'] = 'times'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.major.size'] = 10
plt.rcParams['xtick.minor.size'] = 5
plt.rcParams['ytick.major.size'] = 10
plt.rcParams['ytick.minor.size'] = 5

def parse_fiq(fpath, res_idx, N_per_tone):
    f, I, Q = np.load(fpath)
    i_beg = N_per_tone*res_idx
    i_end = N_per_tone*(res_idx+1)
    f_fine = f[i_beg:i_end]
    I_fine = I[i_beg:i_end]
    Q_fine = Q[i_beg:i_end]

    return f_fine, I_fine, Q_fine

def fit_circle_geometric(x, y):
    from scipy.optimize import least_squares
    x = np.asarray(x)
    y = np.asarray(y)

    def residuals(params):
        xc, yc, r = params
        return np.sqrt((x - xc)**2 + (y - yc)**2) - r

    # Initial guess
    x0 = [np.mean(x), np.mean(y), np.std(x)]

    result = least_squares(residuals, x0)
    return result.x

def get_theta(f_fine, I_fine, Q_fine):
    I = I_fine
    Q = Q_fine
    S21 = I+1j*Q

    mag_lin = np.abs(S21)   # magnitude of S21
    phi = np.angle(S21)     # phase of S21

    # normalize to same baseline amplitude
    S21 /= np.mean(mag_lin[:20])

    # normalize to same baseline phase
    S21 *= np.exp(-1j * np.median(phi[:20]))
    
    # remove linear phase
    phi = np.angle(S21)
    phi_1 = phi[10]
    phi_2 = phi[-10]
    slope = (phi_2-phi_1)/(f_fine[-10]-f_fine[10])            # fit to line
    S21 *= np.exp(-1j * (slope*(f_fine-f_fine[10])+phi_1))
    
    I, Q = np.real(S21), np.imag(S21)
    phi = np.angle(S21)

    I_c, Q_c, radius = fit_circle_geometric(I, Q)
    I_off = np.median(np.concat((I[:10], I[-10:])))
    Q_off = np.median(np.concat((Q[:10], Q[-10:])))
    theta = np.atan2(Q_off-Q_c, I_off-I_c)

    return theta

def transform2unitcirc(f, I, Q, theta):
    S21 = I+1j*Q

    mag_lin = np.abs(S21)   # magnitude of S21
    phi = np.angle(S21)     # phase of S21

    # normalize to same baseline amplitude
    S21 /= np.mean(mag_lin[:20])

    # normalize to same baseline phase
    S21 *= np.exp(-1j * np.median(phi[:20]))
    
    # remove linear phase
    phi = np.angle(S21)
    phi_1 = phi[10]
    phi_2 = phi[-10]
    slope = (phi_2-phi_1)/(f[-10]-f[10])            # fit to line
    S21 *= np.exp(-1j * (slope*(f-f[10])+phi_1))
    
    I, Q = np.real(S21), np.imag(S21)
    phi = np.angle(S21)

    # rotate the circle around (1, 0) so that center is on real axis and off-resonance is at (1,0)
    I_off = np.median(np.concat((I[:10], I[-10:])))
    Q_off = np.median(np.concat((Q[:10], Q[-10:])))
    I -= I_off
    Q -= Q_off
    
    S21 = I + 1j*Q
    S21 *= np.exp(-1j*theta)    # rotate so that on-resonance is on real axis
    I = np.real(S21) + 1        # shift off-resonance back to (1, 0)
    Q = np.imag(S21)
    S21 = I + 1j*Q

    # using algebra to find the center
    I1 = 1
    Q1 = 0
    I2 = I[np.argmin(S21)]
    Q2 = Q[np.argmin(S21)]
    Ic = 0.5*(I1+I2) + 0.5*((Q2-Q1)**2)/(I2-I1) # center of the circle
    Qc = 0                                      # center of the circle
    radius = I1-Ic

    # shift the center to (0, 0)
    I -= Ic
    Q -= Qc
    # normalize the circle to unit circle
    I /= radius
    Q /= radius
    
    return I, Q

def is_bifurcated(f, I, Q, theta, threshold, return_dIQ=False):
    I, Q = transform2unitcirc(f, I, Q, theta)
    
    # find the distance between to points in the IQ circle
    df = f[1]-f[0]
    dI = np.diff(I)/df
    dQ = np.diff(Q)/df
    dIQ = np.sqrt(dI**2 + dQ**2)

    if return_dIQ:
        return dIQ
    
    medfilter_size = 51
    riq = dIQ/median_filter(dIQ, medfilter_size)

    return np.max(riq) > threshold


def optimize_ares_siq(rfsoc, fres, ares_min, ares_max, ares_cal, qres, fcal_indices, TOL_db, threshold, max_dbm = -50,
                  a_target = 0.5, n_iterations = 10, n_addonly = 3,
                  fine_bw = 0.2, fres_update_method = 'distance', fres_update = True,
                  npoints_gain = 50, npoints_fine = 400, plot_directory = None,
                  verbose = False, N_accums = 5, cut_other_resonators = True):
    import os
    from tqdm.auto import tqdm
    from citkid.primecam.procedures import take_iq_noise
    from citkid.primecam.update_ares import get_rfsoc_power
    from citkid.primecam.update_fres import update_fres
    if plot_directory is not None:
        os.makedirs(plot_directory, exist_ok = True)
    fres, qres = np.array(fres), np.array(qres)
    pbar0 = list(range(n_iterations))
    if verbose:
        pbar0 = tqdm(pbar0, leave = False)
    fit_idx = [i for i in range(len(fres)) if i not in fcal_indices]
    a_max = get_rfsoc_power(max_dbm, np.mean(fres))


    ares = np.full_like(fres, fill_value=ares_min)
    
    ares[fcal_indices] = ares_cal
    a_nls = []
    theta_list = np.zeros_like(fres, dtype=float)
    
    ares_0_list = ares.copy()
    ares_1_list = np.full_like(fres, fill_value=ares_max)
    ares_1_list[fcal_indices] = ares_cal
    ares_history = np.ones(shape=(len(fres), n_iterations), dtype=float)
    state_history = np.zeros(shape=(len(fres), n_iterations), dtype=bool)
    for idx0 in pbar0:
        if verbose:
            pbar0.set_description('sweeping')
        file_suffix = f'{idx0:02d}'
        take_iq_noise(rfsoc, fres, ares, qres, fcal_indices, file_suffix,
                      noise_time = None, fine_bw = fine_bw,
                      take_rough_sweep = False, npoints_gain = npoints_gain,
                      npoints_fine = npoints_fine, N_accums = N_accums)
        np.save(rfsoc.out_directory + f'ares_{idx0:02d}', ares)
        
        # Fit IQ loops
        if verbose:
            pbar0.set_description('fitting')

        if idx0 == 0:
            f, I, Q = np.load(rfsoc.out_directory + f's21_fine_{file_suffix}.npy')

            N_tone = len(fres)
            N_per_tone = len(f) // N_tone

            # iterate over resonators
            for res_idx in range(N_tone):
                if res_idx in fcal_indices: # skip cal tones
                    continue

                # for first iteration (lowest power), need to get theta
                f_fine, I_fine, Q_fine = parse_fiq(rfsoc.out_directory + f's21_fine_{file_suffix}.npy', res_idx=res_idx, N_per_tone=N_per_tone)
                theta_list[res_idx] = get_theta(f_fine, I_fine, Q_fine)
                state = is_bifurcated(f_fine, I_fine, Q_fine, theta_list[res_idx], threshold=threshold)
                state_history[res_idx, idx0] = state

                ares_history[res_idx, idx0] = ares[res_idx]
                # update ares
                ares[res_idx] = ares_max

                

        elif idx0 == 1:
            # iterate over resonators
            for res_idx in range(N_tone):
                if res_idx in fcal_indices: # skip cal tones
                    continue

                f_fine, I_fine, Q_fine = parse_fiq(rfsoc.out_directory + f's21_fine_{file_suffix}.npy', res_idx=res_idx, N_per_tone=N_per_tone)
                state = is_bifurcated(f_fine, I_fine, Q_fine, theta_list[res_idx], threshold=threshold)
                state_history[res_idx, idx0] = state

                ares_history[res_idx, idx0] = ares[res_idx]
                # update ares
                ares[res_idx] = np.sqrt(ares_0_list[res_idx]*ares_1_list[res_idx])  # geometric mean

        else:
            for res_idx in range(N_tone):
                if res_idx in fcal_indices: # skip cal tones
                    continue

                f_fine, I_fine, Q_fine = parse_fiq(rfsoc.out_directory + f's21_fine_{file_suffix}.npy', res_idx=res_idx, N_per_tone=N_per_tone)

                ares_history[res_idx, idx0] = ares[res_idx]
                state = is_bifurcated(f_fine, I_fine, Q_fine, theta_list[res_idx], threshold=threshold)
                state_history[res_idx, idx0] = state
                if state:
                    ares_1_list[res_idx] = ares[res_idx]
                else:
                    ares_0_list[res_idx] = ares[res_idx]
                ares[res_idx] = np.sqrt(ares_0_list[res_idx]*ares_1_list[res_idx])  # geometric mean

        

        if plot_directory is not None:
            # christmas plot
            iter_range = np.array(range(idx0+1), dtype=int)
            fig, ax = plt.subplots(figsize=(12, 6))
            for i in range(len(fit_idx)):
                ax.scatter(np.array([i]*(idx0+1))[ state_history[i, :idx0+1]], iter_range[ state_history[i, :idx0+1]], c='r', marker='o')
                ax.scatter(np.array([i]*(idx0+1))[~state_history[i, :idx0+1]], iter_range[~state_history[i, :idx0+1]], c='g', marker='x')
            ax.set_xlabel('KID Index')
            ax.set_ylabel('Iteration')

            plt.savefig(plot_directory+'/christmas.png', dpi=80, bbox_inches='tight')
            plt.close()

            # ares plot
            fig, ax = plt.subplots(figsize=(8, 6))
            for i, kid_idx in enumerate(fit_idx):
                ax.plot(iter_range, ares_history[kid_idx, iter_range], marker='o', alpha=0.5)
            ax.set_yscale('log')
            ax.set_xlabel('Iteration')
            ax.set_ylabel('ares')
            fig.savefig(plot_directory+'/ares_history.png', dpi=80, bbox_inches='tight')
            plt.close()
            pass

        # update fres
        if (fres_update == 1) & (type(fres_update) == int) & (idx0 == 0):
            f, i, q = np.load(rfsoc.out_directory + f's21_fine_{file_suffix}.npy')
            fres = update_fres(f, i + 1j * q, len(f) // len(fres),
                            fcal_indices = fcal_indices, method = fres_update_method,
                            cut_other_resonators=cut_other_resonators, fres = fres, qres = qres)
            print("fres updated.")
        elif (fres_update == True) & (type(fres_update) == bool):
            f, i, q = np.load(rfsoc.out_directory + f's21_fine_{file_suffix}.npy')
            fres = update_fres(f, i + 1j * q, len(f) // len(fres),
                            fcal_indices = fcal_indices, method = fres_update_method,
                            cut_other_resonators=cut_other_resonators, fres = fres, qres = qres)
            print("fres updated.")
        else:
            print("fres NOT updated.")
        
        if np.all(20*np.log10((ares_1_list/ares_0_list)[fit_idx]) < TOL_db):
            print("Reached TOL. Exiting optimization.")
            break
        # for the last iteration, save the updated ares list
        if idx0 == len(fres) - 1:
            np.save(rfsoc.out_directory + f'ares_{idx0 + 1:02d}', ares)