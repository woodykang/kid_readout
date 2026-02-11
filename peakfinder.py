import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import medfilt, convolve
from scipy.signal.windows import boxcar
from scipy.signal import find_peaks

def find_peak(
        vna_fpath,
        peak_fpath,
        kernel_MHz=0.2,
        phi_signif=10,
        mag_signif=1,
        match_tol_khz=10,
        plot=False):
    
    ''' Parameters '''

    if peak_fpath is None:
        save_peak = False
    else:
        save_peak = True

    # smoothing kernel size
    kernel_MHz = 0.2

    # significance of peaks
    phi_signif = 10
    mag_signif = 1

    # matching criterion for peaks found by the two algorithms
    match_tol_khz = 10

    ''' Open file '''
    vna = np.load(vna_fpath)

    freq, real, imag = vna[0] / 1e6, vna[1], vna[2]
    S21 = real + 1j * imag
    S21abs = np.abs(S21)

    NPOINTS = 500

    ''' Step 1: Find resonances using only amplitude (Shubh's version) '''
    def _butterFilter(y, x, btype, cutoff_freqs, order=3, x_time=False):
        import numpy as np
        from scipy.signal import butter, filtfilt

        fs = np.abs(x[1] - x[0])
        nyquist = fs/2
        normal_cutoff = cutoff_freqs / nyquist
        # print(normal_cutoff)
        b, a = butter(order, normal_cutoff, btype=btype, fs=fs)
        filtered_data = filtfilt(b, a, y)

        return filtered_data

    # low pass filter with very low cutoff frequency to get continuum
    S21abs_cont = _butterFilter(S21abs, freq, 'lowpass', 9e-11, order=1)
    S21abs_filt = _butterFilter(S21abs, freq, 'lowpass', 3e-8, order=1)
    S21abs = S21abs_filt

    peaks_shubh, _ = find_peaks(1 - (S21abs / S21abs_cont), height=0.2, distance=1, prominence=0.2)


    ''' Step 2: Find resonances using both amplitude and phase (Wooseok's version) '''
    out_db = 20*np.log10(S21abs)
    out_phi = (np.atan2(imag, real))

    # amplitude stitching
    for idx in range(NPOINTS, len(freq), NPOINTS):
        out_db[idx:] -= out_db[idx]-out_db[idx-1]

    # phase stitching & wrap around
    phi_ = out_phi
    for idx in np.where((np.diff(phi_) >  np.pi) & (np.diff(phi_) < 2*np.pi))[0]:
        phi_[idx+1:] -= 2*np.pi
    for idx in np.where((np.diff(phi_) < -np.pi) & (np.diff(phi_) > -2*np.pi))[0]:
        phi_[idx+1:] += 2*np.pi
    for idx in range(NPOINTS, len(freq), NPOINTS):
        phi_[idx:] -= phi_[idx]-phi_[idx-1]

    # differentiate
    phi_diff = (phi_[2:]-phi_[:-2])/(2)
    dphi = phi_diff / ((freq[2:]-freq[:-2])/2 * 1e6)

    # smooth using running median filter
    if int(kernel_MHz/(freq[1]-freq[0])) % 2:
        kernel_size = int(kernel_MHz/(freq[1]-freq[0]))
    else:
        kernel_size = int(kernel_MHz/(freq[1]-freq[0])) + 1

    out_db_med = medfilt(out_db, kernel_size=kernel_size)
    out_db_flat = out_db - out_db_med
    out_db_flat = convolve(out_db_flat, boxcar(13), mode='same')

    dphi = dphi - medfilt(dphi, kernel_size=kernel_size)
    dphi = medfilt(dphi, kernel_size=3)

    # calculate "runnning" rms of the baseline
    stepsize_dphi = 500
    stepsize_mag = 500
    mag_sig = np.zeros_like(out_db_flat, dtype=float)
    dphi_sig = np.zeros_like(dphi, dtype=float)

    for i in range(0, len(out_db_flat), stepsize_mag):
        if i + 2*stepsize_mag > len(out_db_flat):   # for the last iteration
            mag_sig[i:] = np.std(out_db_flat[i:])
        else:
            mag_sig[i:i+stepsize_mag] = np.std(out_db_flat[i:i+stepsize_mag])

    for i in range(0, len(dphi), stepsize_dphi):
        if i + 2*stepsize_dphi > len(dphi):         # for the last iteration
            dphi_sig[i:] = np.std(dphi[i:])
        else:
            dphi_sig[i:i+stepsize_dphi] = np.std(dphi[i:i+stepsize_dphi])

    # sigma clip - recalculate "running" rms
    sigclip_mask = np.abs(out_db_flat) > 1*mag_sig
    for i in range(0, len(out_db_flat), stepsize_mag):
        if i + 2*stepsize_mag > len(out_db_flat):
            mag_sig[i:] = np.std(out_db_flat[i:][~sigclip_mask[i:]])
        else:
            mag_sig[i:i+stepsize_mag] = np.std(out_db_flat[i:i+stepsize_mag][~sigclip_mask[i:i+stepsize_mag]])

    sigclip_mask = (np.abs(dphi) > 2*dphi_sig)
    for i in range(0, len(dphi), stepsize_dphi):
        if i + 2*stepsize_dphi > len(dphi):
            dphi_sig[i:] = np.std(dphi[i:][~sigclip_mask[i:]])
        else:
            dphi_sig[i:i+stepsize_dphi] = np.std(dphi[i:i+stepsize_dphi][~sigclip_mask[i:i+stepsize_dphi]])

    # find peaks in amplitude and dphi/df
    mag_mask = (out_db_flat - medfilt(out_db_flat, kernel_size=stepsize_mag+1)) < -mag_signif*mag_sig
    dphi_mask = (np.abs(dphi - medfilt(dphi, kernel_size=stepsize_dphi+1)) > phi_signif*dphi_sig)

    common_mask = mag_mask[1:-1] & dphi_mask

    peak_idx = np.where(common_mask)[0]
    chunk_list = np.split(peak_idx, np.where(np.diff(peak_idx) > 3)[0]+1)
    peaks_ = np.zeros(len(chunk_list), dtype=int)

    for i, chunk in enumerate(chunk_list):
        if len(chunk) == 0:
            continue
        peak = chunk[np.argmin(out_db_flat[1:-1][chunk])]
        peaks_[i] = peak

    peaks_wooseok = peaks_ + 1

    ''' Match peaks from the two algorithms '''
    match_tol_idx = match_tol_khz*1e-3/(freq[1]-freq[0])

    overlap = np.abs(np.subtract.outer(peaks_shubh, peaks_wooseok)) < match_tol_idx

    peaks_wooseok_uniq = peaks_wooseok[(np.sum(overlap, axis=0) == 0)]

    peaks_final = np.concat((peaks_shubh, peaks_wooseok_uniq))

    print(f"Number of peaks: {len(peaks_final)}")

    if save_peak == True:
        np.save(file=peak_fpath, arr=peaks_final)

    if plot == True:
        gskw = dict(hspace=0)
        fig, axes = plt.subplots(figsize=(15*0.8, 6*0.8*2), nrows=2, ncols=1, sharex='col', gridspec_kw=gskw)

        ax_phi, ax_mag = axes

        ax_mag.plot(freq, out_db, c='k')

        ax_phi.plot(freq[1:-1], dphi, c='k')
 
        ax_phi.scatter(freq[peaks_wooseok], dphi[peaks_wooseok-1], marker='x', c='r')
        ax_phi.scatter(freq[peaks_shubh], dphi[peaks_shubh-1], marker='+', c='b')
        ax_phi.scatter(freq[peaks_final], dphi[peaks_final-1], marker='o', facecolor='None', edgecolors='g', s=50)

        ax_mag.set_xlim(min(freq), max(freq))
        ax_phi.set_ylim(-1e-3, 1e-3)

        ax_phi.set_ylabel(r'$ \mathrm{d}\phi/\mathrm{d}f \ \left[ \mathrm{rad \ MHz^{-1}} \right]$')
        ax_mag.set_xlabel(r'$f \ \left[ \mathrm{MHz} \right]$')
        ax_mag.set_ylabel(r'$S_{\mathrm{out,flat}} \ \left[ \mathrm{dB} \right]$')

        plt.show()

    return freq[peaks_final]