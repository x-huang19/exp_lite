import numpy as np
from scripts.audit_training_line_snr1hz import hann_noise_1hz, ratio_db


def test_hann_white_noise_psd_and_linear_aggregation():
    fs=2000;window=np.hanning(fs)
    rng=np.random.default_rng(918)
    noise=rng.normal(0,2,(512,fs))
    fft=np.fft.rfft(noise*window,axis=1)
    psd=hann_noise_1hz(np.abs(fft[:,118]),fs,window)
    assert np.isclose(psd.mean(),4/(fs/2),rtol=.12)
    ratio=lambda a,b:10*np.log10(a/b)
    assert np.isclose(ratio_db([2.,8.],[1.,1.],ratio),10*np.log10(5.))
