import numpy as np
import pytest

from scripts.attribution_training_gate_probe import read_peaks
from src.data.preprocess.attribution_grid import SAMPLE_RATE_HZ, check_tile, fixed_tiles


def test_fixed_tiles_share_native_bins_and_keep_one_owner_at_seam():
    t = np.arange(256*SAMPLE_RATE_HZ)/SAMPLE_RATE_HZ
    low, high = list(fixed_tiles(np.cos(2*np.pi*265*t),0))
    assert [tile[0] for tile in (low,high)] == [30,244]
    assert low[1].shape == high[1].shape == (256,256)
    assert np.array_equal(low[1][:,214:],high[1][:,:42])
    assert np.array_equal(low[2],np.arange(256)+.5)
    stitched = np.concatenate([tile[1][:,tile[3]] for tile in (low,high)],axis=1)
    assert (stitched.argmax(axis=1)+30 == 265).all()


def test_grid_validator_rejects_other_shape_and_spacing():
    x=np.zeros((256,256),np.float32)
    with pytest.raises(ValueError,match="frame centers"):
        check_tile(x,np.arange(256)*.5,30)
    with pytest.raises(ValueError,match="magnitude"):
        check_tile(x[:,:255],np.arange(256),30)


def test_shared_aperture_reports_actual_peak_bin_displacement():
    x=np.zeros((2,10),np.float32)
    original=x.copy()
    moved=x.copy()
    original[:,4]=1
    moved[:,5]=1
    bins=np.arange(10)+250
    reference=np.array([254.1,254.2])
    assert np.array_equal(read_peaks(moved,bins,reference)-read_peaks(original,bins,reference),[1,1])
