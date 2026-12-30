"""
fits_to_npy.py -- load a FITS file as a numpy array, then export it.

Run from ~/noir_ml/mycode:

    # single patch
    python fits_to_npy.py /home/alex/Downloads/m31bK100.fits sharp.npy

    # whole image
    python fits_to_npy.py m31bK50.fits m31bK50.npy

(Adjust the patch filename to a real file in your patches directory --
no literal '...' paths!)
"""

import sys
import numpy as np
from astropy.io import fits


def fits_to_npy(fits_path, npy_path):
    """Load the first image HDU of a FITS file and save it as .npy."""
    with fits.open(fits_path) as hdul:
        # find the first HDU that actually contains image data
        data = None
        for hdu in hdul:
            if hdu.data is not None:
                data = np.asarray(hdu.data, dtype=np.float32)
                break
        if data is None:
            raise ValueError(f"No image data found in {fits_path}")

    print(f"{fits_path}: shape={data.shape}, dtype={data.dtype}, "
          f"min={data.min():.4g}, max={data.max():.4g}")

    np.save(npy_path, data)
    print(f"saved -> {npy_path}")
    return data


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python fits_to_npy.py <input.fits> <output.npy>")
        sys.exit(1)
    fits_to_npy(sys.argv[1], sys.argv[2])