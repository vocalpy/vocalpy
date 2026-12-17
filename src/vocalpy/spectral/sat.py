
"""Spectral methods for Sound Analysis Tools for Matlab (SAT).

Code adapted from [1]_, [2]_, and [3]_.

.. [1] `Sound Analysis Tools <http://soundanalysispro.com/matlab-sat>`_ for Matlab (SAT) by Ofer Tchernichovski
.. [2] `birdsonganalysis <https://github.com/PaulEcoffet/birdsonganalysis>`_  by Paul Ecoffet
.. [3] `avn <https://github.com/theresekoch/avn/blob/main/avn/acoustics.py>`_
   by Therese Koch, specifically the acoustics module
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import librosa
import numpy as np
import numpy.typing as npt
import scipy.signal.windows

if TYPE_CHECKING:
    from .. import Sound, Spectrogram


def _sat_multitaper(
    sound: Sound, n_fft=400, hop_length=40
) -> tuple[Spectrogram, npt.NDArray, npt.NDArray]:
    """Compute multi-taper spectrogram in the same way as the
    Sound Analysis Toolbox for Matlab (SAT).

    This is a helper function used by both :func:`sat_multitaper`
    and :func:`vocalpy.feature.sat.similarity_features`.

    Parameters
    ----------
    sound : vocalpy.Sound
        Sound loaded from a file. Multi-channel is supported.
    n_fft : int
        FFT window size.
    hop_length : int
        Number of audio samples between adjacent STFT columns.
    freq_range : float
        Range of frequencies to use, given as a value
        between zero and one.
        Default is 0.5, which means
        "Use the first half of the frequencies,
        from zero to :math:`f_s/4`
        (half the Nyquist frequency)".

    Returns
    -------
    power_spectrogram : vocalpy.Spectrogram
        A multi-taper spectrogram computed using DPSS tapers
        as described in [1]_. See [2]_ and [3]_ for rationale.
    spectra1 : numpy.ndarray
        The first of the two sets of tapered spectra
        used to create the multi-taper spectrogram.
    spectra2 : numpy.ndarray
        The second of the two sets of tapered spectra
        used to create the multi-taper spectrogram.

    See Also
    --------
    :func:`vocalpy.features.sat`

    Notes
    -----
    This function is a direct translation to Python
    of code in SAT_sound.m (see References).
    Code adapted from [4]_, [5]_, and [6]_.

    References
    ----------
    .. [1] Babadi, Behtash, and Emery N. Brown.
           "A review of multitaper spectral analysis."
            IEEE Transactions on Biomedical Engineering 61.5 (2014): 1555-1564.
    .. [2] Tchernichovski, Ofer, et al.
           "A procedure for an automated measurement of song similarity."
           Animal behaviour 59.6 (2000): 1167-1176.
    .. [3] Sound Analysis Pro manual: `http://soundanalysispro.com/manual`_.
    .. [4] `Sound Analysis Tools <http://soundanalysispro.com/matlab-sat>`_ for Matlab (SAT) by Ofer Tchernichovski
    .. [5] `birdsonganalysis <https://github.com/PaulEcoffet/birdsonganalysis>`_ by Paul Ecoffet
    .. [6] `avn <https://github.com/theresekoch/avn/blob/main/avn/acoustics.py>`_ by Therese Koch,
           specifically the ``acoustics`` module.
    """
    # ---- make power spec
    audio_pad = np.pad(
        sound.data, pad_width=((0, 0), (n_fft // 2, n_fft // 2))
    )

    windows = librosa.util.frame(
        audio_pad, frame_length=n_fft, hop_length=hop_length
    )

    tapers = scipy.signal.windows.dpss(n_fft, 1.5, Kmax=2)

    # Reuse one temporary array to reduce memory usage.
    tapered_windows = np.empty(
        windows.shape,
        dtype=np.result_type(windows.dtype, tapers.dtype),
    )

    # Apply the first taper and calculate its FFT.
    np.multiply(
        windows,
        tapers[0, :][np.newaxis, :, np.newaxis],
        out=tapered_windows,
    )
    spectra1 = np.fft.fft(tapered_windows, n=n_fft, axis=1)

    # Reuse the temporary array for the second taper.
    np.multiply(
        windows,
        tapers[1, :][np.newaxis, :, np.newaxis],
        out=tapered_windows,
    )
    spectra2 = np.fft.fft(tapered_windows, n=n_fft, axis=1)

    # Calculate the power spectrogram using one output array.
    power_spectrogram = np.abs(spectra1) + np.abs(spectra2)
    np.square(power_spectrogram, out=power_spectrogram)

    f = librosa.fft_frequencies(sr=sound.samplerate, n_fft=n_fft)
    power_spectrogram = power_spectrogram[:, : f.shape[-1], :]

    # make power spectrum into Spectrogram
    t = librosa.frames_to_time(
        np.arange(windows.shape[-1]),
        sr=sound.samplerate,
        hop_length=hop_length,
        n_fft=n_fft,
    )

    from .. import Spectrogram

    power_spectrogram = Spectrogram(
        data=power_spectrogram, frequencies=f, times=t
    )

    return power_spectrogram, spectra1, spectra2


def sat_multitaper(sound: Sound, n_fft=400, hop_length=40) -> Spectrogram:
    """Compute multi-taper spectrogram in the same way as the
    Sound Analysis Toolbox for Matlab (SAT).

    Parameters
    ----------
    sound : vocalpy.Sound
        Sound loaded from a file. Multi-channel is supported.
    n_fft : int
        FFT window size.
    hop_length : int
        Number of audio samples between adjacent STFT columns.
    freq_range : float
        Range of frequencies to use, given as a value
        between zero and one.
        Default is 0.5, which means
        "Use the first half of the frequencies,
        from zero to :math:`f_s/4`
        (half the Nyquist frequency)".

    Returns
    -------
    power_spectrogram : vocalpy.Spectrogram
        A multi-taper spectrogram computed using DPSS tapers
        as described in [1]_. See [2]_ and [3]_ for rationale.

    See Also
    --------
    :func:`vocalpy.features.sat`

    Notes
    -----
    This function is a direct translation to Python
    of code in SAT_sound.m (see References).
    Code adapted from [4]_, [5]_, and [6]_.

    References
    ----------
    .. [1] Babadi, Behtash, and Emery N. Brown.
           "A review of multitaper spectral analysis."
            IEEE Transactions on Biomedical Engineering 61.5 (2014): 1555-1564.
    .. [2] Tchernichovski, Ofer, et al.
           "A procedure for an automated measurement of song similarity."
           Animal behaviour 59.6 (2000): 1167-1176.
    .. [3] Sound Analysis Pro manual: `http://soundanalysispro.com/manual`_.
    .. [4] `Sound Analysis Tools <http://soundanalysispro.com/matlab-sat>`_ for Matlab (SAT) by Ofer Tchernichovski
    .. [5] `birdsonganalysis <https://github.com/PaulEcoffet/birdsonganalysis>`_ by Paul Ecoffet
    .. [6] `avn <https://github.com/theresekoch/avn/blob/main/avn/acoustics.py>`_ by Therese Koch,
           specifically the ``acoustics`` module.
    """
    spect, _, _ = _sat_multitaper(sound, n_fft, hop_length)
    return spect
