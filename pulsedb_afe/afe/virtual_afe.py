"""Virtual AFE compositor. Identity path is a strict bypass.

Stage order (spec §4.7, deterministic):
    analog LP -> analog HP -> noise -> sampling -> quantization -> clipping
``clip_position="pre_adc"`` moves clipping to just before sampling instead
(amplifier saturation physically precedes the ADC); default keeps spec order.

IMPORTANT for the downstream pipeline
    The validated digital chain filters the WHOLE context (sosfiltfilt) and only
    then slices the centre window. Therefore experiments must use
    ``process_context`` (returns the full degraded context) and hand THAT to
    ``apply_with_context``. ``__call__`` (centre slice only) is for inspection
    and unit tests; feeding its output to the digital filter would filter a
    1250-sample window in isolation and break the reference equivalence.

All thresholds (noise_sigma, V_FS/offset, clip limits) are FIXED externally;
nothing is rescaled per window (spec §4.3 / §4.5).
Noise needs an explicit independent stream per segment: pass ``rng`` or
``seed_key=(subject_id, segment_idx)``; silently reusing one seed for every
segment is rejected.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .analog_filters import make_analog_lowpass, make_analog_highpass, apply_causal
from .noise import add_white_gaussian_ctx, segment_rng
from .sampling import simulate_sampling
from .quantization import quantize
from .clipping import clip


@dataclass
class AFEConfig:
    # Analog filter stage (None = disabled)
    analog_lp_hz: float | None = None
    analog_hp_hz: float | None = None
    analog_order: int = 1                 # spec v1.0: first-order analog-style (single pole, bilinear)
    # Noise (None = disabled). noise_sigma MUST be pre-computed per subject/interval.
    noise_sigma: float | None = None
    noise_seed: int = 0            # = realization index; combined with seed_key
    # Sampling (fs_target == fs_nominal is identity; > fs_nominal is an error)
    fs_nominal: float = 125.0
    fs_target: float | None = None
    # Quantization (bits and v_fs both required if enabled)
    quantization_bits: int | None = None
    quantization_v_fs: float | None = None
    quantization_offset: float = 0.0       # mid-scale value of the ADC range
    # Clipping (both required if enabled)
    clip_v_min: float | None = None
    clip_v_max: float | None = None
    clip_position: str = "post_quant"      # "post_quant" (spec order) | "pre_adc"

    def validate(self):
        if self.fs_nominal <= 0:
            raise ValueError("fs_nominal must be > 0")
        for name in ("analog_lp_hz", "analog_hp_hz"):
            v = getattr(self, name)
            if v is not None and not 0 < v < self.fs_nominal / 2:
                raise ValueError(f"{name} must be in (0, fs_nominal/2)")
        if self.analog_order < 1:
            raise ValueError("analog_order must be >= 1")
        if self.noise_sigma is not None and self.noise_sigma < 0:
            raise ValueError("noise_sigma must be >= 0")
        if self.fs_target is not None:
            if self.fs_target <= 0:
                raise ValueError("fs_target must be > 0")
            if self.fs_target > self.fs_nominal:
                raise ValueError("fs_target must be <= fs_nominal")
        if (self.quantization_bits is None) != (self.quantization_v_fs is None):
            raise ValueError("quantization_bits and quantization_v_fs must both be set or both be None")
        if self.quantization_bits is not None:
            if self.quantization_bits < 1:
                raise ValueError("quantization_bits must be >= 1")
            if not self.quantization_v_fs > 0:
                raise ValueError("quantization_v_fs must be > 0")
        if (self.clip_v_min is None) != (self.clip_v_max is None):
            raise ValueError("clip_v_min and clip_v_max must both be set or both be None")
        if self.clip_v_min is not None and self.clip_v_min >= self.clip_v_max:
            raise ValueError("clip_v_min must be < clip_v_max")
        if self.clip_position not in ("post_quant", "pre_adc"):
            raise ValueError("clip_position must be 'post_quant' or 'pre_adc'")


class VirtualAFE:
    def __init__(self, config: AFEConfig):
        config.validate()
        self.config = config
        self._lp_sos = None
        self._hp_sos = None
        if config.analog_lp_hz is not None:
            self._lp_sos = make_analog_lowpass(config.analog_lp_hz, config.fs_nominal,
                                               config.analog_order)
        if config.analog_hp_hz is not None:
            self._hp_sos = make_analog_highpass(config.analog_hp_hz, config.fs_nominal,
                                                config.analog_order)

    @property
    def is_identity(self) -> bool:
        c = self.config
        return (c.analog_lp_hz is None and c.analog_hp_hz is None
                and c.noise_sigma is None
                and (c.fs_target is None or c.fs_target == c.fs_nominal)
                and c.quantization_bits is None
                and c.clip_v_min is None)

    def process_context(self, context: np.ndarray, sl: slice,
                        rng: np.random.Generator | None = None,
                        seed_key: tuple[int, ...] | None = None) -> np.ndarray:
        """Degrade the WHOLE context; return the full-length array (float64)."""
        c = self.config
        if self.is_identity:
            return np.asarray(context, dtype=np.float64).copy()

        y = np.asarray(context, dtype=np.float64).copy()

        # 1. analog filters: causal, whole context, state continuity preserved
        if self._lp_sos is not None:
            y = apply_causal(self._lp_sos, y)
        if self._hp_sos is not None:
            y = apply_causal(self._hp_sos, y)

        # 2. noise: fixed sigma, independent stream per segment
        if c.noise_sigma is not None:
            if rng is None:
                if seed_key is None:
                    raise ValueError("noise enabled: pass rng= or seed_key=(subject, segment) "
                                     "so each segment gets an independent stream")
                rng = segment_rng(c.noise_seed, *seed_key)
            y = add_white_gaussian_ctx(y, sl, c.noise_sigma, rng)

        # (optional) analog saturation before the ADC
        if c.clip_v_min is not None and c.clip_position == "pre_adc":
            y = clip(y, c.clip_v_min, c.clip_v_max)

        # 3. sampling: AA + sample + reconstruct to fs_nominal
        if c.fs_target is not None and c.fs_target < c.fs_nominal:
            y = simulate_sampling(y, c.fs_target, c.fs_nominal)

        # 4. quantization: fixed range, no per-window rescaling
        if c.quantization_bits is not None:
            y = quantize(y, c.quantization_bits, c.quantization_v_fs, c.quantization_offset)

        # 5. clipping (spec order)
        if c.clip_v_min is not None and c.clip_position == "post_quant":
            y = clip(y, c.clip_v_min, c.clip_v_max)

        return y

    def __call__(self, context: np.ndarray, sl: slice,
                 rng: np.random.Generator | None = None,
                 seed_key: tuple[int, ...] | None = None) -> np.ndarray:
        """Centre slice only (inspection / tests). NOT for the digital filter."""
        if self.is_identity:
            return np.asarray(context[sl], dtype=np.float64).copy()
        return self.process_context(context, sl, rng=rng, seed_key=seed_key)[sl]
