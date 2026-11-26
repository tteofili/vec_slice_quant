"""
quantizers/
===========
Uniform quantizer interface for the multi-quantizer study.  Every quantizer
receives unit-normalised float32 vectors and reports memory as bits per stored
vector (see ``_common.py`` for the accounting convention).

Scalar quantizers (bits per dimension is the knob)
    OSQQuantizer     Optimized Scalar Quantizer (Lucene / Elasticsearch)
    SQQuantizer      uniform SQ with per-dimension range ("SQ") or per-vector
                     range ("LVQ"); no interval optimisation, no rotation
    RotSQQuantizer   centring + random rotation + MSE-optimal global-range SQ
    RaBitQQuantizer  (Extended-)RaBitQ, 1..7 bits, debiased estimator

Product-quantization family (bits per dimension is the knob, M is derived)
    PQQuantizer      PQ with ADC search
    IVFPQQuantizer   coarse quantizer + residual PQ (shared codebooks)
    OPQQuantizer     learned rotation + PQ

Joint reduction + quantization
    LeanVecQuantizer PCA projection + LVQ
"""

from .base import QuantizerBase
from .leanvec import LeanVecQuantizer
from .opq import OPQQuantizer
from .osq import OSQQuantizer
from .pq import IVFPQQuantizer, PQQuantizer
from .rabitq import RaBitQQuantizer
from .rotsq import RotSQQuantizer
from .sq import SQQuantizer

__all__ = [
    "QuantizerBase",
    "OSQQuantizer",
    "SQQuantizer",
    "RotSQQuantizer",
    "RaBitQQuantizer",
    "PQQuantizer",
    "IVFPQQuantizer",
    "OPQQuantizer",
    "LeanVecQuantizer",
]
