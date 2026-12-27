# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations

# LAS 1.4 point formats 6-10 encode return_number/number_of_returns in 4 bits (1..15).
LAS_MAX_RETURNS = 15

# Physical sanity limits requested by the project spec.
MAX_RANGE_NOISE_M = 0.1
MAX_UAV_XY_NOISE_M = 0.5

