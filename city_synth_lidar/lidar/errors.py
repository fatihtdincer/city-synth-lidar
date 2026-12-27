# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ticari kullanım yasaktır; ayrı izin gerekir. Bkz. LICENSE.md ve NOTICE.md.

from __future__ import annotations


class CancelledError(RuntimeError):
    """Raised when the user cancels a long-running LiDAR job."""

