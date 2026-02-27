# SPDX-License-Identifier: Apache-2.0
"""
vLLM Model Security Module

Provides encryption, licensing, and authorization capabilities for protecting
model weights during distribution and runtime.
"""

from vllm.model_security.crypto import (
    ModelEncryptor,
    ModelDecryptor,
    generate_dek,
)
from vllm.model_security.license import (
    LicenseManager,
    LicenseValidator,
    LicenseInfo,
)
from vllm.model_security.fingerprint import (
    get_machine_fingerprint,
    FingerprintPolicy,
)

__all__ = [
    "ModelEncryptor",
    "ModelDecryptor",
    "generate_dek",
    "LicenseManager",
    "LicenseValidator",
    "LicenseInfo",
    "get_machine_fingerprint",
    "FingerprintPolicy",
]
