"""Read certificate fingerprints from unambiguous APK v1 certificate blocks."""
from __future__ import annotations

import hashlib
import zipfile


def single_v1_certificate(apk):
    """Extract an unambiguous certificate fingerprint; NOT signature verification.

    Fail closed for absent v1 blocks or multiple certificates rather than
    pretending a PKCS#7 certificate bag identifies its actual signer.
    """
    from cryptography.hazmat.primitives.serialization import Encoding, pkcs7

    fingerprints = set()
    with zipfile.ZipFile(apk) as archive:
        blocks = [n for n in archive.namelist() if n.upper().startswith("META-INF/")
                  and n.upper().endswith((".RSA", ".DSA", ".EC"))]
        if not blocks:
            raise ValueError("No v1 signing block; obtain verified signer metadata with apksigner")
        for name in blocks:
            if archive.getinfo(name).file_size > 4 * 1024 * 1024:
                raise ValueError("Oversized signing block")
            certs = pkcs7.load_der_pkcs7_certificates(archive.read(name))
            if len(certs) != 1:
                raise ValueError("Multiple/absent certificates: apksigner is required")
            fingerprints.add(hashlib.sha256(certs[0].public_bytes(Encoding.DER)).hexdigest())
    if len(fingerprints) != 1:
        raise ValueError("Multiple signer fingerprints: apksigner is required")
    return next(iter(fingerprints))
