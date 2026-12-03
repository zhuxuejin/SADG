"""Certificate extraction must reject ambiguous APK signer metadata."""
import hashlib
from datetime import datetime, timezone, timedelta
import zipfile

import pytest

pytest.importorskip("cryptography")
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import pkcs7
from sadg.apk_identity import single_v1_certificate


def cert_pair(name):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now).not_valid_after(now + timedelta(days=1)).sign(key, hashes.SHA256()))
    return key, cert


def test_unique_v1_certificate_is_hash_of_der(tmp_path):
    key, cert = cert_pair("test")
    blob = pkcs7.PKCS7SignatureBuilder().set_data(b"fixture").add_signer(cert, key, hashes.SHA256()).sign(
        serialization.Encoding.DER, [pkcs7.PKCS7Options.DetachedSignature])
    apk = tmp_path / "fixture.apk"
    with zipfile.ZipFile(apk, "w") as archive:
        archive.writestr("META-INF/CERT.RSA", blob)
    expected = hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
    assert single_v1_certificate(apk) == expected


def test_multicertificate_bag_is_rejected(tmp_path):
    key, cert = cert_pair("signer")
    _, extra = cert_pair("extra")
    blob = (pkcs7.PKCS7SignatureBuilder().set_data(b"fixture").add_signer(cert, key, hashes.SHA256())
            .add_certificate(extra).sign(serialization.Encoding.DER, [pkcs7.PKCS7Options.DetachedSignature]))
    apk = tmp_path / "ambiguous.apk"
    with zipfile.ZipFile(apk, "w") as archive:
        archive.writestr("META-INF/CERT.RSA", blob)
    with pytest.raises(ValueError, match="Multiple/absent"):
        single_v1_certificate(apk)


def test_missing_v1_signer_is_not_fabricated(tmp_path):
    apk = tmp_path / "no_v1.apk"
    with zipfile.ZipFile(apk, "w") as archive:
        archive.writestr("classes.dex", b"fixture")
    with pytest.raises(ValueError, match="No v1"):
        single_v1_certificate(apk)
