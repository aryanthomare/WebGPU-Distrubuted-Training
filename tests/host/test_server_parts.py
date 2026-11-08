import hashlib
import ssl

from cryptography import x509

from host.coordinator.cert import ensure_cert
from host.coordinator.store import ObjectStore


def test_cert_reused_then_regenerated_for_new_ip(tmp_path):     # Review Focus 5
    c1, k1 = ensure_cert(tmp_path, ["localhost"], ["127.0.0.1", "192.168.1.5"])
    first = c1.read_bytes()
    ensure_cert(tmp_path, ["localhost"], ["127.0.0.1", "192.168.1.5"])
    assert c1.read_bytes() == first
    c2, _ = ensure_cert(tmp_path, ["localhost"], ["127.0.0.1", "10.0.0.7"])
    cert = x509.load_pem_x509_certificate(c2.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "10.0.0.7" in [str(i) for i in san.get_values_for_type(x509.IPAddress)]
    assert "localhost" in san.get_values_for_type(x509.DNSName)
    assert c2.read_bytes() != first
    ssl.create_default_context().load_cert_chain(c2, k1)    # the key file matches the new cert


def test_store_content_ids_and_retention():
    s = ObjectStore()
    g = s.put(b"graph")
    a = s.put(b"w1", rnd=1)
    b = s.put(b"w2", rnd=2)
    assert a == hashlib.sha256(b"w1").hexdigest() and s.get(a) == b"w1"
    s.put(b"w3", rnd=3)
    assert s.get(a) is None and s.get(b) == b"w2" and s.get(g) == b"graph"
    assert s.get("0" * 64) is None
