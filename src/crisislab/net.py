"""HTTP helpers that verify TLS against the OS certificate store.

On the author's Windows machine HTTPS is intercepted (antivirus/proxy), so the
bundled CA files of requests/curl_cffi fail. We never disable verification;
instead we trust the OS roots: truststore for `requests`, and an exported PEM
for curl_cffi (used by yfinance). On Linux/Streamlit Cloud this is a no-op.
"""
from __future__ import annotations

import ssl
import sys
from functools import lru_cache
from pathlib import Path

from .config import ROOT

PEM = ROOT / ".certs" / "windows-roots.pem"


def use_os_trust_store() -> None:
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def export_windows_roots(path: Path = PEM) -> Path | None:
    if sys.platform != "win32":
        return None
    seen, pems = set(), []
    for store in ("ROOT", "CA"):
        for der, enc, _trust in ssl.enum_certificates(store):
            if enc == "x509_asn" and der not in seen:
                seen.add(der)
                pems.append(ssl.DER_cert_to_PEM_cert(der))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(pems), encoding="ascii")
    return path


@lru_cache(maxsize=1)
def yf_session():
    """curl_cffi session for yfinance, verifying against OS roots on Windows."""
    from curl_cffi import requests as creq

    verify: bool | str = True
    if sys.platform == "win32":
        verify = str(PEM if PEM.exists() else export_windows_roots())
    return creq.Session(impersonate="chrome", verify=verify)
