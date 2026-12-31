"""Keeps other websites from using the local server through the user's browser."""

from __future__ import annotations

from ipaddress import ip_address
from urllib.parse import urlsplit

from flask import jsonify, request


def reject_foreign_requests():
    """Refuse requests that come from another site or under a foreign host name.

    The server has no login, and any page open in a browser can send forms to
    localhost. A matching Origin rules that out. Requiring localhost or a plain IP
    address as the host rules out a foreign domain that points to this computer.
    """
    origin = request.headers.get("Origin")
    is_same_origin = origin is None or urlsplit(origin).netloc == request.host
    if is_same_origin and _is_local_name(urlsplit(f"//{request.host}").hostname):
        return None
    return jsonify({"error": "Requests from other websites are not allowed."}), 403


def _is_local_name(host: str | None) -> bool:
    if host is None or host == "localhost":
        return host is not None
    try:
        ip_address(host)
    except ValueError:
        return False
    return True
