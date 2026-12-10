"""Payload protection: scrypt -> HKDF key schedule, AES-256-GCM, header obfuscation.

Key schedule (one passphrase feeds everything; keys are domain-separated):

    loc_key   = scrypt(pass, salt="vsteg/v1/locator")            # fixed salt; only locates
                                                                 # and masks the 27-byte header
    master    = scrypt(pass, salt=random 16 B, stored in header)
    aes_key   = HKDF-SHA256(master, info="vsteg/v1/aes-256-gcm")  # 32 B
    perm_seed = HKDF-SHA256(master, info="vsteg/v1/stc-path")     # 32 B, payload embedding path

Header (28 B, plaintext but XOR-masked with SHAKE-256(loc_key) so it looks random):
    magic "VS" | version u8 | stc_h u8 | salt[16] | packet_len u32 | n_frames u32

Packet (embedded with STC):  nonce[12] | AES-GCM(aes_key, nonce, inner, aad=header) (ct||tag16)
Inner plaintext:              flags u8 | name_len u16 | name | data (zlib if it helps)

The header is bound to the ciphertext through GCM's associated data, so tampering with
either one makes extraction fail with an authentication error.
"""
from __future__ import annotations

import hashlib
import os
import struct
import zlib
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

MAGIC = b"VS"
VERSION = 2
HEADER_FMT = ">2sBB16sII"
HEADER_LEN = struct.calcsize(HEADER_FMT)  # 28
NONCE_LEN, TAG_LEN = 12, 16
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**15, 8, 1
LOCATOR_SALT = b"vsteg/v1/locator"


class AuthError(Exception):
    """Wrong passphrase, no payload, or the stego video was modified."""


def _scrypt(passphrase: str, salt: bytes) -> bytes:
    return Scrypt(salt=salt, length=32, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P).derive(
        passphrase.encode("utf-8"))


def _hkdf(master: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(master)


def locator_key(passphrase: str) -> bytes:
    return _scrypt(passphrase, LOCATOR_SALT)


def _mask(loc_key: bytes, n: int) -> bytes:
    return hashlib.shake_256(b"vsteg/v1/header-mask" + loc_key).digest(n)


@dataclass
class Keys:
    aes_key: bytes
    perm_seed: bytes


def derive_keys(passphrase: str, salt: bytes) -> Keys:
    master = _scrypt(passphrase, salt)
    return Keys(_hkdf(master, b"vsteg/v1/aes-256-gcm"), _hkdf(master, b"vsteg/v1/stc-path"))


def pack_inner(data: bytes, name: str = "") -> bytes:
    nb = name.encode("utf-8")[:65535]
    z = zlib.compress(data, 9)
    flags, body = (1, z) if len(z) < len(data) else (0, data)
    return struct.pack(">BH", flags, len(nb)) + nb + body


def unpack_inner(inner: bytes) -> tuple[bytes, str]:
    flags, nl = struct.unpack(">BH", inner[:3])
    name = inner[3:3 + nl].decode("utf-8", "replace")
    body = inner[3 + nl:]
    return (zlib.decompress(body) if flags & 1 else body), name


def packet_len_for(data: bytes, name: str = "") -> int:
    """Exact size of the embedded packet for this file (after compression)."""
    return NONCE_LEN + len(pack_inner(data, name)) + TAG_LEN


def seal(passphrase: str, data: bytes, name: str, n_frames_fn, h: int = 10):
    """Encrypt. `n_frames_fn(packet_len) -> n_frames` lets the caller size the cover
    before the header (which is AAD) is fixed. Returns (masked_header, packet, keys)."""
    salt = os.urandom(16)
    keys = derive_keys(passphrase, salt)
    inner = pack_inner(data, name)
    packet_len = NONCE_LEN + len(inner) + TAG_LEN
    n_frames = n_frames_fn(packet_len)
    header = struct.pack(HEADER_FMT, MAGIC, VERSION, h, salt, packet_len, n_frames)
    nonce = os.urandom(NONCE_LEN)
    packet = nonce + AESGCM(keys.aes_key).encrypt(nonce, inner, header)
    assert len(packet) == packet_len
    masked = bytes(a ^ b for a, b in zip(header, _mask(locator_key(passphrase), HEADER_LEN)))
    return masked, packet, keys


def open_header(passphrase: str, masked: bytes):
    loc = locator_key(passphrase)
    header = bytes(a ^ b for a, b in zip(masked, _mask(loc, HEADER_LEN)))
    magic, ver, h, salt, packet_len, n_frames = struct.unpack(HEADER_FMT, header)
    if magic != MAGIC or ver != VERSION or not 4 <= h <= 14:
        raise AuthError("no payload found (wrong passphrase or not a stego video)")
    return header, salt, packet_len, n_frames, h


def open_packet(keys: Keys, header: bytes, packet: bytes) -> tuple[bytes, str]:
    from cryptography.exceptions import InvalidTag
    try:
        inner = AESGCM(keys.aes_key).decrypt(packet[:NONCE_LEN], packet[NONCE_LEN:], header)
    except InvalidTag as e:
        raise AuthError("authentication failed: video was modified or passphrase is wrong") from e
    return unpack_inner(inner)
