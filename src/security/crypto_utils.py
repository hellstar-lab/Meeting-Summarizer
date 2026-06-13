"""
Encryption/Decryption utilities for backend integration.
Uses AES-256-CBC with PKCS7 padding.
"""
import os
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad
from Crypto.Random import get_random_bytes

# Encryption key from backend guide
ENCRYPTION_KEY = b"ThisIsA32ByteSecretKeyForAESMode"  # 32 bytes for AES-256

def decrypt_file(encrypted_data: bytes) -> str:
    """
    Decrypt AES-256 encrypted data.
    
    Args:
        encrypted_data: Binary data with IV prepended (first 16 bytes)
    
    Returns:
        Decrypted string (JSON transcript)
    """
    # Extract IV (first 16 bytes)
    iv = encrypted_data[:16]
    ciphertext = encrypted_data[16:]
    
    # Create cipher
    cipher = AES.new(ENCRYPTION_KEY, AES.MODE_CBC, iv)
    
    # Decrypt and unpad
    decrypted = unpad(cipher.decrypt(ciphertext), AES.block_size)
    
    return decrypted.decode('utf-8')

def encrypt_summary(summary_text: str) -> bytes:
    """
    Encrypt summary text using AES-256.
    
    Args:
        summary_text: Plain text summary (markdown)
    
    Returns:
        Binary data with IV prepended (IV + ciphertext)
    """
    # Generate random IV
    iv = get_random_bytes(16)
    
    # Create cipher
    cipher = AES.new(ENCRYPTION_KEY, AES.MODE_CBC, iv)
    
    # Pad and encrypt
    padded_data = pad(summary_text.encode('utf-8'), AES.block_size)
    ciphertext = cipher.encrypt(padded_data)
    
    # Prepend IV to ciphertext
    return iv + ciphertext

def test_crypto():
    """Test encryption/decryption roundtrip."""
    test_data = "Hello, this is a test message!"
    
    # Encrypt
    encrypted = encrypt_summary(test_data)
    print(f"Encrypted: {len(encrypted)} bytes")
    
    # Decrypt
    decrypted = decrypt_file(encrypted)
    print(f"Decrypted: {decrypted}")
    
    assert decrypted == test_data, "Roundtrip failed!"
    print("✅ Crypto test passed!")

if __name__ == "__main__":
    test_crypto()
