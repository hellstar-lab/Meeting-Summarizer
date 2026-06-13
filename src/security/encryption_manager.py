import os
import base64
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.backends import default_backend

class EncryptionManager:
    """
    Handles AES-CBC Encryption and Decryption with PKCS7 padding.
    Compatible with standard Frontend crypto libraries (CryptoJS, WebCrypto).
    """
    def __init__(self, key_hex=None):
        # Key management: Prefer ENV, fallback to arg, or generate ephemeral (for testing)
        env_key = os.getenv("AES_SECRET_KEY")
        if key_hex:
            self.key = bytes.fromhex(key_hex)
        elif env_key:
             # Assume ENV provided as Hex string
            self.key = bytes.fromhex(env_key)
        else:
            # TESTING ONLY: Generate a dummy key
            self.key = os.urandom(32) # AES-256
            
    def encrypt(self, plain_text):
        """
        Encrypts text and returns a dict with Hex IV and Base64 Content.
        (Legacy JSON format)
        """
        iv = os.urandom(16)
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=default_backend())
        encryptor = cipher.encryptor()
        
        # PKCS7 Padding
        padder = padding.PKCS7(128).padder()
        padded_data = padder.update(plain_text.encode('utf-8')) + padder.finalize()
        
        ciphertext = encryptor.update(padded_data) + encryptor.finalize()
        
        return {
            "iv": iv.hex(),
            "content": base64.b64encode(ciphertext).decode('utf-8')
        }

    def encrypt_binary(self, data):
        """
        Encrypts data (str or bytes) and returns raw binary bytes: IV + Ciphertext.
        (Format required for .aes file upload)
        """
        iv = os.urandom(16)
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=default_backend())
        encryptor = cipher.encryptor()
        
        # Ensure bytes
        if isinstance(data, str):
            data_bytes = data.encode('utf-8')
        else:
            data_bytes = data
            
        # PKCS7 Padding
        padder = padding.PKCS7(128).padder()
        padded_data = padder.update(data_bytes) + padder.finalize()
        
        ciphertext = encryptor.update(padded_data) + encryptor.finalize()
        
        # Prepend IV to ciphertext
        return iv + ciphertext

    def decrypt_binary(self, raw_bytes, return_bytes=False):
        """
        Decrypts raw binary data (IV + Ciphertext).
        """
        if len(raw_bytes) < 17:
            raise ValueError("Data too short to contain IV")
            
        iv = raw_bytes[:16]
        ciphertext = raw_bytes[16:]
        
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=default_backend())
        decryptor = cipher.decryptor()
        
        try:
            padded_data = decryptor.update(ciphertext) + decryptor.finalize()
            
            # Unpad
            unpadder = padding.PKCS7(128).unpadder()
            plaintext = unpadder.update(padded_data) + unpadder.finalize()
            
            if return_bytes:
                return plaintext
            return plaintext.decode('utf-8')
        except Exception as e:
            print(f"Decryption failed: {e}")
            raise e

    def decrypt(self, iv_hex, b64_content):
        """
        Decrypts data.
        Input: iv (hex string), content (base64 string)
        Returns: Decrypted string
        """
        iv = bytes.fromhex(iv_hex)
        ciphertext = base64.b64decode(content_b64)
        
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=default_backend())
        decryptor = cipher.decryptor()
        
        padded_plaintext = decryptor.update(ciphertext) + decryptor.finalize()
        
        # Unpad
        unpadder = padding.PKCS7(128).unpadder()
        plaintext = unpadder.update(padded_plaintext) + unpadder.finalize()
        
        return plaintext.decode('utf-8')

# Verify logic if run directly
if __name__ == "__main__":
    print("Testing EncryptionManager...")
    mgr = EncryptionManager()
    print(f"Key (Ephemeral): {mgr.key.hex()}")
    
    msg = "This is a secret meeting content."
    print(f"Original: {msg}")
    
    enc = mgr.encrypt(msg)
    print(f"Encrypted: {enc}")
    
    dec = mgr.decrypt(enc['iv'], enc['content'])
    print(f"Decrypted: {dec}")
    
    assert msg == dec
    print("✅ Logic Verified")
