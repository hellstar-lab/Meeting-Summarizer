import os
import sys
import base64
from dotenv import load_dotenv

# Add parent directory to path to import encryption_manager
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encryption_manager import EncryptionManager

# Load environment variables
load_dotenv()

def decrypt_blob():
    input_file = "blob_from_db.txt"
    output_pdf = "decrypted_from_db.pdf"
    
    # 1. Read Base64 from file
    print(f"Reading {input_file}...")
    with open(input_file, "r") as f:
        b64_data = f.read().strip()
    
    # 2. Decode Base64 -> Encrypted Bytes
    try:
        # Sanitize: Remove any non-base64 characters (like newlines, spaces)
        import re
        b64_data = re.sub(r'[^A-Za-z0-9+/=]', '', b64_data)
        
        # If length is 4n+1, it's definitively invalid. Truncate last char as best effort.
        if len(b64_data) % 4 == 1:
            print(f"⚠️ Truncating 1 extra character at the end (len: {len(b64_data)})")
            b64_data = b64_data[:-1]

        # Fix padding if needed
        missing_padding = len(b64_data) % 4
        if missing_padding:
            b64_data += '=' * (4 - missing_padding)
            print(f"⚠️ Added {4 - missing_padding} padding characters.")
            
        encrypted_bytes = base64.b64decode(b64_data)
        print(f"Decoded Base64: {len(encrypted_bytes)} bytes")
    except Exception as e:
        print(f"❌ Base64 Decode Failed: {e}")
        return

    # 3. Decrypt
    key = os.getenv("ENCRYPTION_KEY")
    if not key:
        print("❌ Error: ENCRYPTION_KEY not found in .env")
        return
        
    print(f"Decrypting with Key: {key[:4]}***")
    crypto = EncryptionManager(key_hex=key.encode('utf-8').hex())
    
    try:
        # decrypt_binary expects raw bytes (IV + Ciphertext)
        # Use return_bytes=True because we expect a PDF
        decrypted_bytes = crypto.decrypt_binary(encrypted_bytes, return_bytes=True)
        print(f"Decrypted: {len(decrypted_bytes)} bytes")
        
        # 4. Save as PDF
        with open(output_pdf, "wb") as f:
            f.write(decrypted_bytes)
            
        print(f"✅ Saved to: {output_pdf}")
        
        # 5. Check Header
        if decrypted_bytes.startswith(b"%PDF"):
             print("✅ VERIFIED: File starts with %PDF header.")
        else:
             print("⚠️ WARNING: File does NOT start with %PDF header.")
             print(f"First 10 bytes: {decrypted_bytes[:10]}")

    except Exception as e:
        print(f"❌ Decryption Failed: {e}")

if __name__ == "__main__":
    decrypt_blob()
