import os
import sys
import json
from dotenv import load_dotenv

# Add parent directory to path to import encryption_manager
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encryption_manager import EncryptionManager

# Load environment variables
load_dotenv()

def encrypt_file():
    input_file = "labeled_raw_9.json"
    output_file = "labeled_raw_9.json.bin"
    
    # 1. Read the cleartext JSON
    if not os.path.exists(input_file):
        print(f"❌ Error: {input_file} not found.")
        return

    with open(input_file, "r") as f:
        cleartext_data = f.read()
    
    print(f"File loaded: {len(cleartext_data)} chars")

    # 2. Encrypt
    key = os.getenv("ENCRYPTION_KEY")
    if not key:
        print("❌ Error: ENCRYPTION_KEY not found in .env")
        return
        
    print(f"Using Key: {key[:4]}***")
    crypto = EncryptionManager(key_hex=key.encode('utf-8').hex())
    
    # Encrypt to binary (IV + Ciphertext)
    encrypted_bytes = crypto.encrypt_binary(cleartext_data)
    
    # 3. Save to file
    with open(output_file, "wb") as f:
        f.write(encrypted_bytes)
        
    print(f"\n✅ SUCCESS: Encrypted file created: {output_file}")
    print(f"Size: {len(encrypted_bytes)} bytes")

if __name__ == "__main__":
    encrypt_file()
