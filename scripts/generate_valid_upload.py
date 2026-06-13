import os
import sys
import json
from dotenv import load_dotenv

# Add parent directory to path to import encryption_manager
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encryption_manager import EncryptionManager

# Load environment variables
load_dotenv()

def generate_payload():
    input_file = "complex_test_transcript.json"
    output_file = "friend_payload.bin"
    
    # 1. Read the cleartext JSON
    if not os.path.exists(input_file):
        print(f"❌ Error: {input_file} not found.")
        return

    with open(input_file, "r") as f:
        cleartext_data = f.read()
    
    print(f"Dataset loaded: {len(cleartext_data)} chars")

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
    print("\n--- INSTRUCTIONS FOR YOUR FRIEND ---")
    print("1. Go to the Backend API Swagger / Postman.")
    print("2. Endpoint: POST /nlp-upload (or equivalent).")
    print(f"3. Upload Field: Select '{output_file}'.")
    print("4. Meeting ID: Enter 'friend_test_01'.")
    print("------------------------------------")

if __name__ == "__main__":
    generate_payload()
