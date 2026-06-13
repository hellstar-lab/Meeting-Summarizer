import time
import os
import json
import subprocess
from dotenv import load_dotenv
from src.security.encryption_manager import EncryptionManager
from src.worker.database_connector import MockDatabase, MongoDatabase

# Load .env variables
load_dotenv()

class BackendWorker:
    def __init__(self):
        print("--- STARTING BACKEND WORKER (PRODUCTION) ---")
        
        # 1. Database Connection
        mongo_uri = os.getenv("MONGODB_URI")
        if mongo_uri:
            print("[Worker] Connecting to Real MongoDB...")
            db_name = os.getenv("DB_NAME", "minutemaker")
            in_coll = os.getenv("ENCRYPTED_COLLECTION", "encrypted")
            out_coll = os.getenv("SUMMARY_COLLECTION", "summary")
            self.db = MongoDatabase(mongo_uri, db_name, in_coll, out_coll)
        else:
            print("[Worker] MONGODB_URI not found. Fallback to MockDatabase.")
            self.db = MockDatabase()

        # 2. Encryption Key
        self.key_hex = os.getenv("ENCRYPTION_KEY")
        if not self.key_hex:
            # Fallback for dev
            print("[Worker] ENCRYPTION_KEY not found. Using Demo Key.")
            self._setup_demo_key()
        else:
            # Convert string key to hex if needed or use as is?
            # User provided "ThisIsA32ByteSecretKeyForAESMode" (32 chars)
            # This is NOT hex. It's ASCII bytes.
            # EncryptionManager expects hex string OR can handle bytes.
            # Let's verify EncryptionManager init.
            # It expects `key_hex` string.
            # So I should convert user's ASCII string to Hex.
            print(f"[Worker] Using Configured Key: {self.key_hex[:4]}***")
            # Convert 32-char string to 64-char hex
            self.key_hex = self.key_hex.encode('utf-8').hex()
            
        self.crypto = EncryptionManager(key_hex=self.key_hex)
        
    def _setup_demo_key(self):
        key_file = "demo_key.txt"
        if os.path.exists(key_file):
            with open(key_file, "r") as f:
                self.key_hex = f.read().strip()
        else:
            # Generate new and save
            key = os.urandom(32).hex()
            with open(key_file, "w") as f:
                f.write(key)
            self.key_hex = key
        print(f"[Worker] Using Generated Key: {self.key_hex[:8]}...")

    def run(self):
        print("[Worker] Polling for jobs...")
        while True:
            # Polling Interval
            time.sleep(5) 
            job = self.db.fetch_pending_job()
            if job:
                self.process_job(job)
    
    def process_job(self, job):
        try:
            print(f"[Worker] Processing Job {job['id']}...")
            
            # 1. Decrypt Input
            # Support both User Schema (transcript_blob) and Legacy (payload)
            if 'transcript_blob' in job:
                 print("[Worker] Found 'transcript_blob' (Binary Mode)")
                 raw_bytes = job['transcript_blob']
                 raw_content = self.crypto.decrypt_binary(raw_bytes)
            elif 'payload' in job:
                 print("[Worker] Found 'payload' (Legacy JSON Mode)")
                 raw_content = self.crypto.decrypt(job['payload']['iv'], job['payload']['content'])
            else:
                 raise Exception("Job missing 'transcript_blob' or 'payload'")
            
            # 2. Save to Temp File for Pipeline
            temp_in = f"temp_{job['id']}.json"
            with open(temp_in, "w") as f:
                f.write(raw_content)
                
            # 3. Run Pipeline
            # We use the existing CLI interface of continual_pipeline.py
            cmd = ["python", "continual_pipeline.py", temp_in]
            subprocess.run(cmd, check=True, capture_output=True)
            
            # 4. Find Output Files (MD and PDF)
            # The pipeline output filename is predictable: `summary_v1.0.*_{temp_in}.md`
            candidates = [f for f in os.listdir(".") if f.startswith("summary_") and f"temp_{job['id']}.md" in f]
            
            if not candidates:
                 raise Exception("Pipeline did not produce summary file")
            
            # Sort by time to get latest
            latest_md = sorted(candidates, key=os.path.getmtime)[-1]
            latest_pdf = latest_md.replace('.md', '.pdf')
            
            # Verify PDF exists
            if not os.path.exists(latest_pdf):
                raise Exception(f"Pipeline produced Markdown but PDF is missing: {latest_pdf}")
            
            print(f"[Worker] Found generated PDF: {latest_pdf}")
            
            # Read PDF bytes
            with open(latest_pdf, "rb") as f:
                pdf_bytes = f.read()
            
            # 5. Encrypt Output and Submit to Backend API
            backend_url = os.getenv("BACKEND_URL")
            
            if not backend_url:
                raise Exception("BACKEND_URL not set - cannot submit summary")
            
            import requests
            print(f"[Worker] Encrypting PDF summary ({len(pdf_bytes)} bytes)...")
            
            # Binary Encryption (IV + Ciphertext)
            # Pass raw bytes to encrypt_binary
            encrypted_bytes = self.crypto.encrypt_binary(pdf_bytes)
            
            # Prepare Multipart Upload
            files = {
                "file": ("summary.aes", encrypted_bytes, "application/octet-stream")
            }
            
            # Use User's meetingId if available, else job _id
            meeting_id = job.get('meetingId', job['id'])
            data = {"meetingId": meeting_id}
            
            # Construct Full URL
            target_url = f"{backend_url.rstrip('/')}/nlp-submit-summary"
            print(f"[Worker] Submitting to backend API: {target_url}")
            print(f"[Worker] Meeting ID: {meeting_id}")
            
            # Submit to backend API - backend handles DB storage
            resp = requests.post(target_url, files=files, data=data, timeout=30)
            print(f"[Worker] API Response: {resp.status_code}")
            
            if resp.status_code in [200, 201]:
                print(f"[Worker] ✅ Backend accepted summary")
                # Only update input collection status - backend stores summary in DB
                self.db.mark_job_completed(job['id'])
            else:
                error_msg = f"Backend API returned {resp.status_code}: {resp.text}"
                print(f"[Worker] ❌ {error_msg}")
                raise Exception(error_msg)
            
            # Cleanup
            if os.path.exists(temp_in): os.remove(temp_in)
            if os.path.exists(latest_md): os.remove(latest_md)
            if os.path.exists(latest_pdf): os.remove(latest_pdf)
            print(f"[Worker] Job {job['id']} Success!")
            
        except Exception as e:
            print(f"[Worker] Job {job['id']} Failed: {e}")
            self.db.fail_job(job['id'], str(e))

if __name__ == "__main__":
    worker = BackendWorker()
    worker.run()
