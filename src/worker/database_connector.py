import json
import os
import time
from abc import ABC, abstractmethod

class DatabaseInterface(ABC):
    @abstractmethod
    def fetch_pending_job(self):
        pass
    
    @abstractmethod
    def complete_job(self, job_id, result_payload):
        pass
        
    @abstractmethod
    def fail_job(self, job_id, error_msg):
        pass

class MockDatabase(DatabaseInterface):
    """
    Simulates a Database using a local JSON file (mock_db.json).
    Use this for testing the worker logic without a real network DB.
    """
    def __init__(self, db_file="mock_db.json"):
        self.db_file = db_file
        self._ensure_db()
        
    def _ensure_db(self):
        if not os.path.exists(self.db_file):
            print(f"[MockDB] Creating empty DB at {self.db_file}")
            with open(self.db_file, "w") as f:
                json.dump([], f)
                
    def _read_db(self):
        with open(self.db_file, "r") as f:
            try:
                return json.load(f)
            except:
                return []
                
    def _write_db(self, data):
        with open(self.db_file, "w") as f:
            json.dump(data, f, indent=2)

    def fetch_pending_job(self):
        """
        Finds the first job with status 'PENDING'.
        Sets it to 'PROCESSING' atomically (simulated).
        """
        data = self._read_db()
        target_job = None
        
        for job in data:
            if job.get("status") == "PENDING":
                job["status"] = "PROCESSING"
                target_job = job
                break
        
        if target_job:
            self._write_db(data)
            print(f"[MockDB] Locked Job {target_job['id']} for processing.")
            return target_job
        return None

    def complete_job(self, job_id, result_payload):
        data = self._read_db()
        for job in data:
            if job["id"] == job_id:
                job["status"] = "COMPLETED"
                job["summary_encrypted"] = result_payload
                job["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                break
        self._write_db(data)
        print(f"[MockDB] Job {job_id} marked COMPLETED.")

    def fail_job(self, job_id, error_msg):
        data = self._read_db()
        for job in data:
            if job["id"] == job_id:
                job["status"] = "FAILED"
                job["error"] = error_msg
                break
        self._write_db(data)
        print(f"[MockDB] Job {job_id} marked FAILED.")

# Setup for real DBs later
class MongoDatabase(DatabaseInterface):
    def __init__(self, uri, db_name, input_coll, output_coll):
        try:
            import pymongo
            self.client = pymongo.MongoClient(uri)
            self.db = self.client[db_name]
            self.input_coll = self.db[input_coll]
            self.output_coll = self.db[output_coll]
            print(f"[MongoDB] Connected to {db_name} (In: {input_coll}, Out: {output_coll})")
        except Exception as e:
            print(f"[MongoDB] Connection Failed: {e}")
            raise e

    def fetch_pending_job(self):
        """
        Finds one 'PENDING' or 'received' job in INPUT collection and sets it to 'PROCESSING'.
        """
        try:
             # Atomic find_one_and_update
             # We look for either PENDING or received
             query_filter = {"status": {"$in": ["PENDING", "received"]}}
             job = self.input_coll.find_one_and_update(
                 query_filter,
                 {"$set": {"status": "PROCESSING", "processed_at": time.strftime("%Y-%m-%d %H:%M:%S")}},
                 return_document=True
             )
             if job:
                 job['id'] = str(job['_id'])
                 print(f"[MongoDB] Locked Job {job['id']} (Status: {job.get('status')})")
                 return job
             return None
        except Exception as e:
            print(f"[MongoDB] Fetch Error: {e}")
            return None

    def complete_job(self, job_id, result_payload):
        # Legacy/Direct DB Mode
        from bson.objectid import ObjectId
        try:
            # 1. Write Summary to OUTPUT Collection
            summary_doc = {
                "original_file_id": job_id,
                "summary_encrypted": result_payload,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "READY"
            }
            res = self.output_coll.insert_one(summary_doc)
            print(f"[MongoDB] Summary saved to Output Coll with ID: {res.inserted_id}")
            
            # 2. Update INPUT Collection status
            self.input_coll.update_one(
                {"_id": ObjectId(job_id)},
                {"$set": {
                    "status": "COMPLETED", 
                    "summary_id": str(res.inserted_id),
                    "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")
                }}
            )
            print(f"[MongoDB] Input Job {job_id} marked COMPLETED.")
        except Exception as e:
             print(f"[MongoDB] Complete Error: {e}")

    def mark_job_completed(self, job_id):
        """
        Just updates the status in the Input Collection.
        Used when the result is delivered via API.
        """
        from bson.objectid import ObjectId
        try:
            self.input_coll.update_one(
                {"_id": ObjectId(job_id)},
                {"$set": {
                    "status": "COMPLETED", 
                    "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")
                }}
            )
            print(f"[MongoDB] Input Job {job_id} marked COMPLETED (API Upload).")
        except Exception as e:
             print(f"[MongoDB] Mark Complete Error: {e}")

    def fail_job(self, job_id, error_msg):
        from bson.objectid import ObjectId
        try:
            # Only update Input collection
            self.input_coll.update_one(
                {"_id": ObjectId(job_id)},
                {"$set": {
                    "status": "FAILED", 
                    "error": error_msg,
                    "failed_at": time.strftime("%Y-%m-%d %H:%M:%S")
                }}
            )
            print(f"[MongoDB] Job {job_id} marked FAILED.")
        except Exception as e:
             print(f"[MongoDB] Fail Error: {e}")
