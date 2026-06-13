import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

def check_status():
    uri = os.getenv("MONGODB_URI")
    db_name = os.getenv("DB_NAME", "minutemaker")
    in_coll_name = os.getenv("ENCRYPTED_COLLECTION", "encrypted")
    out_coll_name = os.getenv("SUMMARY_COLLECTION", "summary")
    
    print(f"Connecting to: {uri[:20]}...")
    client = MongoClient(uri)
    db = client[db_name]
    in_coll = db[in_coll_name]
    out_coll = db[out_coll_name]
    
    print("\n--- INPUT COLLECTION (Encrypted) ---")
    total_in = in_coll.count_documents({})
    print(f"Total documents: {total_in}")
    
    statuses = ["PENDING", "received", "PROCESSING", "COMPLETED", "FAILED"]
    for s in statuses:
        count = in_coll.count_documents({"status": s})
        print(f"Status '{s}': {count}")
    
    print("\n--- OUTPUT COLLECTION (Summary) ---")
    total_out = out_coll.count_documents({})
    print(f"Total documents: {total_out}")
    
    print("\n--- RECENT COMPLETED JOBS ---")
    for doc in in_coll.find({"status": "COMPLETED"}).sort("completed_at", -1).limit(5):
        print(f"ID: {doc['_id']} | MeetingID: {doc.get('meetingId')} | Completed At: {doc.get('completed_at')}")
        
    print("\n--- RECENT SUMMARIES (Full Data Check) ---")
    for doc in out_coll.find().sort("created_at", -1).limit(3):
        print(f"\nID: {doc['_id']}")
        print(f"Keys: {list(doc.keys())}")
        for k, v in doc.items():
            if k == 'summary_encrypted' or k == 'pdf_blob':
                print(f"{k}: [BLOB {len(v)} bytes]" if hasattr(v, '__len__') else f"{k}: {type(v)}")
            else:
                print(f"{k}: {v}")

if __name__ == "__main__":
    check_status()
