import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

def fetch_doc(meeting_id):
    uri = os.getenv("MONGODB_URI")
    db_name = os.getenv("DB_NAME", "minutemaker")
    out_coll_name = os.getenv("SUMMARY_COLLECTION", "summary")
    
    client = MongoClient(uri)
    db = client[db_name]
    out_coll = db[out_coll_name]
    
    print(f"Searching for summary with meetingId: {meeting_id}")
    doc = out_coll.find_one({"meetingId": meeting_id})
    if doc:
        print(f"Found document! ID: {doc['_id']}")
        print(f"Keys: {list(doc.keys())}")
        for k, v in doc.items():
            if k == 'summary_blob':
                print(f"{k}: [BLOB {len(v)} bytes]")
            else:
                print(f"{k}: {v}")
    else:
        # Try original_file_id?
        print("Not found by meetingId. Trying original_file_id...")
        # Since I don't have the _id of the input doc here easily, I'll just search by any field that might match.
        doc = out_coll.find_one({"original_file_id": meeting_id})
        if doc:
             print(f"Found by original_file_id! ID: {doc['_id']}")
        else:
             print("Not found.")

if __name__ == "__main__":
    import sys
    mid = sys.argv[1] if len(sys.argv) > 1 else "session_1767859634834_54nv9mk9b"
    fetch_doc(mid)
