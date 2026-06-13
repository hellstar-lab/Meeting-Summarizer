import os
import requests
from dotenv import load_dotenv

load_dotenv()

def test_api(meeting_id):
    base_url = os.getenv("BACKEND_URL", "https://minute-maker.onrender.com")
    api_key = os.getenv("API_KEY", "MinuteMaker12345")
    
    url = f"{base_url.rstrip('/')}/get-summary/{meeting_id}"
    print(f"Testing API: {url}")
    
    headers = {
        "X-API-Key": api_key,
        "Accept": "application/json"
    }
    
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        print(f"Status Code: {resp.status_code}")
        print(f"Content-Type: {resp.headers.get('Content-Type')}")
        
        if resp.status_code == 200:
            try:
                data = resp.json()
                print("Response Keys:", list(data.keys()))
                if 'summary_blob' in data:
                    blob = data['summary_blob']
                    print(f"Summary Blob Type: {type(blob)}")
                    if isinstance(blob, str):
                        print(f"Summary Blob Length: {len(blob)}")
                        print(f"Summary Blob Start: {blob[:50]}...")
                    elif isinstance(blob, dict):
                        print(f"Summary Blob Map: {blob}")
                else:
                    print("Field 'summary_blob' NOT found in response!")
                    print("Full Response:", data)
            except Exception as je:
                print(f"JSON Parsing failed: {je}")
                print(f"Raw Response (first 200 chars): {resp.text[:200]}")
        else:
            print(f"Error Response: {resp.text}")
            
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    import sys
    mid = sys.argv[1] if len(sys.argv) > 1 else "session_1767859634834_54nv9mk9b"
    test_api(mid)
