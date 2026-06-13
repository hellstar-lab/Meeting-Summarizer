import json
import logging
import sys
from typing import List, Tuple
from src.data_prep.json_parser import GoogleMeetParser

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger("Step1")

def load_and_sort(file_path: str) -> List[Tuple[int, float, str, str]]:
    """
    Step 1 Strict Loader
    - Loads JSON
    - Sorts by 'start' (Preserve temporal structure)
    - Extracts 'new' text (Handling cumulative format)
    - Assigns segment_id
    - Returns (segment_id, start_time, raw_text)
    """
    logger.info(f"Loading {file_path}...")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            # Fallback: Plain Text Parsing
            f.seek(0)
            lines = f.readlines()
            data = []
            t = 0.0
            for line in lines:
                line = line.strip()
                if not line: continue
                # Basic heuristic: if it looks like transcript "Name: msg" or just msg
                data.append({
                    "start": t,
                    "text": line
                })
                t += 5.0 # Fabricate time increment
    
    # Validation: Check structure
    if not isinstance(data, list):
        raise ValueError("JSON must be a list of entries.")
        
    # Strict Sort by start time if available, else index
    # We assign a default start of -1 if missing to sort valid ones first? 
    # Meet transcripts usually have 'start'.
    def get_start(entry):
        return float(entry.get('start', 0.0))
        
    # Enforce Temporal Order
    data.sort(key=get_start)
    
    # Check if explicit 'speaker' or 'name' field exists (Simple Format)
    has_explicit_speaker = False
    first_entry = data[0] if (data and isinstance(data, list)) else {}
    if 'speaker' in first_entry or 'name' in first_entry:
        has_explicit_speaker = True
        
    if has_explicit_speaker:
        # Direct Extraction
        output = []
        for idx, entry in enumerate(data):
            start = float(entry.get('start', 0.0))
            if 'timestamp' in entry and start == 0.0:
                 # Try parsing timestamp if start is missing?
                 # ideally 'timestamp' is ISO string. For now, rely on 'start' or idx fallback
                 pass

            # Fallback for start time if 0.0 on all
            if start == 0.0 and idx > 0: start = idx * 1.0 
            
            text = entry.get('text', '').strip()
            if not text: continue
            
            # Support both keys
            spk = entry.get('speaker', entry.get('name', 'Unknown')).strip()
            output.append((idx, start, spk, text))
            
    else:
        # Use Parser for Cumulative/Implicit formats
        # We reuse the robust logic we built in Step 0
        parser = GoogleMeetParser({}) 
        raw_utterances = parser._extract_new_text(data)
        
        # Assign segment_id and format Output
        output = []
        for idx, (start_time, text) in enumerate(raw_utterances):
            text_clean = text.strip()
            if not text_clean: continue
            
            # Speaker is Unknown here, will be inferred by pipeline regex
            output.append((idx, start_time, "Unknown", text_clean))
        
    logger.info(f"STEP 1 COMPLETE: Loaded {len(output)} distinct segments.")
    return output

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python step1_loader.py <json_file>")
        sys.exit(1)
        
    files = sys.argv[1:]
    for f in files:
        segments = load_and_sort(f)
        # Verify output format (Show first 5)
        print(f"\n--- Head of {f} ---")
        for i in range(min(5, len(segments))):
            print(segments[i])
