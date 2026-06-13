"""
Google Meet Transcript Parser
Handles the cumulative text format where each entry contains all previous text
"""

import json
import re
from typing import List, Dict, Tuple
from dataclasses import dataclass
import pandas as pd


@dataclass
class Utterance:
    """Single cleaned utterance from the meeting"""
    start_time: float
    text: str
    speaker: str
    
    def __repr__(self):
        return f"[{self.start_time:.1f}s] {self.speaker}: {self.text[:50]}..."


class GoogleMeetParser:
    """
    Parses Google Meet JSON transcripts with cumulative text format.
    
    Key Challenge: Each JSON entry contains ALL previous text plus new text.
    Our approach: Extract only the NEW text added in each timestamp.
    """
    
    def __init__(self, config: dict):
        self.config = config
        # Patterns:
        # 1. Standard: "Name Surname:"
        # 2. All Caps: "NAME SURNAME" (often no colon)
        # 3. No Colon: "Name Surname" followed by Capital letter
        self.speaker_pattern = re.compile(
            r'(?:^|\.\s+)'                          # Start of line or sentence
            r'('                                    # Start Capture of Name
            r'[A-Z]{2,}(?:\s+[A-Z]{2,})+'           # Format 1: HARSHITA TRIPATHI (All Caps)
            r'|'                                    # OR
            r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+'       # Format 2: Ankit Saini (Title Case)
            r')'                                    # End Capture
            r'(?::|\s+(?=[A-Z]))'                   # Followed by Colon OR Space+Capital
        )
        
    def parse(self, json_path: str) -> List[Utterance]:
        """
        Parse Google Meet JSON and extract clean utterances
        
        Args:
            json_path: Path to the JSON file
            
        Returns:
            List of Utterance objects sorted by time
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Step 1: Extract new text from cumulative entries
        raw_utterances = self._extract_new_text(data)
        
        # Step 2: Split by speakers and clean
        clean_utterances = self._split_and_clean_speakers(raw_utterances)
        
        # Step 3: Merge short utterances
        if self.config.get('merge_short_utterances', True):
            clean_utterances = self._merge_short_utterances(clean_utterances)
            
        # Step 4: Normalize speaker names
        clean_utterances = self._normalize_speaker_names(clean_utterances)
        
        return clean_utterances
    
    def _normalize_speaker_names(self, utterances: List[Utterance]) -> List[Utterance]:
        """
        Normalize speaker names to handle inconsistencies.
        e.g., "Reviewer 1" -> "Reviewer", "Alice Bob" -> "Alice B."
        """
        normalized = []
        # First pass: Collect all speakers to find common patterns (optional for advanced)
        
        for u in utterances:
            name = u.speaker.strip()
            
            # Remove "Unknown Speaker" variations
            if "unknown" in name.lower():
                name = "Unknown"
            else:
                # Capitalize properly (Title Case)
                name = name.title()
                
                # Fix common issues like "Alice :"
                name = name.strip(' :;.,')
            
            # Create new utterance with normalized name
            normalized.append(Utterance(
                start_time=u.start_time,
                text=u.text,
                speaker=name
            ))
            
        return normalized
    
    def _extract_new_text(self, data: List[Dict]) -> List[Tuple[float, str]]:
        """
        Extract text from entries.
        
        Handles two formats:
        1. Google Meet Cumulative: entries have 'start' and cumulative 'text'.
        2. Simple List: entries have 'text' only (non-cumulative).
        """
        utterances = []
        prev_text = ""
        
        # Check format based on first entry
        is_simple_format = len(data) > 0 and 'start' not in data[0]
        
        for i, entry in enumerate(data):
            # Handle start time
            if 'start' in entry:
                start_time = float(entry['start'])
            else:
                # Assign dummy timestamp if missing (1.0s increment)
                start_time = float(i) * 1.0
            
            curr_text = entry.get('text', '')
            
            if is_simple_format:
                # Simple format: Text is already distinct
                new_text = curr_text
            else:
                # Cumulative format: Find diff
                new_text = self._find_new_text(prev_text, curr_text)
                prev_text = curr_text
            
            if new_text and new_text.strip():
                utterances.append((start_time, new_text.strip()))
        
        return utterances
    
    def _find_new_text(self, prev: str, curr: str) -> str:
        """
        Find the new text added between prev and curr.
        
        This handles cases where prev is a substring of curr.
        """
        if not prev:
            return curr
        
        # Find where prev ends in curr
        # Google Meet sometimes adds text in the middle, so we use fuzzy matching
        if curr.startswith(prev):
            return curr[len(prev):]
        
        # Fallback: Try to find common suffix and extract difference
        # This handles cases where timestamps cause text reordering
        words_prev = prev.split()
        words_curr = curr.split()
        
        # Find longest common prefix
        common_len = 0
        for i, (wp, wc) in enumerate(zip(words_prev, words_curr)):
            if wp == wc:
                common_len = i + 1
            else:
                break
        
        # Return words after common prefix
        new_words = words_curr[common_len:]
        
        # CRITICAL FIX: If we stripped a Speaker Label representing the active speaker, prepend it.
        # Reconstruct the prefix
        prefix_words = words_curr[:common_len]
        prefix_str = " ".join(prefix_words)
        
        # Check if prefix ends with a likely speaker pattern (e.g. "Unknown Speaker: kasak rathi")
        # Regex: Ends with "Unknown Speaker: name" or "Name:"
        # We look for the LAST occurrence in the prefix.
        
        # Heuristic: If prefix isn't empty and ends with text that looks like a speaker header.
        # "Unknown Speaker: kasak rathi" -> match
        context_pattern = re.compile(r'(Unknown Speaker:\s*[\w ]+|[A-Z][\w ]+:)$')
        match = context_pattern.search(prefix_str)
        
        new_text = ' '.join(new_words)
        
        if match and new_text.strip():
            # The new text immediately follows a speaker declaration in the prefix.
            # We must carry it over.
            speaker_header = match.group(0)
            # Only prepend if the new text doesn't already start with a speaker header (avoid double)
            if not context_pattern.match(new_text):
                 return f"{speaker_header} {new_text}"
                 
        return new_text
    
    def _split_and_clean_speakers(self, utterances: List[Tuple[float, str]]) -> List[Utterance]:
        """
        Split utterances by speaker and clean text.
        Maintains speaker context to resolve "Unknown" segments.
        """
        clean_utterances = []
        last_known_speaker = "Unknown"
        
        # Sliding window / Context Threshold (e.g. 10 seconds gap resets context)
        last_timestamp = 0.0
        
        for start_time, text in utterances:
            # Remove "Unknown Speaker:" prefix (artifact from Meet)
            text = re.sub(r'^Unknown Speaker:\s*', '', text)
            
            # Split by speaker names
            segments = self._split_by_speakers(text)
            
            for speaker, segment_text in segments:
                # Context Tracking Logic
                if speaker == "Unknown":
                    # If we have a recent known speaker (within 15s), assume continuation
                    if last_known_speaker != "Unknown" and (start_time - last_timestamp) < 15.0:
                        speaker = last_known_speaker
                else:
                    # Found a new explicit speaker
                    last_known_speaker = speaker
                
                # Update timestamp of valid speech
                if segment_text.strip():
                    last_timestamp = start_time

                # Clean the text
                cleaned = self._clean_text(segment_text)
                
                if cleaned:  # Only keep non-empty
                    clean_utterances.append(
                        Utterance(
                            start_time=start_time,
                            text=cleaned,
                            speaker=speaker
                        )
                    )
        
        return clean_utterances
    
    def _split_by_speakers(self, text: str) -> List[Tuple[str, str]]:
        """
        Split text by speaker labels.
        
        Pattern: "Speaker Name: text here. Another Name: more text"
        """
        # Find all speaker names and their positions
        matches = list(self.speaker_pattern.finditer(text))
        
        if not matches:
            # No speaker found, assign to "Unknown"
            return [("Unknown", text)]
        
        segments = []
        for i, match in enumerate(matches):
            speaker = match.group(1)
            start = match.end()
            
            # Find end (next speaker or end of text)
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            
            segment_text = text[start:end].strip()
            segments.append((speaker, segment_text))
        
        return segments
    
    def _clean_text(self, text: str) -> str:
        """
        Clean transcript text: remove fillers, fix spacing, etc.
        """
        # Remove common filler words if configured
        if self.config.get('remove_filler_words', True):
            fillers = self.config.get('filler_words', [])
            pattern = r'\b(?:' + '|'.join(map(re.escape, fillers)) + r')\b'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # Fix multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove "You but," artifacts
        text = re.sub(r'\bYou but,?\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\bYou\s+(?=[A-Z])', '', text)
        
        # Capitalize first letter of sentences
        text = '. '.join(s.strip().capitalize() for s in text.split('. ') if s.strip())
        
        return text.strip()
    
    def _merge_short_utterances(self, utterances: List[Utterance]) -> List[Utterance]:
        """
        Merge utterances from the same speaker that are close in time.
        
        Concept: If speaker A talks at 10s and 10.5s, merge into one utterance.
        This reduces fragmentation and improves summary quality.
        """
        if not utterances:
            return []
        
        threshold = self.config.get('merge_threshold_seconds', 2.0)
        merged = [utterances[0]]
        
        for curr in utterances[1:]:
            prev = merged[-1]
            
            # Merge if same speaker and within threshold
            if (curr.speaker == prev.speaker and 
                curr.start_time - prev.start_time <= threshold):
                # Combine texts
                merged[-1] = Utterance(
                    start_time=prev.start_time,
                    text=f"{prev.text} {curr.text}",
                    speaker=prev.speaker
                )
            else:
                merged.append(curr)
        
        return merged
    
    def to_dataframe(self, utterances: List[Utterance]) -> pd.DataFrame:
        """Convert utterances to pandas DataFrame for easier analysis"""
        return pd.DataFrame([
            {
                'start_time': u.start_time,
                'speaker': u.speaker,
                'text': u.text,
                'word_count': len(u.text.split())
            }
            for u in utterances
        ])


def demo_parser(json_path: str):
    """Demo function to test the parser"""
    import yaml
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    parser = GoogleMeetParser(config['data'])
    
    print(f"Parsing {json_path}...")
    utterances = parser.parse(json_path)
    
    print(f"\n✓ Extracted {len(utterances)} clean utterances")
    print("\nFirst 5 utterances:")
    for u in utterances[:5]:
        print(f"  {u}")
    
    # Convert to DataFrame
    df = parser.to_dataframe(utterances)
    print(f"\nDataFrame shape: {df.shape}")
    print(f"\nSpeakers: {df['speaker'].unique()}")
    print(f"Total words: {df['word_count'].sum()}")
    
    return utterances, df


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python json_parser.py <path_to_json>")
        sys.exit(1)
    
    demo_parser(sys.argv[1])