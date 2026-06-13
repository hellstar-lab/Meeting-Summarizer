"""
Sentence Extraction and Text Cleaning for Meeting Transcripts
Converts utterances into well-formed sentences suitable for extractive summarization
"""

import re
from typing import List, Dict
from dataclasses import dataclass
import nltk
from nltk.tokenize import sent_tokenize

# Download required NLTK data on first run
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


@dataclass
class Sentence:
    """A single sentence with metadata for ranking"""
    id: int
    text: str
    start_time: float
    speaker: str
    position: int  # Position in meeting (0 = first sentence)
    word_count: int
    
    def __repr__(self):
        return f"Sent#{self.id} [{self.start_time:.1f}s]: {self.text[:40]}..."


class SentenceExtractor:
    """
    Extracts and cleans sentences from meeting utterances.
    
    Concept: Utterances are raw speaker turns. We need to:
    1. Split into grammatical sentences
    2. Filter out too-short/too-long sentences
    3. Remove duplicates (common in messy transcripts)
    4. Normalize formatting
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.min_words = config.get('min_sentence_length', 10)
        self.max_words = config.get('max_sentence_length', 100)
    
    def extract_sentences(self, utterances: List) -> List[Sentence]:
        """
        Convert utterances to clean sentences.
        
        Args:
            utterances: List of Utterance objects from parser
            
        Returns:
            List of Sentence objects ready for summarization
        """
        sentences = []
        sentence_id = 0
        position = 0
        seen_texts = set()  # For deduplication
        
        for utterance in utterances:
            # Split utterance into sentences using NLTK
            sent_texts = sent_tokenize(utterance.text)
            
            for sent_text in sent_texts:
                # Clean the sentence
                cleaned = self._clean_sentence(sent_text)
                
                # Filter by length
                word_count = len(cleaned.split())
                if word_count < self.min_words or word_count > self.max_words:
                    continue
                
                # Deduplicate (transcripts often repeat)
                normalized = cleaned.lower().strip()
                if normalized in seen_texts:
                    continue
                seen_texts.add(normalized)
                
                # Create sentence object
                sentence = Sentence(
                    id=sentence_id,
                    text=cleaned,
                    start_time=utterance.start_time,
                    speaker=utterance.speaker,
                    position=position,
                    word_count=word_count
                )
                
                sentences.append(sentence)
                sentence_id += 1
                position += 1
        
        return sentences
    

    def _clean_sentence(self, text: str) -> str:
        """
        Clean a single sentence for better quality.
        STRICT MODE: Removes disfluencies and conversational fillers.
        """
        # 1. Basic whitespace
        text = text.strip()
        
        # 2. Convert to lowercase for cleaning regexes (restored later)
        text_lower = text.lower()
        
        # 3. Remove common disfluencies
        fillers = [
            r'\bum+\b', r'\buh+\b', r'\baah+\b',
            r'\byou know\b', r'\bi mean\b', 
            r'\blike\b', r'\bkind of\b', r'\bsort of\b',
            r'\bactually\b', r'\bbasically\b',
            r'\bright\?', r'\bokay\b'
        ]
        pattern = r',?\s*(?:' + '|'.join(fillers) + r'),?'
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # 4. Remove starting conjunctions/weak starts
        text = re.sub(r'^(and|so|but|or|well|yeah|yep|nope|okay),?\s+', '', text, flags=re.IGNORECASE)
        
        # 5. Fix multiple punctuation
        text = re.sub(r'([.!?]){2,}', r'\1', text)
        
        # 6. Ensure ends with punctuation
        if text and text[-1] not in '.!?':
            text += '.'
        
        # 7. Discard if too short after cleaning
        if len(text.split()) < 4:
            return ""
        
        # 8. Re-capitalize
        if text:
            text = text[0].upper() + text[1:]
            
        # 9. Clean excessive spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def filter_by_quality(self, sentences: List[Sentence]) -> List[Sentence]:
        """
        Additional quality filtering (STRICT MODE).
        """
        filtered = []
        
        # Moderator/Control phrases to ban
        banned_phrases = [
            "can you explain", "tell me about", "what are the updates",
            "let's get ready", "updates of our projectile", "sudanthapli answer",
            "it fixable", "is it from", "can you please"
        ]
        
        # Conversational starters to ban
        banned_starters = ("as if", "so", "and", "you know", "now", "yes", "okay", "but")
        
        for sent in sentences:
            text = sent.text
            
            # 0. Remove internal speaker names FIRST
            # Matches: "Harshita Tripathi", "Harshita tripathi", "HARSHITA TRIPATHI"
            text = re.sub(r'^[A-Z][a-z]+\s+[a-zA-Z]+\s+(?=[a-z])', '', text)
            sent.text = text.strip() # Update the sentence object
            
            text_lower = sent.text.lower()
            words = sent.text.split()
            
            # 1. Length Check (Strict > 7)
            if len(words) < 7:
                continue
                
            # 2. Repeated Tokens (e.g., "frontend frontend", "and and")
            if re.search(r'\b(\w+)\s+\1\b', sent.text, re.IGNORECASE):
                continue
                
            # 3. Bad Starters
            if text_lower.startswith(banned_starters):
                continue
                
            # 4. Moderator / Control Phrases
            if any(phrase in text_lower for phrase in banned_phrases):
                continue
            
            # 5. Specific Artifacts
            if text_lower.startswith(("you but", "you okay", "unknown speaker")):
                continue
            
            # 6. Check if mostly proper nouns (name lists)
            if len(words) == 0: continue
            upper_count = sum(1 for w in words if w[0].isupper())
            if upper_count / len(words) > 0.7:
                continue
            
            # 7. Check for minimum variety
            unique_words = set(w.lower() for w in words)
            if len(unique_words) / len(words) < 0.4:
                continue
            
            filtered.append(sent)
            
        return self.deduplicate_sentences(filtered)

    def deduplicate_sentences(self, sentences: List[Sentence], threshold: float = 0.85) -> List[Sentence]:
        """
        Remove semantic duplicates using TF-IDF and Cosine Similarity.
        """
        if not sentences:
            return []
            
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np
        
        # Get texts
        texts = [s.text for s in sentences]
        if len(texts) < 2:
            return sentences
            
        # Compute TF-IDF
        try:
            tfidf = TfidfVectorizer().fit_transform(texts)
            cosine_sim = cosine_similarity(tfidf)
        except:
            return sentences
            
        keep_indices = []
        rejected_indices = set()
        
        # Greedy Selection: Keep sentence if not similar to already kept ones
        # Sort by length (prefer longer/more detailed?) or keep original order?
        # Let's keep original order to preserve flow, but skip if similar to any PREVIOUS kept
        
        for i in range(len(sentences)):
            if i in rejected_indices:
                continue
                
            keep = True
            for kept_idx in keep_indices:
                sim = cosine_sim[i, kept_idx]
                if sim > threshold:
                    keep = False
                    break
            
            if keep:
                keep_indices.append(i)
                
        return [sentences[i] for i in keep_indices]
    
    def get_statistics(self, sentences: List[Sentence]) -> Dict:
        """Get summary statistics for analysis"""
        if not sentences:
            return {}
        
        word_counts = [s.word_count for s in sentences]
        speakers = [s.speaker for s in sentences]
        
        return {
            'total_sentences': len(sentences),
            'total_words': sum(word_counts),
            'avg_words_per_sentence': sum(word_counts) / len(sentences),
            'min_words': min(word_counts),
            'max_words': max(word_counts),
            'unique_speakers': len(set(speakers)),
            'duration_seconds': max(s.start_time for s in sentences) if sentences else 0
        }


def demo_extraction():
    """Demo the sentence extraction pipeline"""
    from utils.json_parser import GoogleMeetParser, Utterance
    import yaml
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create dummy utterances (in real use, these come from parser)
    utterances = [
        Utterance(10.0, "We need to complete the encryption model. It uses AES-256 CBC.", "Alice"),
        Utterance(15.0, "Yeah. The deadline is Monday so we should integrate it today.", "Bob"),
        Utterance(20.0, "Okay. Can you tell me about your work?", "Alice"),
    ]
    
    extractor = SentenceExtractor(config['data'])
    sentences = extractor.extract_sentences(utterances)
    
    print(f"Extracted {len(sentences)} sentences:")
    for sent in sentences:
        print(f"  {sent}")
    
    stats = extractor.get_statistics(sentences)
    print(f"\nStatistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    return sentences


if __name__ == "__main__":
    demo_extraction()