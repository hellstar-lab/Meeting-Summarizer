import os
import sys
import glob
import shutil
import joblib
import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from src.pipeline.step1_loader import load_and_sort
import re
import traceback
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import networkx as nx

# Logger Setup
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger("ContinualPipeline")

# --- Definitions (Re-defining TextStats for safety) ---
class SpeakerRoleLearner:
    """
    Incremental Naive Bayes Learner for Speaker Roles.
    Tracks word counts per category for each speaker.
    """
    def __init__(self, model_path="models/speaker_roles.json"):
        self.model_path = model_path
        self.roles = {
            "Technical": {"latency", "throughput", "encryption", "aes-256", "docker", "k8s", "shard", "mutex", "deadlock", "bug", "code", "deploy", "api", "database", "git"},
            "Management": {"budget", "roadmap", "timeline", "hiring", "cost", "revenue", "strategy", "q4", "objective", "key result", "okr", "quarter", "plan"},
            "Coordination": {"schedule", "invite", "calendar", "meeting", "sync", "email", "zoom", "room", "availability", "agenda", "remind"},
            "Platform": {"aws", "cloud", "region", "availability zone", "s3", "ec2", "terraform", "ansible", "pipeline", "infrastructure"}
        }
        self.data = {} # {Speaker: {Role: Count, total_words: N, best_role: "Unassigned"}}
        self._load()

    def _load(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'r') as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {}

    def save(self):
        # Ensure dir exists
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'w') as f:
            json.dump(self.data, f, indent=2)

    def update(self, speaker, text):
        if not speaker or speaker == "Unknown": return
        
        # Initialize if new
        if speaker not in self.data:
            self.data[speaker] = {r: 0 for r in self.roles}
            self.data[speaker]["total_words"] = 0
            self.data[speaker]["best_role"] = "Unassigned"

        words = text.lower().replace(".", " ").replace(",", " ").split()
        
        # Naive Bayes Update (Bag of Words)
        updated = False
        for w in words:
            for role, vocab in self.roles.items():
                if w in vocab:
                    self.data[speaker][role] += 1
                    updated = True
            self.data[speaker]["total_words"] += 1
            
        if updated:
            self._recalculate_role(speaker)

    def _recalculate_role(self, speaker):
        # Argmax
        stats = self.data[speaker]
        best_role = "Unassigned"
        max_score = 0
        
        for role in self.roles:
            score = stats[role]
            if score > max_score and score > 2: # Min confidence threshold
                max_score = score
                best_role = role
                
        self.data[speaker]["best_role"] = best_role

    def get_role(self, speaker):
        if not speaker or speaker not in self.data:
            return ""
        role = self.data[speaker].get("best_role", "Unassigned")
        return f"[{role}]" if role != "Unassigned" else ""

class KeywordLearner:
    """
    Incremental keyword learning system.
    Extracts and tracks technical terms from meeting content.
    """
    def __init__(self, model_path="models/learned_keywords.json"):
        self.model_path = model_path
        # Base keywords (always highlighted)
        self.base_keywords = {
            'aes', 'aes-256', 'pkcs7', 'json', 'api', 'database', 'encryption', 
            'latency', 'throughput', 'docker', 'k8s', 'kubernetes', 'mutex', 
            'deadlock', 'bug', 'code', 'deploy', 'git', 'shard',
            'zoom', 'slack', 'github', 'aws', 'terraform', 'ansible', 'ec2', 
            's3', 'cloud', 'pipeline',
            'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 
            'sunday', 'today', 'tomorrow', 'eod', 'next week'
        }
        self.learned_keywords = {}  # {keyword: count}
        self._load()
    
    def _load(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'r') as f:
                    self.learned_keywords = json.load(f)
            except Exception:
                self.learned_keywords = {}
    
    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'w') as f:
            json.dump(self.learned_keywords, f, indent=2)
    
    def extract_and_learn(self, text):
        """Extract potential technical keywords from text."""
        # Heuristic: Capitalized words, acronyms, technical patterns
        words = text.split()
        for word in words:
            # Clean word
            clean = re.sub(r'[^\w-]', '', word).lower()
            if len(clean) < 3: continue
            
            # Learn if:
            # 1. All caps (acronym): API, SSL, JWT
            # 2. Contains numbers: AES-256, SHA256
            # 3. Contains hyphens: OAuth-2.0
            # 4. Ends with common tech suffixes: -ify, -tion, -ing (if capitalized)
            
            is_acronym = word.isupper() and len(word) >= 2
            has_numbers = any(c.isdigit() for c in word)
            has_hyphen = '-' in clean
            
            if is_acronym or has_numbers or has_hyphen:
                if clean not in self.base_keywords:
                    self.learned_keywords[clean] = self.learned_keywords.get(clean, 0) + 1
    
    def get_all_keywords(self):
        """Return combined base + learned keywords (with threshold)."""
        # Only include learned keywords that appear 2+ times
        learned = {kw for kw, count in self.learned_keywords.items() if count >= 2}
        return self.base_keywords | learned

class TextStats(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        stats = []
        for text in X:
            words = text.split()
            if not words:
                stats.append([0, 0, 0])
                continue
            stats.append([
                len(words),
                sum(1 for w in words if w[0].isupper()) / (len(words)+1),
                sum(1 for w in words if w.isdigit()) / (len(words)+1)
            ])
        return np.array(stats)

class DecisionFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        # features: [has_modal, has_time, has_action, norm_length, norm_position]
        modals = {"will", "must", "shall", "should", "can", "could", "would", "might", "need"}
        time_words = {"today", "tomorrow", "yesterday", "monday", "tuesday", "wednesday", 
                      "thursday", "friday", "saturday", "sunday", "morning", "afternoon", 
                      "evening", "tonight", "week", "month", "year", "now", "later"}
        actions = {"integrate", "complete", "schedule", "deploy", "fix", "review", 
                   "submit", "send", "update", "verify", "check", "approve", "reject", "decide", "agree"}
        
        feats = []
        total = len(X)
        for idx, text in enumerate(X):
            words = set(text.lower().split())
            if not words:
                feats.append([0, 0, 0, 0, 0])
                continue
            
            has_modal = 1 if not words.isdisjoint(modals) else 0
            has_time = 1 if not words.isdisjoint(time_words) else 0
            has_action = 1 if not words.isdisjoint(actions) else 0
            # Normalize Length (assuming max 100 words reasonable cap)
            norm_length = min(len(words) / 50.0, 1.0)
            # Normalize Position (0.0 = start, 1.0 = end)
            norm_pos = idx / (total if total > 1 else 1)
            
            feats.append([has_modal, has_time, has_action, norm_length, norm_pos])
        return np.array(feats)

class SemanticRanker:
    """Uses TF-IDF + PageRank (TextRank) to find the most important sentences."""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.enabled = True
        logger.info("✅ SemanticRanker Enabled (TextRank)")

    def rank_sentences(self, sentences):
        """Return a dictionary of {sentence: score}."""
        if not sentences: return {}
        if len(sentences) < 3: # Too few to rank meaningfully
            return {s: 1.0 for s in sentences}
            
        try:
            # TF-IDF Matrix (sentences x terms)
            tfidf_matrix = self.vectorizer.fit_transform(sentences)
            # Similarity Matrix (sentences x sentences)
            sim_matrix = (tfidf_matrix * tfidf_matrix.T).toarray()
            
            # PageRank
            nx_graph = nx.from_numpy_array(sim_matrix)
            scores = nx.pagerank(nx_graph)
            
            # Map index back to sentence
            ranked = {sentences[i]: scores[i] for i in range(len(sentences))}
            return ranked
        except Exception as e:
            logger.warning(f"Ranking failed: {e}. Returning equal weights.")
            return {s: 1.0 for s in sentences}

class HybridExtractor:
    def __init__(self):
        self.nlp = None
        self.enabled = False
        try:
            import spacy
            # Load small model for efficiency on M4
            self.nlp = spacy.load("en_core_web_sm")
            self.enabled = True
            logger.info("✅ HybridExtractor (spaCy) Enabled")
        except Exception as e:
            logger.warning(f"❌ spaCy not found or model missing: {e}")
            
    def extract_entities(self, text):
        """Rule-based entity extraction to ground the LLM."""
        if not self.enabled: return ""
        
        doc = self.nlp(text)
        entities = []
        allowed = {'DATE', 'TIME', 'PERSON', 'ORG', 'GPE', 'MONEY'}
        
        for ent in doc.ents:
            if ent.label_ in allowed:
                entities.append(f"{ent.label_}: {ent.text}")
                
        # Deduplicate
        entities = list(set(entities))
        if not entities: return "No specific entities detected."
        return " | ".join(entities[:15]) # Limit context size

# --- NEW: Local Abstractive Summarizer (M4 Optimization) ---
class AbstractiveSummarizer:
    def __init__(self, model_name="mlx-community/Llama-3.2-1B-Instruct-4bit"):
        self.enabled = False
        try:
            import mlx_lm
            from mlx_lm import load, generate
            self.load_fn = load
            self.generate_fn = generate
            self.model_name = model_name
            self.model = None
            self.tokenizer = None
            self.enabled = True
            logger.info(f"✅ Abstractive Summarizer Enabled (Model: {model_name})")
        except ImportError:
            logger.warning("❌ mlx-lm not installed. Abstractive summarization disabled.")
        except Exception as e:
            logger.warning(f"❌ Failed to initialize MLX: {e}")

    def load_model(self):
        if not self.enabled or self.model: return
        try:
            import time
            logger.info("Loading Local LLM (this might take a few seconds)...")
            start = time.time()
            self.model, self.tokenizer = self.load_fn(self.model_name)
            logger.info(f"✅ LLM Loaded in {time.time() - start:.2f}s")
        except Exception as e:
            logger.error(f"Failed to load LLM: {e}")
            self.enabled = False

    def rewrite_section(self, text_points, speaker_name=None):
        if not self.enabled: return None
        self.load_model()
        if not self.model: return None
        
        context = "meeting notes"
        if speaker_name: context = f"statements by {speaker_name}"
        
        # Llama-3 Prompt Format - Refined for Compression & Synthesis
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert meeting secretary. Your goal is to SYNTHESIZE and COMPRESS the following disjointed {context} into a single, high-impact, professional paragraph. 
- Output ONLY the paragraph. 
- Do NOT include any intro like "Here is..." or "In summary...".
- Do NOT repeat the input verbatim.
- Summarize the core intent, decisions, and outcomes.
- Keep it under 60 words.
- Maintain absolute accuracy.
<|eot_id|><|start_header_id|>user<|end_header_id|>
{text_points}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        try:
            response = self.generate_fn(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=250, 
                verbose=False
            )
            # Clean up LLM preamble/postamble
            result = response.strip().replace('"', '')
            
            # Remove common LLM intro phrases
            preambles = [
                "Here is a synthesized and compressed paragraph summarizing the decisions and outcomes:",
                "Here is a synthesized and compressed paragraph summarizing the key points:",
                "Here is a synthesized and compressed paragraph summarizing the discussion:",
                "Here is a synthesized and compressed paragraph:",
                "Here is a synthesized version:",
                "Here's a synthesized paragraph:",
                "Here is a rewritten version of the statement in a single concise, professional paragraph:",
                "Here is a rewritten version of the statements in a single concise, professional paragraph:",
                "Here is the rewritten version:",
                "Here is the rewritten statement:",
                "Here's a rewritten version:",
            ]
            for pre in preambles:
                if result.startswith(pre):
                    result = result[len(pre):].strip()
                if result.lower().startswith(pre.lower()):
                    result = result[len(pre):].strip()
            
            # --- PHASE 20: Regex Final Preamble Scrub ---
            # Remove patterns like "Here is a summary: " or "Summary: "
            result = re.sub(r'^(Here is|This is|Summmary:).*?:\s*', '', result, flags=re.IGNORECASE)
            
            # Remove trailing notes like "Please let me know..."
            if "Please let me know" in result:
                result = result.split("Please let me know")[0].strip()
            if "Note:" in result:
                result = result.split("Note:")[0].strip()
            
            return result
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return None

            logger.error(f"Structured extraction failed: {e}")
            return None

    def generate_hierarchical_summary(self, text, ner_context=""):
        """
        Generate a multi-level summary using 3 discrete LLM passes for maximum distinctness.
        """
        if not self.enabled: return None
        self.load_model()
        if not self.model: return None

        results = ["### Hierarchical Summary"]
        
        # PASS 1: Detailed Bullets (LVL 1)
        p1 = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Extract 8-10 detailed bullet points from the transcript. Focus on names, dates, and technical decisions.
<|eot_id|><|start_header_id|>user<|end_header_id|>
{text[:4000]}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
#### LEVEL 1 - DETAILED BULLETS
- """
        
        # PASS 2: Paragraph Summary (LVL 2)
        p2 = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Summarize the transcript into 3 formal paragraphs. Focus on the narrative flow.
<|eot_id|><|start_header_id|>user<|end_header_id|>
{text[:4000]}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
#### LEVEL 2 - PARAGRAPH SUMMARY
"""

        # PASS 3: Executive Summary (LVL 3)
        p3 = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Provide a high-level overview in exactly 3 professional sentences.
<|eot_id|><|start_header_id|>user<|end_header_id|>
{text[:4000]}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
#### LEVEL 3 - EXECUTIVE SUMMARY
"""

        try:
            r1 = self.generate_fn(self.model, self.tokenizer, prompt=p1, max_tokens=800, verbose=False)
            results.append(f"#### LEVEL 1 - DETAILED BULLETS\n- {r1.strip()}")
            
            r2 = self.generate_fn(self.model, self.tokenizer, prompt=p2, max_tokens=600, verbose=False)
            results.append(f"#### LEVEL 2 - PARAGRAPH SUMMARY\n{r2.strip()}")
            
            r3 = self.generate_fn(self.model, self.tokenizer, prompt=p3, max_tokens=300, verbose=False)
            results.append(f"#### LEVEL 3 - EXECUTIVE SUMMARY\n{r3.strip()}")
            
            return "\n\n".join(results)
        except Exception as e:
            logger.error(f"Hierarchical generation failed: {e}")
            return None

    def extract_structured_data(self, text, ner_context=""):
        """Extract key project details using a zero-shot prompt with NER grounding."""
        if not self.enabled: return None
        self.load_model()
        if not self.model: return None

        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Extract key project details from the transcript.

Fields:
- PROJECT NAME: [Name]
- DEADLINE: [Date]
- TECHNOLOGIES: [List]
- TEAM MEMBERS: [Names]
- METRICS: [Numbers/KPIs]
- BLOCKERS: [Current issues]
- NEXT STEPS: [Immediate tasks]

Rules:
1. Output ONLY the fields above.
2. DO NOT include any introductory text, conversational filler, or multiple versions.
3. If a field is unknown, write "None mentioned".
4. Ground your answer in the NER Context provided.

NER Context:
{ner_context}

<|eot_id|><|start_header_id|>user<|end_header_id|>
Transcript text:
{text[:4000]}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
- PROJECT NAME:"""
        try:
            response = self.generate_fn(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=300,
                verbose=False
            )
            # Basic cleanup
            result = response.strip()
            # Remove any pre-amble if present (though prompt should be robust)
            if "Here is" in result:
                result = result.split("Here is")[0].strip()
            return result
        except Exception as e:
            logger.error(f"Structured extraction failed: {e}")
            return None

    def rewrite_for_clarity(self, text):
        """
        Rewrite vague or filler-heavy sentences into professional business language.
        """
        if not self.enabled: return text
        self.load_model()
        if not self.model: return text
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Rewrite the following sentences to remove filler words and vague language by preserving or enhancing the original meaning.
Patterns to fix:
- 'very, very X' -> 'significantly X'
- 'some kind of X' -> specify X or remove 'some kind of'
- 'this this is' -> 'this is'
- 'and also' -> 'Additionally,'
- 'mainly' -> remove or clarify

Rules:
1. Output ONLY the improved sentence.
2. Do NOT provide explanations or notes.
3. Do NOT include "Here is..." or "Improved:".

Original: 'This is very, very important and kind of crucial for some kind of major information'
Improved: This is critical for extracting key project information

Original: 'We are doing some work for making this model very, very better'
Improved: We are optimizing the model for improved performance

<|eot_id|><|start_header_id|>user<|end_header_id|>
Original: '{text}'
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
Improved:"""
        try:
            response = self.generate_fn(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=100, 
                verbose=False
            )
            result = response.strip().replace("'", "")
            return result
        except Exception as e:
            logger.warning(f"Clarity rewrite failed: {e}")
            return text

    def extract_action_items(self, text):
        """
        Extract structured action items with WHO/WHAT/WHEN/WHY fields.
        """
        if not self.enabled: return None
        self.load_model()
        if not self.model: return None

        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Identify and structure action items from the meeting transcript. An action item contains:
- WHO: Person/team responsible (if mentioned)
- WHAT: Specific task to complete
- WHEN: Deadline or timeframe
- WHY: Purpose or dependency (optional)

Rules:
1. Output ONLY the structured action items.
2. Use the exact format shown below.
3. If a field is not mentioned, write "Not specified".
4. Extract up to 5 action items maximum.

Example Input: 'We have to show the project tomorrow and are doing pipeline connection'
Example Output:
ACTION 1:
- WHAT: Complete pipeline connection
- WHEN: Tomorrow
- WHY: Required for project demonstration
- WHO: Not specified

<|eot_id|><|start_header_id|>user<|end_header_id|>
{text[:4000]}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        try:
            response = self.generate_fn(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=500, 
                verbose=False
            )
            return response.strip()
        except Exception as e:
            logger.error(f"Action item extraction failed: {e}")
            return None

    def detect_contradictions(self, sentences):
        """
        Detect contradictions between key meeting statements using NLI-style prompt.
        """
        if not self.enabled or len(sentences) < 2: return None
        self.load_model()
        if not self.model: return None

        # Format sentences for comparison
        text_block = "\n".join([f"{i+1}. {s}" for i, s in enumerate(sentences[:10])])

        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert at detecting contradictions in meeting transcripts.

Analyze the following statements and identify any contradictions:
- Opposing statements (X is true vs X is false)
- Temporal inconsistencies (deadline is tomorrow vs adding features later)
- Scope confusion (offline model vs online model)

Rules:
1. If NO contradictions are found, output: "No contradictions detected."
2. If contradictions ARE found, use this exact format:

CONTRADICTION 1:
- Statement A: [quote]
- Statement B: [quote]
- Resolution: [suggested clarification]

Example:
CONTRADICTION 1:
- Statement A: 'deadline is tomorrow'
- Statement B: 'in the future, we are adding some features'
- Resolution: Distinguish between immediate deliverable vs. future enhancements

<|eot_id|><|start_header_id|>user<|end_header_id|>
{text_block}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        try:
            response = self.generate_fn(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=400, 
                verbose=False
            )
            result = response.strip()
            # Check if no contradictions
            if "no contradiction" in result.lower():
                return None
            return result
        except Exception as e:
            logger.error(f"Contradiction detection failed: {e}")
            return None

    def classify_meeting_structure(self, sentences):
        """
        Classify meeting sentences into standard categories using zero-shot prompt.
        Categories: PROJECT_OVERVIEW, CURRENT_PROGRESS, TECHNICAL_DETAILS, 
                    BLOCKERS, DECISIONS, ACTION_ITEMS, FUTURE_PLANS
        """
        if not self.enabled or not sentences: return None
        self.load_model()
        if not self.model: return None

        # Format sentences
        text_block = "\n".join([f"{i+1}. {s}" for i, s in enumerate(sentences[:15])])

        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Classify each meeting segment into categories:

Categories:
1. PROJECT_OVERVIEW - what the project is, its purpose
2. CURRENT_PROGRESS - what's been completed or is in progress
3. TECHNICAL_DETAILS - technologies, architectures, methods used
4. BLOCKERS - problems preventing progress
5. DECISIONS - conclusions or choices made
6. ACTION_ITEMS - specific tasks to be done
7. FUTURE_PLANS - roadmap, upcoming features

Rules:
1. Output ONLY the classification results.
2. Use this exact format for each sentence:
[N] CATEGORY1, CATEGORY2: "quote"
3. A sentence can belong to multiple categories.

Example:
[1] PROJECT_OVERVIEW, TECHNICAL_DETAILS: "We are using the NLP model to complete our project"
[2] BLOCKERS: "There are ML logics not working correctly"
[3] ACTION_ITEMS: "We have to show the project tomorrow"

<|eot_id|><|start_header_id|>user<|end_header_id|>
{text_block}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        try:
            response = self.generate_fn(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=600, 
                verbose=False
            )
            return response.strip()
        except Exception as e:
            logger.error(f"Meeting structure classification failed: {e}")
            return None

    def enhance_clarity(self, text, context=""):
        """
        Post-process text to improve professionalism, convert to active voice,
        and replace vague pronouns using context.
        """
        if not self.enabled or not text: return text
        self.load_model()
        if not self.model: return text
        
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Improve the clarity and professionalism of the following meeting summary text.

Rules:
1. Replace vague pronouns ('this', 'it', 'that') with specific nouns from the context.
2. Convert passive voice to active voice.
3. Ensure professional business language.
4. Add specificity using the provided context.
5. Do NOT change the core facts or intent.
6. Output ONLY the improved text. DO NOT add any explanations, headers, or breakdowns of what you changed. Your entire response should be the polished summary content ONLY.

Context:
{context[:1000]}

Original: 'NLP model is working under some ML logics'
Improved: 'The NLP model utilizes specialized ML algorithms for text synthesis and analysis.'

Original: 'This is very important project for us'
Improved: 'This project is critical for ensuring a successful product launch and meeting client expectations.'

<|eot_id|><|start_header_id|>user<|end_header_id|>
Original Content:
{text}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
Improved:"""
        try:
            response = self.generate_fn(
                self.model, 
                self.tokenizer, 
                prompt=prompt, 
                max_tokens=600, 
                verbose=False
            )
            return response.strip()
        except Exception as e:
            logger.error(f"Clarity enhancement failed: {e}")
            return text

    def post_process_summary(self, summary_text):
        """
        Deduplicate at section and paragraph level.
        """
        if not summary_text: return summary_text
        
        # 1. Section Level Deduplication
        sections = re.split(r'(?=\n### )', summary_text)
        seen_section_titles = set()
        clean_sections = []
        
        for sec in sections:
            if not sec.strip(): continue
            title_match = re.search(r'### (.*?)\n', sec)
            title = title_match.group(1).lower().strip() if title_match else "generic"
            
            if title in seen_section_titles and title != "generic":
                continue
            
            # 2. Paragraph/Block Deduplication within section
            paragraphs = sec.split('\n\n')
            seen_para = set()
            clean_para = []
            for p in paragraphs:
                p_norm = re.sub(r'\W+', '', p.lower())
                if not p_norm or p_norm not in seen_para:
                    clean_para.append(p)
                    if p_norm: seen_para.add(p_norm)
            
            clean_sections.append('\n\n'.join(clean_para))
            if title != "generic": seen_section_titles.add(title)

        result = "\n".join(clean_sections)
        
        # 3. Final cleanup of common LLM artifacts
        result = re.sub(r'\n{3,}', '\n\n', result)
        # Fix truncated contradictions or other last-char messes
        if result.endswith(':'): result = result[:-1]
        return result.strip()

class ContextAwareCleaner:
    def __init__(self, summarizer_ref):
        self.summarizer = summarizer_ref
        
    def clean_text(self, text):
        """
        Apply Regex cleaning first, then use LLM for vague sentences if needed.
        """
        # 1. Regex Cleaning (Fast)
        # Fix specific repetition patterns
        text = re.sub(r'\b(very,?\s*very)\b', 'significantly', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(this\s+this)\b', 'this', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(kind\s+of)\b', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(and\s+also)\b', 'Additionally,', text, flags=re.IGNORECASE)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # 2. Heuristic: If text is still vague/weak, use LLM
        # "Some kind of", "Sort of", "Maybe"
        weak_indicators = ["some work", "better", "stuff", "things"]
        if any(w in text.lower() for w in weak_indicators):
            # Use LLM to polish
            return self.summarizer.rewrite_for_clarity(text)
            
        return text

from model_registry import ModelRegistry

class ContinualTrainer:
    def __init__(self, models_dir=None):
        # models_dir argument is now DEPRECATED but kept for signature compatibility if needed
        self.registry = ModelRegistry()
        self.history_file = "models/history.json"
        self._load_models()
        self._load_history()

    def _load_models(self):
        model_path = self.registry.get_latest_model_path()
        if not model_path:
            logger.error("No models found in registry! Please run migration or training.")
            sys.exit(1)
            
        logger.info(f"Loading models from {model_path}...")
        try:
            self.quality_model = joblib.load(f"{model_path}/quality_model.pkl")
            self.speaker_model = joblib.load(f"{model_path}/speaker_model.pkl")
            self.ranker_model = joblib.load(f"{model_path}/ranker_model.pkl")
            # Load Conclusion Model (New in Phase 4)
            conc_path = f"{model_path}/conclusion_model.pkl"
            if os.path.exists(conc_path):
                self.conclusion_model = joblib.load(conc_path)
            else:
                logger.warning("Conclusion Model not found. Will skip conclusion generation.")
                self.conclusion_model = None
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            sys.exit(1)

        # Load Decision Model (New in Phase 18)
        dec_path = f"{model_path}/decision_model.pkl"
        if os.path.exists(dec_path):
            self.decision_features, self.decision_clf = joblib.load(dec_path)
        else:
            logger.info("Initializing New Decision Model (SGD)...")
            # FeatureUnion: Hashing + Custom DecisionFeatures
            self.decision_features = FeatureUnion([
                ("hashing", HashingVectorizer(n_features=2**14, stop_words='english')),
                ("custom", DecisionFeatures())
            ])
            self.decision_clf = SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4, random_state=42)
            
        # Role Learner (New in Phase 21)
        # We use a global file for roles to persist across versions
        self.role_learner = SpeakerRoleLearner()
        
        # Keyword Learner (New in Phase 23)
        self.keyword_learner = KeywordLearner()  # Phase 2
        self.ranker = SemanticRanker()           # Phase 18
        self.abstractive = AbstractiveSummarizer() # Phase 18
        self.hybrid_ner = HybridExtractor()      # Phase 22
        self.cleaner = ContextAwareCleaner(self.abstractive) # Phase 24
        
        # Load registry
        # self.registry.load_registry() -> Removing invalid call

    def _load_history(self):
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r') as f:
                self.history = json.load(f)
        else:
            self.history = []

    def _extract_conclusion_heuristic(self, text):
        # Heuristic: Keywords indicating conclusion/status/action
        keywords = [
            "deadline", "schedule", "will", "going to", "completed", "finish",
            "done", "agreed", "action", "next step", "plan", "summary",
            "outcome", "result", "status", "integration", "deployed"
        ]
        text_lower = text.lower()
        if any(k in text_lower for k in keywords):
            return 1
        return 0

    def _extract_decision_heuristic(self, text):
        # Strict Heuristic for Decision (1) vs Discussion (0)
        # MUST have Modal OR Action Verb
        # AND NOT be a question
        text_lower = text.lower()
        if "?" in text: 
            return 0
            
        modals = ["will", "must", "shall", "should", "going to", "need to"]
        actions = ["decided", "agreed", "approved", "deadline", "scheduled", "action item"]
        
        has_modal = any(m in text_lower for m in modals)
        has_action = any(a in text_lower for a in actions)
        
        if has_modal or has_action:
            return 1
        return 0

        if has_modal or has_action:
            return 1
        return 0

    def _extract_deadline(self, text):
        # Extract deadline using Regex
        text_lower = text.lower()
        
        # 1. Day of week
        days = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
        match = re.search(r"\b(by|on|before|for) " + days, text_lower)
        if match: return match.group(0).strip()
        
        # 2. Today/Tomorrow
        if "today" in text_lower: return "today"
        if "tomorrow" in text_lower: return "tomorrow"
        if "eod" in text_lower: return "EOD"
        
        # 2b. Time of Day
        times_of_day = r"(morning|afternoon|evening|tonight)"
        match = re.search(r"\b(this|in the|by) " + times_of_day, text_lower)
        if match: return match.group(0).strip()
        
        # 3. Specific Date (Jan 1st)
        months = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
        match = re.search(months + r"\s+\d{1,2}(st|nd|rd|th)?", text_lower)
        if match: return match.group(0).title()
        
        # 4. Times
        match = re.search(r"\d{1,2}(:\d{2})?\s*(am|pm)", text_lower)
        if match: return match.group(0)

        return None
    
    def _highlight_keywords(self, text):
        """Highlight technical terms, tools, and deadlines with markdown bold."""
        # Get combined base + learned keywords
        keywords = self.keyword_learner.get_all_keywords()
        pattern = r'\b(' + '|'.join(re.escape(kw) for kw in keywords) + r')\b'
        return re.sub(pattern, lambda m: f"**{m.group(0)}**", text, flags=re.IGNORECASE)

    def process_upload(self, file_path):
        logger.info(f"--- PROCESSING UPLOAD: {os.path.basename(file_path)} ---")
        
        # 1. Ingest (Steps 1-6)
        # We reuse logic. For brevity in this script, we inline the critical parts or use existing modules.
        # Ideally we'd import `run_full_pipeline` logic but apply it to just one file and return atomic.
        
        atomic_df = self._ingest_file(file_path)
        if atomic_df.empty:
            logger.warning("No valid data extracted. Skipping update.")
            return

        # 2. Hard Filter (Step 5)
        filtered_df = self._hard_filter(atomic_df)
        if filtered_df.empty:
            logger.warning("All data dropped by hard filters. Skipping update.")
            return

        # 3. Weak Label (Step 6 + Conclusion)
        labeled_df = self._weak_label(filtered_df)
        # Add Conclusion Weak Label
        labeled_df['conclusion_label'] = labeled_df['text'].apply(self._extract_conclusion_heuristic)
        
        # Train Decision Model (Phase 18)
        # Apply Heuristic
        dec_labels = labeled_df['text'].apply(self._extract_decision_heuristic)
        
        # Log Stats
        n_pos = sum(dec_labels)
        logger.info(f"Decision Labels: {n_pos} Positive / {len(dec_labels)} Total")

        # Manual Transform + Fit
        X_dec = self.decision_features.transform(labeled_df['text'])
        self.decision_clf.partial_fit(X_dec, dec_labels, classes=np.array([0, 1]))
        # 4. Gate 1: Check Unknown Speakers (Relaxed/Flexible Mode)
        # Strategy: Warn but PROCEED.
        known_classes = set(self.speaker_model.named_steps['clf'].classes_)
        # Note: We normalized to title case in _ingest_file
        new_classes = set(labeled_df['speaker'].unique())
        
        unknowns = [c for c in new_classes if c not in known_classes and c != "Unknown"]
        if unknowns:
             logger.warning(f"⚠️ Gate 1 Warning: Unknown speakers detected: {unknowns}. Proceeding in Flexible Mode (Skipping Speaker Model update for these).")
             # Do NOT return. Proceed.

        # 5. Incremental Training
        logger.info("Training on new data...")
        
        # Clone models? Or update in memory and revert if fail?
        # Better: Save 'pre_update' checkpoint.
        self._checkpoint_models("models/temp_backup")
        
        try:
            # Quality Update
            X_q = labeled_df['text']
            y_q = labeled_df['quality_label'].values # Use numpy array
            
            q_clf = self.quality_model.named_steps['clf']
            logger.info(f"Quality Classes: {q_clf.classes_} (Type: {type(q_clf.classes_[0])})")
            logger.info(f"Y New: {np.unique(y_q)} (Type: {type(y_q[0])})")
            
            # WORKAROUND: class_weight='balanced' fails in partial_fit if classes are missing in batch.
            # We disable it for incremental updates (assuming weights are already stable-ish).
            old_cw_q = q_clf.class_weight
            q_clf.class_weight = None # Disable auto-balancing
            try:
                q_clf.partial_fit(self.quality_model.named_steps['features'].transform(X_q), y_q, classes=q_clf.classes_)
            finally:
                q_clf.class_weight = old_cw_q
            
            # Speaker Update
            # FLEXIBLE FIX: Only train on KNOWN speakers.
            # Convert known_classes to list for pandas isin
            valid_speakers = list(known_classes)
            spk_df = labeled_df[labeled_df['speaker'].isin(valid_speakers)]
            
            if not spk_df.empty:
                X_s = spk_df['text']
                y_s = spk_df['speaker'].values # Use numpy array
                
                # Debug Logging
                logger.info(f"Updating Speaker Model with: {np.unique(y_s)}")
                
                # Transform text
                feats_s = self.speaker_model.named_steps['tfidf'].transform(X_s)
                
                # Explicitly pass classes to avoid alignment issues
                clf = self.speaker_model.named_steps['clf']
                old_cw_s = clf.class_weight
                clf.class_weight = None
                try:
                    clf.partial_fit(feats_s, y_s, classes=clf.classes_)
                finally:
                    clf.class_weight = old_cw_s
            else:
                 logger.info("Skipping Speaker Model update (No known speakers in batch).")
            
            # Ranker Update
            # Regressor doesn't have class_weight
            X_r = labeled_df['text']
            # Heuristic Importance: High if conclusion-worthy
            # Map conclusion label to higher importance target?
            # Or keep standard importance. Let's boost importance for conclusion sentences.
            # If conclusion_label=1, target is 1.0 (or boosted) ?
            # User said "Generate Importance Scores".
            # Currently it is 0.5 flat in _weak_label unless modified.
            # Let's use conclusion label to boost importance for training ranker too.
            labeled_df['importance_score'] = np.where(labeled_df['conclusion_label']==1, 0.9, 0.5)
            
            y_r = labeled_df['importance_score'].values
            feats_r = self.ranker_model.named_steps['features'].transform(X_r)
            self.ranker_model.named_steps['reg'].partial_fit(feats_r, y_r)

            # Conclusion Model Update
            if self.conclusion_model:
                X_c = labeled_df['text']
                y_c = labeled_df['conclusion_label'].values
                c_clf = self.conclusion_model.named_steps['clf']
                # Workaround for balanced
                old_cw_c = c_clf.class_weight
                c_clf.class_weight = None
                try:
                    c_clf.partial_fit(self.conclusion_model.named_steps['tfidf'].transform(X_c), y_c, classes=c_clf.classes_)
                finally:
                    c_clf.class_weight = old_cw_c
            
        except Exception as e:
            logger.error(f"Training Failed: {e}")
            logger.error(traceback.format_exc())
            self._restore_backup()
            return

        # 6. Gate 2: Metrics Check
        # Run eval on THIS batch (Self-Consistency) or holdout?
        # User implies validation on the upload itself.
        # We check noise removal rate.
        
        total = len(labeled_df)
        dropped = len(labeled_df[labeled_df['quality_label'] == 0])
        noise_rate = dropped / total if total > 0 else 0
        
        # Avg Historical Noise Rate
        hist_rates = [h['noise_rate'] for h in self.history[-5:]] # Moving avg
        avg_rate = sum(hist_rates)/len(hist_rates) if hist_rates else 0.5
        
        logger.info(f"Current Noise Rate: {noise_rate:.2f} (Avg: {avg_rate:.2f})")
        
        # Rule: "Reject if Noise removal rate drops" (meaning we are letting garbage in?)
        # Or "Removal rate drops" means we are keeping MORE?
        # If noise rate drops significantly (e.g. 0.7 -> 0.1), we might be failing to catch noise.
        # Let's say if it drops by > 20% absolute?
        if hist_rates and noise_rate < (avg_rate - 0.2):
             logger.error(f"⛔ GATE 2 REJECT: Suspicious drop in noise detection.")
             self._restore_backup()
             return

        # 7. Commit / Versioning
        next_ver = len(self.history) + 2 # v1.0.0 was 1?
        # Let's assume semver logic v1.0.{N}
        ver_tag = f"v1.0.{next_ver}"
        logger.info(f"✅ GATES PASSED. Committing {ver_tag}...")
        
        new_dir = f"models/{ver_tag}"
        os.makedirs(new_dir, exist_ok=True)
        joblib.dump(self.quality_model, f"{new_dir}/quality_model.pkl")
        joblib.dump(self.speaker_model, f"{new_dir}/speaker_model.pkl")
        joblib.dump(self.ranker_model, f"{new_dir}/ranker_model.pkl")
        if self.conclusion_model:
            joblib.dump(self.conclusion_model, f"{new_dir}/conclusion_model.pkl")
            
        # Save Role Learner (Global)
        self.role_learner.save()
        
        # Save Keyword Learner (Global)
        self.keyword_learner.save()
        
        # Update Current
        self._checkpoint_models("models/current")
        
        # Log History
        self.history.append({
            'timestamp': datetime.now().isoformat(),
            'version': ver_tag,
            'file': os.path.basename(file_path),
            'noise_rate': noise_rate,
            'sentences': total
        })
        with open(self.history_file, 'w') as f:
            json.dump(self.history, f)
            
        # 8. Summarize
        self._generate_summary(labeled_df, file_path, ver_tag)

    # --- Helpers ---
    def _ingest_file(self, path):
        raw = load_and_sort(path) # Returns list of (id, time, text)
        
        rows = []
        curr_speaker = "Unknown"
        
        # Regex to find speaker CHANGE inside the text.
        # 1. "Name:" (Standard, e.g. "Postdoc B:", "Unknown Speaker:")
        # 2. "NAME NAME" (All Caps, no colon, e.g. "HARSHITA TRIPATHI")
        # We assume names have at least 2 letters.
        
        # Regex to find speaker CHANGE inside the text.
        # 1. "Name:" (Standard, e.g. "Postdoc B:", "Unknown Speaker:")
        # 2. "Unknown Speaker: name name" -> Extract "name name"
        # 3. "NAME NAME" (All Caps, e.g. "HARSHITA TRIPATHI") - Exclude common technical acronyms or short words.
        
        # Helper to detect valid ALL CAPS names (avoid "DOT TXT", "AES CBC")
        ignore_caps = {"DOT TXT", "AES CBC", "PK C7", "JSON", "API"} 

        # Regex to find speaker CHANGE inside the text.
        # 1. "Unknown Speaker: name name" -> Lookahead for Capital Letter (Start of speech)
        # 2. "Name:" (Standard)
        # 3. "NAME NAME" (All Caps)
        # 4. "Name Name" (Title Case) -> Strict: must be followed by Capital.
        #    Risk: "The Project". Heuristic: reject "The X", "This X".
        
        speaker_split_pattern = re.compile(
            r'(?:^|\s+)(?:'
            r'(Unknown Speaker:\s*[a-zA-Z ]+?(?=\s+[A-Z]))|'    # G1: Unknown Speaker + Name (Lazy)
            r'([A-Z][A-Za-z0-9.]*(?:\s+[A-Z][A-Za-z0-9.]*)*:)|'  # G2: Colon format
            r'([A-Z]{2,}(?:\s+[A-Z]{2,})+)|'                      # G3: All Caps format
            r'([A-Z][a-z]+\s+[A-Z][a-z]+(?=\s+[A-Z]))'           # G4: Title Case Name + Lookahead
            r')(?:\s+|$)'
        )
        
        # Blacklist for G4 (Title Case false positives)
        ignore_title = {"The Project", "This Extension", "My Work", "It Is", "So I", "In The", "On Monday", "Room Extension"}

        for _, _, explicit_speaker, text in raw:
            text = text.strip()
            if not text: continue

            # Priority 1: Trusted Explicit Speaker (JSON)
            if explicit_speaker and explicit_speaker != "Unknown":
                curr_speaker = explicit_speaker
                self.role_learner.update(curr_speaker, text) # Train Role
                self.keyword_learner.extract_and_learn(text) # Learn Keywords
                rows.append({'speaker': curr_speaker, 'text': text})
                continue
            
            # Clean "You but," noise
            text = text.replace("You but,", "")
            
            # --- PHASE 24: Intelligent Filler Removal ---
            text = self.cleaner.clean_text(text)
            
            parts = speaker_split_pattern.split(text)
            
            # parts[0] is text before first speaker
            if parts[0].strip():
                sents = re.split(r'(?<=[.?!])\s+', parts[0])
                for s in sents:
                    if len(s.split()) >= 3:
                        # Append to current speaker
                        rows.append({'speaker': curr_speaker.title().strip(':'), 'text': s})
            
            # Step is 5 (Text, G1, G2, G3, G4, Text...)
            i = 1
            while i < len(parts):
                spk_unknown = parts[i]
                spk_colon = parts[i+1]
                spk_caps = parts[i+2]
                spk_title = parts[i+3]
                content = parts[i+4] if (i+4) < len(parts) else ""
                
                new_spk = None
                
                if spk_unknown:
                    # "Unknown Speaker: kasak rathi" -> "kasak rathi"
                    new_spk = spk_unknown.replace("Unknown Speaker:", "").strip()
                elif spk_colon:
                    new_spk = spk_colon.strip().strip(':')
                elif spk_caps:
                    cand = spk_caps.strip()
                    if cand not in ignore_caps and len(cand) > 3:
                         new_spk = cand
                elif spk_title:
                    cand = spk_title.strip()
                    if cand not in ignore_title:
                        new_spk = cand
                
                if new_spk:
                    # Final cleanup
                    curr_speaker = new_spk.title()
                
                if content.strip():
                     sents = re.split(r'(?<=[.?!])\s+', content)
                     for s in sents:
                        if len(s.split()) >= 3:
                             rows.append({'speaker': curr_speaker.strip(':'), 'text': s})
                
                i += 5
                
        df_rows = pd.DataFrame(rows)
        if not df_rows.empty:
            logger.info(f"Ingested {len(df_rows)} sentences.")
            logger.info(f"Unique Speakers: {df_rows['speaker'].unique()}")
        return df_rows

    def _hard_filter(self, df):
        # Drop ? and short
        df = df[~df['text'].str.endswith('?')]
        df = df[df['text'].str.split().str.len() >= 8]
        return df

    def _weak_label(self, df):
        # Apply labels
        df['quality_label'] = 1 # Survivors
        df['importance_score'] = 0.5 # Default
        return df

    def _checkpoint_models(self, dest=None):
        # dest arg is deprecated/ignored
        models_to_save = {
            "quality_model.pkl": self.quality_model,
            "speaker_model.pkl": self.speaker_model,
            "ranker_model.pkl": self.ranker_model,
            "decision_model.pkl": (self.decision_features, self.decision_clf)
        }
        if self.conclusion_model:
            models_to_save["conclusion_model.pkl"] = self.conclusion_model
            
        new_v = self.registry.register_new_version(models_to_save)
        logger.info(f"Checkpointed models to version {new_v}")

    def _restore_backup(self):
        logger.info("Restoring backup...")
        self._load_models() # Reload from disk (which wasn't overwritten yet? Wait.
        # If I modified self.quality_model in memory, I need to reload from 'current' (which hasn't changed on disk)
        self._load_models()

    def _generate_summary(self, df, input_file, version):
        # We process 'df' which is strictly the new file's content
        # Note: In real production we might summarize the Cumulative state.
        # But 'The model must improve... NO full retrain' implies we might summarize the *upload*?
        # Or summarize the meeting represented by the upload?
        # Assuming the upload IS the meeting (or chunk).
        
        out_file = f"summary_{version}_{os.path.basename(input_file).replace('.json', '.md')}"
        logger.info(f"Generating Summary: {out_file}")
        
        # 1. Filter High Quality
        # We can use the MODEL prediction instead of label for inference strictness
        q_preds = self.quality_model.predict(df['text'])
        df = df[q_preds == 1].copy()
        
        if df.empty:
            with open(out_file, 'w') as f: f.write("# No Content\n")
            return

        # 2. Add Importance (Ranker) & Conclusion Score
        df['score'] = self.ranker_model.predict(df['text'])
        
        # Phase 18: Decision Classification Logging (Internal)
        X_pred = self.decision_features.transform(df['text'])
        dec_preds = self.decision_clf.predict(X_pred)
        dec_probs = self.decision_clf.predict_proba(X_pred)
        
        # Log classification results for verification
        for i in range(len(df)):
            row = df.iloc[i]
            is_decision = dec_preds[i]
            tag = "[DECISION]" if is_decision == 1 else "[DISCUSSION]"
            conf = max(dec_probs[i])
            logger.info(f"Classified: '{row['text'][:40]}...' -> {tag} ({conf:.2f})")

        conc_probs = [0]*len(df)
        if self.conclusion_model:
             conc_probs = self.conclusion_model.predict_proba(df['text'])[:, 1]
        df['conc_score'] = conc_probs

        # 3. Global Executive Summary (Phase 20)
        lines = ["# Meeting Minutes\n"]
        
        # --- NEW: Structured Key Details (Phase 21) ---
        logger.info("Extracting Structured Key Details...")
        # Use top sentences or full text if small enough. For speed, use top importance sentences.
        # But for 'Team Members' we probably need more context. Let's try combining top 15 sentences.
        extract_source = df.sort_values('importance_score', ascending=False).head(20)
        extract_text = "\n".join([f"- {t}" for t in extract_source['text']])
        
        # Phase 22: Run spaCy NER first
        ner_context = self.hybrid_ner.extract_entities(extract_text)
        logger.info(f"NER Context: {ner_context}")
        
        key_details = self.abstractive.extract_structured_data(extract_text, ner_context=ner_context)
        if key_details:
             lines.append("### Key Details")
             lines.append(key_details)
             lines.append("")
        
        # --- NEW: Hierarchical Summarization (Phase 23) ---
        # This replaces the old "Global Executive Summary" and potentially speaker-wise
        # logic, but let's keep Key Details separate as it's specific data points.
        logger.info("Generating Hierarchical Summary (L1-L3)...")
        
        # We need a robust amount of text for this. Top 30 sentences?
        hier_source = df.sort_values('importance_score', ascending=False)
        hier_text = "\n".join([f"- {row['text']} (Speaker: {row['speaker']})" for _, row in hier_source.iterrows()])
        
        hier_summary = self.abstractive.generate_hierarchical_summary(hier_text, ner_context=ner_context)
        
        if hier_summary:
            # --- PHASE 28: Clarity Enhancement ---
            hier_summary = self.abstractive.enhance_clarity(hier_summary, context=hier_text)
            
            lines.append("### Hierarchical Summary")
            lines.append(hier_summary)
            lines.append("")
        else:
            # Fallback to old Phase 20 logic if fails
            logger.warning("Hierarchical generation failed, falling back.")
            global_candidates = df.sort_values('importance_score', ascending=False).head(8)
            global_text = "\n".join([f"- {t}" for t in global_candidates['text']])
            exec_summary = self.abstractive.rewrite_section(global_text, speaker_name="Global Context")
            if exec_summary:
                lines.append("### Executive Summary (Fallback)")
                lines.append(f"_{exec_summary}_")
                lines.append("")

        # 4. Action Items (Phase 25 - LLM-based Structured Extraction)
        lines.append("### Action Items")
        
        # Use top decision-classified sentences as input for LLM
        doc_df = df.copy()
        if 'decision_pred' not in doc_df.columns:
             X_pred = self.decision_features.transform(doc_df['text'])
             doc_df['decision_pred'] = self.decision_clf.predict(X_pred)

        action_candidates = doc_df[doc_df['decision_pred'] == 1]
        action_text = "\n".join([f"- {row['text']} (Speaker: {row['speaker']})" for _, row in action_candidates.iterrows()])
        
        if action_text:
            logger.info("Extracting Structured Action Items (Phase 25)...")
            structured_actions = self.abstractive.extract_action_items(action_text)
            if structured_actions:
                lines.append(structured_actions)
            else:
                lines.append("- No specific action items detected.")
        else:
            lines.append("- No specific action items detected.")
        lines.append("") # Spacer
        
        # --- End Action Items ---

        # 5. Contradiction Detection (Phase 26)
        logger.info("Detecting Contradictions (Phase 26)...")
        key_sentences = df.sort_values('importance_score', ascending=False).head(10)['text'].tolist()
        contradictions = self.abstractive.detect_contradictions(key_sentences)
        
        if contradictions:
            lines.append("### ⚠️ Contradictions Detected")
            lines.append(contradictions)
            lines.append("")
        # If no contradictions, we simply skip this section

        # 6. Meeting Structure Classification (Phase 27)
        logger.info("Classifying Meeting Structure (Phase 27)...")
        all_sentences = df['text'].tolist()
        structure_classification = self.abstractive.classify_meeting_structure(all_sentences)
        
        if structure_classification:
            lines.append("### 🏷️ Meeting Structure")
            lines.append(structure_classification)
            lines.append("")

        for speaker, group in df.groupby('speaker'):
            if speaker == "Unknown": continue
            # Only keep top sentences if many
            # Sort by quality/importance?
            # For now, simplistic:
            
            # DEDUPLICATION: Remove exact duplicates and near-duplicates
            unique_texts = []
            seen_hashes = set()
            
            # Sort group by importance if available, or just index
            # If Ranker was run, we'd use that. Here we rely on order.
            
            # Sort by score (importance) before deduplication to prioritize better sentences
            sorted_group = group.sort_values('score', ascending=False)

            for text in sorted_group['text']:
                # Normalize for dedup: lower, remove punctuation
                norm = re.sub(r'[^a-z0-9]', '', text.lower())
                if norm not in seen_hashes:
                    unique_texts.append(text)
                    seen_hashes.add(norm)
            
            if not unique_texts: continue
            
            if not unique_texts: continue
            
            lines.append(f"### {speaker}")
            
            # --- Abstractive Rewrite (M4) ---
            top_texts = unique_texts[:4] # Take top 4
            bullet_points = "\n".join([f"- {t}" for t in top_texts])
            
            # Try to generate paragraph
            paragraph = self.abstractive.rewrite_section(bullet_points, speaker_name=speaker)
            
            if paragraph:
                # --- PHASE 28: Clarity Enhancement ---
                paragraph = self.abstractive.enhance_clarity(paragraph, context=bullet_points)
                
                lines.append(f"_{paragraph}_") # Italicized summary
                lines.append("")
                # PHASE 20: HIDE REDUNDANT BULLETS if paragraph is high quality
                # If we have a paragraph, we don't need the exact same points below
                # lines.append("**Key Points:**") 
                # for text in top_texts: 
                #     highlighted = self._highlight_keywords(text)
                #     lines.append(f"- {highlighted}")
            else:
                # Fallback to bullets if LLM failed
                lines.append("**Key Points:**")
                for text in top_texts: 
                    highlighted = self._highlight_keywords(text)
                    lines.append(f"- {highlighted}")
            lines.append("")
            
        # 4. Conclusion Generation
        # Logic: Select top 3-5 unique sentences with high Conclusion Score OR Decision Label
        # Filter: Must not be redundant (deduplication applied if needed)
        
        # Add decision prediction to df for filtering
        df['decision_pred'] = dec_preds
        conc_df = df.sort_values('conc_score', ascending=False)
        
        # Strategy 1: High Confidence from Conclusion Model OR Decision Model
        candidates = df[(df['conc_score'] > 0.5) | (df['decision_pred'] == 1)]
        
        # Strategy 2: Fallback to Heuristic Label if model is uncertain
        if candidates.empty:
             logger.warning("No high-confidence conclusions. Falling back to Heuristic labels.")
             candidates = df[df['conclusion_label'] == 1]
             
        # Strategy 3: Fallback to Top Importance (Renamed Key Takeaways)
        section_title = "### Conclusion"
        if candidates.empty:
             logger.warning("No conclusion candidates. Falling back to Top Importance.")
             candidates = df.sort_values('importance_score', ascending=False).head(3)
             # If strictly nothing (empty df), we skip
        
        if not candidates.empty:
            lines.append(section_title)
            # Sort by conclusion probability (or importance if fallback)
            # We just take the top ones from the candidate set
            
            unique_sents = []
            seen_clean = set()
            
            # Prioritize by model score if available
            cand_sorted = candidates.sort_values('conc_score', ascending=False)
            
            for s in cand_sorted['text'].tolist():
                clean = re.sub(r'[^a-z]', '', s.lower())
                # Filter short noise in conclusion (must be > 5 words)
                if len(s.split()) < 5: continue 
                
                if clean not in seen_clean:
                    unique_sents.append(s)
                    seen_clean.add(clean)
            
            for sent in unique_sents[:4]: # Limit to 4
                lines.append(f"- {sent}")
        
        summary_text = "\n".join(lines)
        logger.info("Applying Final Post-Processing (Phase 29)...")
        final_text = self.abstractive.post_process_summary(summary_text)
        
        with open(out_file, 'w') as f:
            f.write(final_text)
        
        # --- Automatic PDF Conversion ---
        self._convert_to_pdf(out_file)

    def _convert_to_pdf(self, md_file):
        """Convert markdown summary to PDF using fpdf2 with PREMIUM styling (Phase 30)."""
        try:
            from fpdf import FPDF
            import re
            from datetime import datetime

            # --- Premium Colors ---
            COLOR_PRIMARY = (10, 25, 47)      # Deep Navy (Header BG)
            COLOR_ACCENT = (0, 102, 204)      # Bright Blue (Section Headers)
            COLOR_TEXT_MAIN = (51, 51, 51)    # Dark Gray (Body Text)
            COLOR_TEXT_LIGHT = (100, 100, 100)# Light Gray (Subtitles)
            COLOR_ACTION_BG = (235, 248, 255) # Light Blue (Action Items)
            COLOR_WARN_BG = (255, 245, 245)   # Light Red (Contradictions)
            COLOR_HIER_BG = (245, 247, 250)   # Off-White (Hierarchy Headers)

            class PremiumPDF(FPDF):
                def header(self):
                    # 1. Full-width Header Banner
                    self.set_fill_color(*COLOR_PRIMARY)
                    self.rect(0, 0, 210, 35, 'F')
                    
                    # 2. Title
                    self.set_font('Helvetica', 'B', 22)
                    self.set_text_color(255, 255, 255)
                    self.set_xy(15, 10)
                    self.cell(0, 10, 'Meeting Minutes', ln=True)
                    
                    # 3. Subtitle / Metadata
                    self.set_font('Helvetica', '', 10)
                    self.set_text_color(200, 200, 200) # Light Silver
                    self.set_xy(15, 20)
                    timestamp = datetime.now().strftime("%B %d, %Y - %I:%M %p")
                    self.cell(0, 6, f'Generated by Minute Maker AI | {timestamp} | CONFIDENTIAL', ln=True)
                    
                    self.ln(15) # Spacing after banner

                def footer(self):
                    self.set_y(-15)
                    self.set_font('Helvetica', 'I', 8)
                    self.set_text_color(150, 150, 150)
                    page_info = f'Page {self.page_no()}/{{nb}}'
                    self.cell(0, 10, page_info, align='R')
                    # Branding
                    self.set_x(15)
                    self.cell(0, 10, 'Minute Maker AI', align='L')

                def section_title(self, txt):
                    self.ln(6)
                    self.set_font('Helvetica', 'B', 14)
                    self.set_text_color(*COLOR_ACCENT)
                    self.cell(0, 8, txt.upper(), ln=True)
                    # Accent Line
                    self.set_draw_color(*COLOR_ACCENT)
                    self.set_line_width(0.5)
                    x = self.get_x()
                    y = self.get_y()
                    self.line(15, y, 195, y)
                    self.ln(4)

                def card_item(self, txt, bg_color, border_color=None):
                    self.set_fill_color(*bg_color)
                    self.set_text_color(*COLOR_TEXT_MAIN)
                    self.set_font('Helvetica', '', 10)
                    
                    # Indent slightly for card look
                    self.set_x(15)
                    
                    # Draw subtle box
                    # We can't easily do rounded corners in standard MultiCell, but we can do a fill.
                    self.multi_cell(0, 7, txt, fill=True, border=0)
                    
                    # Optional: Left Border Accent
                    if border_color:
                        x = 15
                        y_start = self.get_y() - 7 # This is rough approx, MultiCell moves Y. 
                        # Better approach: Draw simple rect after? No.
                        # For now, simple fill is sufficient for "Premium" look without complex calculations.
                    self.ln(1)

            # --- Initialization ---
            pdf_file = md_file.replace('.md', '.pdf')
            logger.info(f"Generating Premium PDF: {pdf_file}")
            
            pdf = PremiumPDF(orientation='P', unit='mm', format='A4')
            pdf.alias_nb_pages()
            pdf.set_auto_page_break(auto=True, margin=20)
            pdf.set_margins(15, 20, 15)
            pdf.add_page()
            
            # --- Read Content ---
            with open(md_file, 'r') as f:
                md_content = f.read()

            in_action_items = False
            in_contradictions = False
            
            lines = md_content.split('\n')
            
            for line in lines:
                line = self._sanitize_text(line.strip())
                if not line:
                    continue
                
                # Ensure we start at the left margin to prevent drift
                pdf.set_x(15)
                
                # Check Header Types
                if line.startswith('# '):
                    if "Meeting Minutes" not in line: # Skip redundant title
                        pdf.section_title(line[2:])
                elif line.startswith('### '):
                    # Detect block types
                    clean_header = line[4:]
                    pdf.section_title(clean_header)
                    
                    if "Action Items" in clean_header:
                        in_action_items = True
                        in_contradictions = False
                    elif "Contradictions" in clean_header:
                        in_contradictions = True
                        in_action_items = False
                    else:
                        in_action_items = False
                        in_contradictions = False
                        
                # Structured Key Details (Bold Key : Normal Value)
                elif line.startswith('- ') and ':' in line and line[2:].split(':')[0].isupper():
                    clean_line = line[2:]
                    key, value = clean_line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    pdf.set_x(15)
                    pdf.set_font('Helvetica', 'B', 9)
                    pdf.set_text_color(*COLOR_TEXT_LIGHT)
                    pdf.cell(50, 6, key, border=0)
                    
                    pdf.set_font('Helvetica', '', 10)
                    pdf.set_text_color(*COLOR_TEXT_MAIN)
                    pdf.set_xy(15 + 50, pdf.get_y())
                    pdf.multi_cell(0, 6, value, border=0)
                    
                # Hierarchical Levels
                elif line.startswith('LEVEL ') and '-' in line and line.isupper():
                    pdf.ln(4)
                    pdf.set_fill_color(*COLOR_HIER_BG)
                    pdf.set_font('Helvetica', 'B', 11)
                    pdf.set_text_color(*COLOR_PRIMARY)
                    pdf.cell(0, 8, f"  {line}", ln=True, fill=True) # Indent with spaces
                    pdf.ln(1)
                    
                # Standard Bullets / Text
                elif line.startswith('- ') or line.startswith('* '):
                    text = line[2:]
                    # Cleanup bold markers
                    text = text.replace('**', '').replace('__', '')
                    
                    if in_action_items:
                        # Action Item Card
                        bullet_txt = f"-  {text}"
                        pdf.card_item(bullet_txt, COLOR_ACTION_BG)
                    elif in_contradictions:
                         # Contradiction Card
                        bullet_txt = f"!  {text}"
                        pdf.card_item(bullet_txt, COLOR_WARN_BG)
                    else:
                        # Standard Bullet
                        pdf.set_font('Helvetica', '', 10)
                        pdf.set_text_color(*COLOR_TEXT_MAIN)
                        pdf.multi_cell(0, 6, f"-  {text}", border=0)
                        pdf.ln(1)
                        
                # Numbered Lists
                elif line[0].isdigit() and '. ' in line[:4]:
                    # Clean bold
                    text = line.split('. ', 1)[1].replace('**', '')
                    num = line.split('. ', 1)[0]
                    
                    if in_contradictions:
                        pdf.card_item(f"{num}. {text}", COLOR_WARN_BG)
                    else:
                        pdf.set_font('Helvetica', '', 10)
                        pdf.set_text_color(*COLOR_TEXT_MAIN)
                        pdf.multi_cell(0, 6, f"{num}. {text}", border=0)
                        pdf.ln(1)
                        

                # Plain Text / Paragraphs
                else:
                    # Clean bold
                    text = line.replace('**', '')
                    pdf.set_font('Helvetica', '', 10)
                    pdf.set_text_color(*COLOR_TEXT_MAIN)
                    pdf.multi_cell(0, 6, text, border=0)
                    pdf.ln(1)

            logger.info("Saving PDF...")
            pdf.output(pdf_file)
            logger.info(f"✅ PDF generated: {pdf_file}")

        except Exception as e:
            logger.error(f"PDF Generation Failed: {e}")
            import traceback
            traceback.print_exc()


    def _sanitize_text(self, text):
        """Replace Unicode characters with ASCII equivalents for PDF compatibility."""
        replacements = {
            '—': '-', '–': '-',     # Dashes
            '“': '"', '”': '"',     # Quotes
            '‘': "'", '’': "'",     # Single Quotes
            '…': '...',             # Ellipsis
            '•': '-',               # Bullets
            '✔': '[OK]', '❌': '[X]', '⚠️': '[!]', # Emojis
            '⚖️': '', '🛑': '', '▶': '', '🔁': '', '🟥': '', '🟢': '', # More emojis
            '❗': '!'
        }
        for char, repl in replacements.items():
            text = text.replace(char, repl)
        
        # Strip any other non-latin-1 chars
        return text.encode('latin-1', 'replace').decode('latin-1')

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python continual_pipeline.py <new_file.json>")
        sys.exit(1)
        
    trainer = ContinualTrainer()
    trainer.process_upload(sys.argv[1])
