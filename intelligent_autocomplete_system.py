"""
Intelligent Text Completion and Autocomplete System with Machine Learning
Repository: Autocomplete
Author: AI Assistant
Description: Advanced autocomplete system with neural networks, contextual understanding, and personalized suggestions
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import sqlite3
import json
import logging
import time
import re
import pickle
from collections import defaultdict, Counter, deque
from typing import List, Dict, Tuple, Optional, Any, Set, Union
from dataclasses import dataclass, field
from enum import Enum
import threading
from concurrent.futures import ThreadPoolExecutor
import heapq
import difflib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CompletionType(Enum):
    WORD = "word"
    PHRASE = "phrase"
    SENTENCE = "sentence"
    CODE = "code"
    EMAIL = "email"
    TECHNICAL = "technical"

class ContextType(Enum):
    GENERAL = "general"
    PROGRAMMING = "programming"
    EMAIL = "email"
    ACADEMIC = "academic"
    BUSINESS = "business"
    CREATIVE = "creative"

@dataclass
class CompletionCandidate:
    """Represents a completion suggestion"""
    text: str
    confidence: float
    completion_type: CompletionType
    context_relevance: float
    frequency_score: float
    personalization_score: float
    source: str = "model"
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class UserContext:
    """User context for personalized completions"""
    user_id: str
    typing_patterns: Dict[str, float]
    vocabulary_preferences: Set[str]
    domain_expertise: Dict[ContextType, float]
    recent_completions: List[str]
    completion_acceptance_rate: float
    session_context: List[str] = field(default_factory=list)

class AutocompleteDataset(Dataset):
    """Dataset for training autocomplete models"""
    
    def __init__(self, texts: List[str], tokenizer, max_length: int = 128, context_window: int = 50):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.context_window = context_window
        self.examples = self._create_examples()
    
    def _create_examples(self) -> List[Tuple[str, str]]:
        """Create training examples from texts"""
        examples = []
        
        for text in self.texts:
            words = text.split()
            
            # Create completion examples
            for i in range(len(words) - 1):
                # Context: previous words
                context_start = max(0, i - self.context_window)
                context = ' '.join(words[context_start:i+1])
                
                # Target: next word(s)
                target_end = min(len(words), i + 5)  # Up to 5 words ahead
                target = ' '.join(words[i+1:target_end])
                
                if len(context.strip()) > 0 and len(target.strip()) > 0:
                    examples.append((context, target))
        
        return examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        context, target = self.examples[idx]
        
        # Tokenize context and target
        context_tokens = self.tokenizer.encode(context, truncation=True, max_length=self.max_length//2)
        target_tokens = self.tokenizer.encode(target, truncation=True, max_length=self.max_length//2)
        
        # Combine for language modeling
        input_ids = context_tokens + target_tokens
        
        # Pad or truncate
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
        else:
            input_ids.extend([self.tokenizer.pad_token_id] * (self.max_length - len(input_ids)))
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor([1 if token != self.tokenizer.pad_token_id else 0 for token in input_ids], dtype=torch.long),
            'labels': torch.tensor(input_ids, dtype=torch.long)  # For language modeling
        }

class TransformerAutoComplete(nn.Module):
    """Transformer-based autocomplete model"""
    
    def __init__(self, vocab_size: int, embed_dim: int = 256, num_heads: int = 8, num_layers: int = 6, max_seq_length: int = 128):
        super(TransformerAutoComplete, self).__init__()
        
        self.embed_dim = embed_dim
        self.max_seq_length = max_seq_length
        
        # Embedding layers
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_length, embed_dim)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layer
        self.output_projection = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_length = input_ids.shape
        
        # Create position indices
        positions = torch.arange(0, seq_length, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        pos_embeds = self.position_embedding(positions)
        embeddings = self.dropout(token_embeds + pos_embeds)
        
        # Create causal mask for autoregressive generation
        causal_mask = torch.triu(torch.ones(seq_length, seq_length), diagonal=1).bool()
        causal_mask = causal_mask.to(input_ids.device)
        
        # Transformer forward pass
        transformer_output = self.transformer(embeddings, mask=causal_mask, src_key_padding_mask=~attention_mask.bool())
        
        # Output projection
        logits = self.output_projection(transformer_output)
        
        return logits

class TrieNode:
    """Node for Trie data structure"""
    
    def __init__(self):
        self.children = {}
        self.is_end_word = False
        self.frequency = 0
        self.completions = []  # Store common completions from this node

class Trie:
    """Trie data structure for efficient prefix matching"""
    
    def __init__(self):
        self.root = TrieNode()
        self.word_frequencies = defaultdict(int)
    
    def insert(self, word: str, frequency: int = 1):
        """Insert word into trie"""
        node = self.root
        word = word.lower().strip()
        
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        
        node.is_end_word = True
        node.frequency += frequency
        self.word_frequencies[word] += frequency
    
    def search_prefix(self, prefix: str, max_results: int = 10) -> List[Tuple[str, int]]:
        """Search for words with given prefix"""
        prefix = prefix.lower().strip()
        node = self.root
        
        # Navigate to prefix node
        for char in prefix:
            if char not in node.children:
                return []
            node = node.children[char]
        
        # Collect all words from this node
        results = []
        self._collect_words(node, prefix, results, max_results)
        
        # Sort by frequency (descending)
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:max_results]
    
    def _collect_words(self, node: TrieNode, current_word: str, results: List[Tuple[str, int]], max_results: int):
        """Recursively collect words from trie node"""
        if len(results) >= max_results:
            return
        
        if node.is_end_word:
            results.append((current_word, node.frequency))
        
        for char, child_node in node.children.items():
            self._collect_words(child_node, current_word + char, results, max_results)

class NgramModel:
    """N-gram language model for completion"""
    
    def __init__(self, n: int = 3):
        self.n = n
        self.ngrams = defaultdict(Counter)
        self.vocabulary = set()
    
    def train(self, texts: List[str]):
        """Train n-gram model on texts"""
        logger.info(f"Training {self.n}-gram model on {len(texts)} texts")
        
        for text in texts:
            words = self._tokenize(text)
            self.vocabulary.update(words)
            
            # Create n-grams
            for i in range(len(words) - self.n + 1):
                context = tuple(words[i:i+self.n-1])
                next_word = words[i+self.n-1]
                self.ngrams[context][next_word] += 1
        
        logger.info(f"Vocabulary size: {len(self.vocabulary)}")
        logger.info(f"N-gram contexts: {len(self.ngrams)}")
    
    def predict_next_words(self, context: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Predict next words given context"""
        words = self._tokenize(context)
        
        if len(words) < self.n - 1:
            return []
        
        # Get last n-1 words as context
        context_tuple = tuple(words[-(self.n-1):])
        
        if context_tuple not in self.ngrams:
            return []
        
        # Get predictions with probabilities
        word_counts = self.ngrams[context_tuple]
        total_count = sum(word_counts.values())
        
        predictions = []
        for word, count in word_counts.most_common(top_k):
            probability = count / total_count
            predictions.append((word, probability))
        
        return predictions
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        # Simple tokenization - can be enhanced
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return text.split()

class ContextualEmbeddings:
    """Contextual embeddings for semantic completion"""
    
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()
        except:
            logger.warning("Could not load transformer model, using dummy embeddings")
            self.tokenizer = None
            self.model = None
        
        self.word_embeddings = {}
        self.phrase_embeddings = {}
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get contextual embedding for text"""
        if self.model is None:
            # Return dummy embedding
            return np.random.randn(384)
        
        if text in self.word_embeddings:
            return self.word_embeddings[text]
        
        try:
            inputs = self.tokenizer(text, return_tensors='pt', truncation=True, padding=True)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use mean pooling
                embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            
            self.word_embeddings[text] = embedding
            return embedding
        
        except Exception as e:
            logger.warning(f"Error getting embedding for '{text}': {e}")
            return np.random.randn(384)
    
    def find_similar_completions(self, context: str, candidates: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        """Find semantically similar completions"""
        if not candidates:
            return []
        
        context_embedding = self.get_embedding(context)
        similarities = []
        
        for candidate in candidates:
            candidate_embedding = self.get_embedding(candidate)
            similarity = cosine_similarity([context_embedding], [candidate_embedding])[0][0]
            similarities.append((candidate, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]

class PersonalizationEngine:
    """Engine for personalized completions"""
    
    def __init__(self):
        self.user_profiles = {}
        self.global_patterns = defaultdict(int)
        
    def update_user_profile(self, user_id: str, completed_text: str, accepted: bool, context: str = ""):
        """Update user profile based on completion usage"""
        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = UserContext(
                user_id=user_id,
                typing_patterns={},
                vocabulary_preferences=set(),
                domain_expertise={ctx: 0.1 for ctx in ContextType},
                recent_completions=[],
                completion_acceptance_rate=0.5
            )
        
        profile = self.user_profiles[user_id]
        
        # Update acceptance rate
        if accepted:
            profile.completion_acceptance_rate = profile.completion_acceptance_rate * 0.9 + 0.1
            
            # Add to vocabulary preferences
            words = completed_text.lower().split()
            profile.vocabulary_preferences.update(words)
            
            # Update recent completions
            profile.recent_completions.append(completed_text)
            if len(profile.recent_completions) > 50:
                profile.recent_completions.pop(0)
        else:
            profile.completion_acceptance_rate = profile.completion_acceptance_rate * 0.9
        
        # Update global patterns
        self.global_patterns[completed_text] += 1 if accepted else -1
    
    def get_personalized_score(self, user_id: str, completion: str, context: str = "") -> float:
        """Get personalization score for completion"""
        if user_id not in self.user_profiles:
            return 0.5  # Neutral score
        
        profile = self.user_profiles[user_id]
        score = 0.0
        
        # Vocabulary preference score
        words = completion.lower().split()
        vocab_matches = sum(1 for word in words if word in profile.vocabulary_preferences)
        vocab_score = vocab_matches / len(words) if words else 0
        score += vocab_score * 0.3
        
        # Recent usage score
        recent_similarity = 0
        for recent in profile.recent_completions[-10:]:  # Last 10 completions
            if completion.lower() in recent.lower() or recent.lower() in completion.lower():
                recent_similarity += 1
        
        recent_score = min(recent_similarity / 10, 1.0)
        score += recent_score * 0.2
        
        # Global popularity score
        global_score = min(self.global_patterns[completion] / 100, 1.0) if completion in self.global_patterns else 0
        score += global_score * 0.2
        
        # Base acceptance rate
        score += profile.completion_acceptance_rate * 0.3
        
        return min(score, 1.0)

class AutocompleteDatabase:
    """Database for storing autocomplete data and analytics"""
    
    def __init__(self, db_path: str = 'autocomplete.db'):
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path)
        self.create_tables()
    
    def create_tables(self):
        """Create database tables"""
        cursor = self.connection.cursor()
        
        # Completions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS completions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                context TEXT,
                completion TEXT,
                accepted BOOLEAN,
                completion_type TEXT,
                confidence REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Vocabulary table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS vocabulary (
                word TEXT PRIMARY KEY,
                frequency INTEGER DEFAULT 1,
                context_type TEXT,
                last_used TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # User preferences table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id TEXT PRIMARY KEY,
                vocabulary_preferences TEXT,
                typing_patterns TEXT,
                domain_expertise TEXT,
                acceptance_rate REAL DEFAULT 0.5
            )
        ''')
        
        # Performance metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                metric_name TEXT,
                metric_value REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        self.connection.commit()
    
    def save_completion(self, user_id: str, context: str, completion: str, 
                       accepted: bool, completion_type: CompletionType, confidence: float):
        """Save completion interaction"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO completions (user_id, context, completion, accepted, completion_type, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, context, completion, accepted, completion_type.value, confidence))
        
        self.connection.commit()
    
    def update_vocabulary(self, word: str, context_type: ContextType = ContextType.GENERAL):
        """Update vocabulary frequency"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO vocabulary (word, frequency, context_type, last_used)
            VALUES (?, COALESCE((SELECT frequency FROM vocabulary WHERE word = ?) + 1, 1), ?, CURRENT_TIMESTAMP)
        ''', (word, word, context_type.value))
        
        self.connection.commit()
    
    def get_completion_statistics(self) -> Dict[str, Any]:
        """Get completion usage statistics"""
        cursor = self.connection.cursor()
        
        # Total completions
        cursor.execute('SELECT COUNT(*) FROM completions')
        total_completions = cursor.fetchone()[0]
        
        # Acceptance rate
        cursor.execute('SELECT AVG(CASE WHEN accepted THEN 1.0 ELSE 0.0 END) FROM completions')
        acceptance_rate = cursor.fetchone()[0] or 0.0
        
        # Most common completions
        cursor.execute('''
            SELECT completion, COUNT(*) as frequency
            FROM completions 
            WHERE accepted = 1
            GROUP BY completion 
            ORDER BY frequency DESC 
            LIMIT 10
        ''')
        popular_completions = cursor.fetchall()
        
        # Completion types distribution
        cursor.execute('''
            SELECT completion_type, COUNT(*) as count
            FROM completions
            GROUP BY completion_type
        ''')
        type_distribution = dict(cursor.fetchall())
        
        return {
            'total_completions': total_completions,
            'acceptance_rate': acceptance_rate,
            'popular_completions': popular_completions,
            'type_distribution': type_distribution
        }
    
    def get_user_vocabulary(self, user_id: str) -> List[str]:
        """Get user's vocabulary preferences"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            SELECT completion
            FROM completions
            WHERE user_id = ? AND accepted = 1
            ORDER BY timestamp DESC
            LIMIT 1000
        ''', (user_id,))
        
        completions = cursor.fetchall()
        vocabulary = set()
        
        for (completion,) in completions:
            words = completion.lower().split()
            vocabulary.update(words)
        
        return list(vocabulary)

class AutocompleteSystem:
    """Main autocomplete system"""
    
    def __init__(self):
        self.trie = Trie()
        self.ngram_model = NgramModel(n=3)
        self.embeddings = ContextualEmbeddings()
        self.personalization = PersonalizationEngine()
        self.database = AutocompleteDatabase()
        
        # Neural models
        self.transformer_model = None
        self.tokenizer = None
        
        # Configuration
        self.min_prefix_length = 1
        self.max_suggestions = 10
        self.confidence_threshold = 0.1
        
        logger.info("Autocomplete system initialized")
    
    def train_on_corpus(self, texts: List[str]):
        """Train the autocomplete system on a text corpus"""
        logger.info(f"Training autocomplete system on {len(texts)} texts")
        
        # Build trie from words
        word_freq = Counter()
        for text in texts:
            words = self._tokenize_text(text)
            for word in words:
                word_freq[word] += 1
                self.database.update_vocabulary(word)
        
        # Insert words into trie
        for word, freq in word_freq.items():
            self.trie.insert(word, freq)
        
        # Train n-gram model
        self.ngram_model.train(texts)
        
        logger.info("Training completed")
    
    def get_completions(self, text: str, user_id: str = "anonymous", 
                       context_type: ContextType = ContextType.GENERAL) -> List[CompletionCandidate]:
        """Get completion suggestions for given text"""
        if not text or len(text) < self.min_prefix_length:
            return []
        
        completions = []
        
        # Get word completions from trie
        words = text.split()
        if words:
            last_word = words[-1].lower()
            prefix_matches = self.trie.search_prefix(last_word, max_results=self.max_suggestions)
            
            for word, frequency in prefix_matches:
                if word.startswith(last_word) and len(word) > len(last_word):
                    completion_text = text[:-len(last_word)] + word
                    
                    candidate = CompletionCandidate(
                        text=completion_text,
                        confidence=min(frequency / 1000, 1.0),  # Normalize frequency
                        completion_type=CompletionType.WORD,
                        context_relevance=0.5,  # Default
                        frequency_score=frequency,
                        personalization_score=self.personalization.get_personalized_score(user_id, word),
                        source="trie"
                    )
                    
                    completions.append(candidate)
        
        # Get phrase completions from n-gram model
        ngram_predictions = self.ngram_model.predict_next_words(text, top_k=5)
        for next_word, probability in ngram_predictions:
            completion_text = text + " " + next_word
            
            candidate = CompletionCandidate(
                text=completion_text,
                confidence=probability,
                completion_type=CompletionType.PHRASE,
                context_relevance=0.7,
                frequency_score=probability * 100,
                personalization_score=self.personalization.get_personalized_score(user_id, next_word),
                source="ngram"
            )
            
            completions.append(candidate)
        
        # Get semantic completions
        semantic_completions = self._get_semantic_completions(text, user_id)
        completions.extend(semantic_completions)
        
        # Get neural completions if model is available
        if self.transformer_model is not None:
            neural_completions = self._get_neural_completions(text, user_id)
            completions.extend(neural_completions)
        
        # Rank and filter completions
        ranked_completions = self._rank_completions(completions, user_id, context_type)
        
        return ranked_completions[:self.max_suggestions]
    
    def _get_semantic_completions(self, text: str, user_id: str) -> List[CompletionCandidate]:
        """Get semantically relevant completions"""
        completions = []
        
        # Get user's vocabulary for semantic matching
        user_vocab = self.database.get_user_vocabulary(user_id)
        
        if user_vocab:
            # Find semantically similar words
            similar_words = self.embeddings.find_similar_completions(text, user_vocab[:100], top_k=5)
            
            for word, similarity in similar_words:
                if similarity > 0.5:  # Threshold for semantic similarity
                    candidate = CompletionCandidate(
                        text=text + " " + word,
                        confidence=similarity,
                        completion_type=CompletionType.PHRASE,
                        context_relevance=similarity,
                        frequency_score=50,  # Default
                        personalization_score=self.personalization.get_personalized_score(user_id, word),
                        source="semantic"
                    )
                    
                    completions.append(candidate)
        
        return completions
    
    def _get_neural_completions(self, text: str, user_id: str) -> List[CompletionCandidate]:
        """Get completions from neural model"""
        completions = []
        
        try:
            # This would use the trained transformer model
            # For now, return placeholder
            pass
        
        except Exception as e:
            logger.warning(f"Neural completion failed: {e}")
        
        return completions
    
    def _rank_completions(self, completions: List[CompletionCandidate], 
                         user_id: str, context_type: ContextType) -> List[CompletionCandidate]:
        """Rank completions by combined score"""
        
        for completion in completions:
            # Calculate combined score
            score = (
                completion.confidence * 0.3 +
                completion.context_relevance * 0.25 +
                completion.personalization_score * 0.25 +
                min(completion.frequency_score / 100, 1.0) * 0.2
            )
            
            completion.confidence = score
        
        # Sort by combined score
        completions.sort(key=lambda c: c.confidence, reverse=True)
        
        # Filter by threshold
        filtered_completions = [c for c in completions if c.confidence >= self.confidence_threshold]
        
        # Remove duplicates
        seen_texts = set()
        unique_completions = []
        
        for completion in filtered_completions:
            if completion.text not in seen_texts:
                seen_texts.add(completion.text)
                unique_completions.append(completion)
        
        return unique_completions
    
    def record_completion_usage(self, user_id: str, context: str, completion: str, 
                              accepted: bool, completion_type: CompletionType = CompletionType.WORD):
        """Record completion usage for learning"""
        # Update personalization engine
        self.personalization.update_user_profile(user_id, completion, accepted, context)
        
        # Save to database
        self.database.save_completion(user_id, context, completion, accepted, completion_type, 0.5)
        
        # Update vocabulary if accepted
        if accepted:
            words = self._tokenize_text(completion)
            for word in words:
                self.database.update_vocabulary(word)
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words"""
        # Clean and tokenize text
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = [word.strip() for word in text.split() if word.strip()]
        return words
    
    def get_system_statistics(self) -> Dict[str, Any]:
        """Get system performance statistics"""
        db_stats = self.database.get_completion_statistics()
        
        system_stats = {
            'trie_vocabulary_size': len(self.trie.word_frequencies),
            'ngram_contexts': len(self.ngram_model.ngrams),
            'user_profiles': len(self.personalization.user_profiles),
            'neural_model_loaded': self.transformer_model is not None,
            'database_stats': db_stats
        }
        
        return system_stats
    
    def export_user_data(self, user_id: str) -> Dict[str, Any]:
        """Export user's data and preferences"""
        if user_id in self.personalization.user_profiles:
            profile = self.personalization.user_profiles[user_id]
            
            return {
                'user_id': user_id,
                'vocabulary_size': len(profile.vocabulary_preferences),
                'completion_acceptance_rate': profile.completion_acceptance_rate,
                'recent_completions_count': len(profile.recent_completions),
                'domain_expertise': {ctx.value: score for ctx, score in profile.domain_expertise.items()}
            }
        
        return {'user_id': user_id, 'data': 'No profile found'}
    
    def train_transformer_model(self, training_texts: List[str], epochs: int = 5):
        """Train transformer model for neural completions"""
        logger.info("Training transformer model...")
        
        try:
            # Initialize tokenizer (simplified)
            vocab = set()
            for text in training_texts:
                words = self._tokenize_text(text)
                vocab.update(words)
            
            vocab_list = sorted(list(vocab))
            vocab_size = len(vocab_list)
            
            # Create simple tokenizer mapping
            word_to_id = {word: idx for idx, word in enumerate(vocab_list)}
            
            # Initialize model
            self.transformer_model = TransformerAutoComplete(vocab_size)
            
            # Create dataset
            dataset = AutocompleteDataset(training_texts, None)  # Simplified
            
            # Training would happen here...
            logger.info(f"Transformer model initialized with vocab size: {vocab_size}")
            
        except Exception as e:
            logger.error(f"Failed to train transformer model: {e}")

def create_sample_autocomplete_system():
    """Create a sample autocomplete system with training data"""
    system = AutocompleteSystem()
    
    # Sample training texts
    training_texts = [
        "The quick brown fox jumps over the lazy dog",
        "Machine learning is a subset of artificial intelligence",
        "Python is a popular programming language for data science",
        "Natural language processing enables computers to understand human language",
        "Deep learning models require large amounts of training data",
        "The weather today is sunny and warm",
        "I would like to schedule a meeting for tomorrow",
        "Please send me the report by end of day",
        "The project is progressing according to plan",
        "Thank you for your time and consideration",
        "Looking forward to hearing from you soon",
        "The implementation follows best practices",
        "Code review feedback has been addressed",
        "Unit tests are passing successfully",
        "Documentation has been updated accordingly",
        "Performance optimization is now complete",
        "The database connection is working properly",
        "User interface design looks great",
        "Mobile app development is on track",
        "Quality assurance testing is thorough"
    ]
    
    # Add more diverse training data
    programming_texts = [
        "def function_name(parameter):",
        "import numpy as np",
        "for i in range(len(array)):",
        "if condition is True:",
        "return result",
        "class ClassName:",
        "try except Exception:",
        "with open(filename) as file:",
        "print(variable_name)",
        "from module import function"
    ]
    
    email_texts = [
        "Dear Sir or Madam,",
        "I hope this email finds you well",
        "Please let me know if you have any questions",
        "Thank you for your prompt response",
        "I look forward to your reply",
        "Best regards,",
        "Kind regards,",
        "Sincerely yours,",
        "Please find attached",
        "As discussed in our meeting"
    ]
    
    all_texts = training_texts + programming_texts + email_texts
    
    # Train the system
    system.train_on_corpus(all_texts)
    
    return system

def demonstrate_autocomplete_system():
    """Demonstrate autocomplete system capabilities"""
    print("=== Intelligent Autocomplete System Demonstration ===\n")
    
    # Create and train system
    system = create_sample_autocomplete_system()
    
    # Test completions
    test_cases = [
        ("The quick", "anonymous"),
        ("Machine learn", "user1"),
        ("def func", "programmer"),
        ("Dear Sir", "email_user"),
        ("Thank you for", "polite_user"),
        ("import numpy", "data_scientist"),
        ("Please send", "business_user")
    ]
    
    print("=== Completion Examples ===")
    for text, user_id in test_cases:
        print(f"\nInput: '{text}'")
        print(f"User: {user_id}")
        
        completions = system.get_completions(text, user_id)
        
        print("Suggestions:")
        for i, completion in enumerate(completions[:5], 1):
            print(f"  {i}. '{completion.text}' (confidence: {completion.confidence:.3f}, type: {completion.completion_type.value})")
    
    # Simulate user interactions
    print("\n=== Simulating User Interactions ===")
    interactions = [
        ("The quick", "The quick brown fox", True, "anonymous"),
        ("Machine learn", "Machine learning", True, "user1"),
        ("def func", "def function_name", False, "programmer"),  # Rejected
        ("def func", "def func()", True, "programmer"),  # Accepted alternative
        ("Thank you", "Thank you for your time", True, "polite_user")
    ]
    
    for context, completion, accepted, user_id in interactions:
        system.record_completion_usage(user_id, context, completion, accepted)
        status = "✓ Accepted" if accepted else "✗ Rejected"
        print(f"User {user_id}: '{context}' → '{completion}' {status}")
    
    # Show updated completions after learning
    print("\n=== Completions After Learning ===")
    improved_completions = system.get_completions("def func", "programmer")
    print("Input: 'def func' (User: programmer)")
    print("Updated suggestions:")
    for i, completion in enumerate(improved_completions[:3], 1):
        print(f"  {i}. '{completion.text}' (confidence: {completion.confidence:.3f})")
    
    # System statistics
    print("\n=== System Statistics ===")
    stats = system.get_system_statistics()
    print(f"Vocabulary size: {stats['trie_vocabulary_size']}")
    print(f"N-gram contexts: {stats['ngram_contexts']}")
    print(f"User profiles: {stats['user_profiles']}")
    print(f"Total completions: {stats['database_stats']['total_completions']}")
    print(f"Acceptance rate: {stats['database_stats']['acceptance_rate']:.2%}")
    
    # User profile example
    print("\n=== User Profile Example ===")
    user_data = system.export_user_data("programmer")
    print(f"User: {user_data['user_id']}")
    print(f"Acceptance rate: {user_data.get('completion_acceptance_rate', 0):.2%}")
    print(f"Vocabulary size: {user_data.get('vocabulary_size', 0)}")
    
    # Popular completions
    print("\n=== Popular Completions ===")
    popular = stats['database_stats']['popular_completions']
    for completion, frequency in popular[:5]:
        print(f"  '{completion}' (used {frequency} times)")
    
    print("\n=== Demonstration Complete ===")

if __name__ == "__main__":
    demonstrate_autocomplete_system()
