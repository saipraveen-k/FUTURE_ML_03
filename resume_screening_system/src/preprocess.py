"""
Text Preprocessing Module for Resume Screening System

This module handles all text preprocessing tasks including:
- Text cleaning and normalization
- Tokenization
- Stopword removal
- Lemmatization using spaCy
"""

import re
import string
import spacy
from typing import List, Union

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy model...")
    import subprocess
    import sys
    try:
        # Use sys.executable to ensure we're using the correct Python interpreter
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
        nlp = spacy.load("en_core_web_sm")
    except subprocess.CalledProcessError:
        print("spacy download failed. Trying pip install...")
        try:
            # Fallback: install directly via pip
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", 
                          "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"], check=True)
            nlp = spacy.load("en_core_web_sm")
        except:
            print("Failed to download spaCy model. Using basic text processing.")
            # Create a minimal nlp object for basic functionality
            import re
            class BasicNLP:
                def __init__(self):
                    self.vocab = self.BasicVocab()
                
                class BasicVocab:
                    def __getitem__(self, word):
                        return self.BasicToken(word)
                    
                    class BasicToken:
                        def __init__(self, word):
                            self.text = word
                            self.lemma_ = word.lower()
                            self.is_stop = word.lower() in {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'shall'}
                            self.is_punct = word in string.punctuation
                            self.is_space = word.isspace()
                
                def __call__(self, text):
                    words = re.findall(r'\b\w+\b', text)
                    return [self.BasicVocab.BasicToken(word) for word in words]
            
            nlp = BasicNLP()

class TextPreprocessor:
    """
    A comprehensive text preprocessing class for resume and job description text.
    """
    
    def __init__(self):
        """Initialize the text preprocessor with spaCy model."""
        self.nlp = nlp
        # Custom stopwords to preserve
        self.preserve_words = {'python', 'r', 'sql', 'aws', 'azure', 'api', 'ci', 'cd', 'mlops', 'bi', 'ux', 'ui'}
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text by removing unwanted characters and patterns.
        
        Args:
            text (str): Input text to clean
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            text = str(text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\d{3}[-.\s]?\d{3}[-.\s]?\d{4}', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove special characters but keep letters, numbers, and basic punctuation
        text = re.sub(r'[^\w\s\.,!?-]', '', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[.,!?]{2,}', '.', text)
        
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text using spaCy.
        
        Args:
            text (str): Input text to tokenize
            
        Returns:
            List[str]: List of tokens
        """
        doc = self.nlp(text)
        return [token.text for token in doc]
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords while preserving important technical terms.
        
        Args:
            tokens (List[str]): List of tokens
            
        Returns:
            List[str]: Filtered tokens without stopwords
        """
        filtered_tokens = []
        for token in tokens:
            # Keep if it's not a stopword or if it's in our preserve list
            if (not self.nlp.vocab[token.lower()].is_stop or 
                token.lower() in self.preserve_words):
                filtered_tokens.append(token)
        return filtered_tokens
    
    def lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens using spaCy.
        
        Args:
            tokens (List[str]): List of tokens
            
        Returns:
            List[str]: Lemmatized tokens
        """
        # Join tokens back to text for spaCy processing
        text = ' '.join(tokens)
        doc = self.nlp(text)
        
        lemmatized_tokens = []
        for token in doc:
            # Keep the original token if it's in preserve list
            if token.text.lower() in self.preserve_words:
                lemmatized_tokens.append(token.text.lower())
            elif not token.is_punct and not token.is_space:
                lemmatized_tokens.append(token.lemma_.lower())
        
        return lemmatized_tokens
    
    def preprocess(self, text: str) -> str:
        """
        Complete preprocessing pipeline.
        
        Args:
            text (str): Input text to preprocess
            
        Returns:
            str: Preprocessed text
        """
        # Step 1: Clean text
        cleaned_text = self.clean_text(text)
        
        # Step 2: Tokenize
        tokens = self.tokenize(cleaned_text)
        
        # Step 3: Remove stopwords
        filtered_tokens = self.remove_stopwords(tokens)
        
        # Step 4: Lemmatize
        lemmatized_tokens = self.lemmatize(filtered_tokens)
        
        # Join tokens back to text
        processed_text = ' '.join(lemmatized_tokens)
        
        return processed_text
    
    def batch_preprocess(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts (List[str]): List of texts to preprocess
            
        Returns:
            List[str]: List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]


# Utility functions for common preprocessing tasks
def normalize_experience_years(text: str) -> str:
    """
    Normalize experience years in text.
    
    Args:
        text (str): Input text
        
    Returns:
        str: Text with normalized experience years
    """
    # Replace various experience formats with standard format
    text = re.sub(r'(\d+)\s*(?:years?|yrs?)', r'\1 years', text, flags=re.IGNORECASE)
    return text


def extract_keywords(text: str, min_length: int = 3) -> List[str]:
    """
    Extract keywords from text based on length and frequency.
    
    Args:
        text (str): Input text
        min_length (int): Minimum length for keywords
        
    Returns:
        List[str]: List of keywords
    """
    preprocessor = TextPreprocessor()
    processed_text = preprocessor.preprocess(text)
    
    # Simple keyword extraction based on length
    words = processed_text.split()
    keywords = [word for word in words if len(word) >= min_length]
    
    # Remove duplicates while preserving order
    seen = set()
    unique_keywords = []
    for word in keywords:
        if word not in seen:
            seen.add(word)
            unique_keywords.append(word)
    
    return unique_keywords


if __name__ == "__main__":
    # Example usage
    preprocessor = TextPreprocessor()
    
    sample_text = """
    John Smith - Experienced Data Scientist with 5 years of experience in Python, 
    Machine Learning, and SQL. Email: john.smith@email.com, Phone: 555-0101.
    Proficient in TensorFlow, Scikit-learn, and data visualization.
    """
    
    processed = preprocessor.preprocess(sample_text)
    print("Original Text:", sample_text)
    print("Processed Text:", processed)
    
    keywords = extract_keywords(sample_text)
    print("Keywords:", keywords)
