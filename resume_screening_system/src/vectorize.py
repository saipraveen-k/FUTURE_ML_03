"""
Vectorization Module for Resume Screening System

This module handles feature extraction using TF-IDF vectorization
for resumes and job descriptions to enable similarity calculations.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans
import pickle
import os
from typing import List, Tuple, Dict, Optional

class TextVectorizer:
    """
    A comprehensive text vectorization class using TF-IDF.
    """
    
    def __init__(self, max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2)):
        """
        Initialize the text vectorizer.
        
        Args:
            max_features (int): Maximum number of features to extract
            ngram_range (Tuple[int, int]): Range of n-grams to consider
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
        self.feature_names = None
        self.vocabulary = None
        
        # Custom stopwords for technical domains
        self.custom_stopwords = [
            'experience', 'years', 'year', 'work', 'job', 'position', 'role',
            'company', 'team', 'project', 'projects', 'skills', 'skill',
            'responsibilities', 'responsibility', 'including', 'include',
            'developed', 'develop', 'designed', 'design', 'implemented',
            'implement', 'managed', 'manage', 'led', 'lead', 'created',
            'create', 'built', 'build', 'worked', 'work', 'responsible',
            'responsibility', 'strong', 'excellent', 'good', 'knowledge',
            'ability', 'able', 'available', 'various', 'multiple', 'different',
            'several', 'many', 'various', 'etc', 'etcetera'
        ]
    
    def create_vectorizer(self) -> TfidfVectorizer:
        """
        Create and configure TF-IDF vectorizer.
        
        Returns:
            TfidfVectorizer: Configured vectorizer
        """
        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            stop_words=list(self.custom_stopwords),
            lowercase=True,
            strip_accents='unicode',
            analyzer='word',
            token_pattern=r'\b[a-zA-Z]{2,}\b',  # Words with at least 2 characters
            min_df=2,  # Minimum document frequency
            max_df=0.8,  # Maximum document frequency
            sublinear_tf=True  # Use sublinear TF scaling
        )
        
        return vectorizer
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fit the vectorizer on texts and transform them to TF-IDF vectors.
        
        Args:
            texts (List[str]): List of texts to vectorize
            
        Returns:
            np.ndarray: TF-IDF matrix
        """
        self.vectorizer = self.create_vectorizer()
        
        # Fit and transform
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        # Store feature names and vocabulary
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.vocabulary = self.vectorizer.vocabulary_
        
        return tfidf_matrix.toarray()
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts using fitted vectorizer.
        
        Args:
            texts (List[str]): List of texts to transform
            
        Returns:
            np.ndarray: TF-IDF matrix
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit_transform first.")
        
        return self.vectorizer.transform(texts).toarray()
    
    def get_feature_importance(self, text_index: int = None, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Get most important features for a document or overall.
        
        Args:
            text_index (int): Index of specific document (None for overall)
            top_n (int): Number of top features to return
            
        Returns:
            List[Tuple[str, float]]: List of (feature, score) tuples
        """
        if self.feature_names is None:
            raise ValueError("Vectorizer not fitted.")
        
        if text_index is not None:
            # Get features for specific document
            if hasattr(self.vectorizer, 'transform'):
                # This would require the original text, so we'll return overall importance
                pass
        
        # Get overall feature importance (mean TF-IDF score across all documents)
        if hasattr(self.vectorizer, 'idf_'):
            # Use IDF scores as importance measure
            importance_scores = self.vectorizer.idf_
        else:
            # Use mean TF-IDF scores
            importance_scores = np.mean(self.vectorizer.transform([' '.join(self.feature_names)]).toarray(), axis=0)
        
        # Get top features
        feature_importance = list(zip(self.feature_names, importance_scores))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance[:top_n]
    
    def save_vectorizer(self, file_path: str) -> None:
        """
        Save the fitted vectorizer to a file.
        
        Args:
            file_path (str): Path to save the vectorizer
        """
        if self.vectorizer is None:
            raise ValueError("No vectorizer to save.")
        
        with open(file_path, 'wb') as file:
            pickle.dump(self.vectorizer, file)
    
    def load_vectorizer(self, file_path: str) -> None:
        """
        Load a fitted vectorizer from a file.
        
        Args:
            file_path (str): Path to load the vectorizer from
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Vectorizer file not found: {file_path}")
        
        with open(file_path, 'rb') as file:
            self.vectorizer = pickle.load(file)
        
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.vocabulary = self.vectorizer.vocabulary_
    
    def get_vocabulary_size(self) -> int:
        """
        Get the size of the vocabulary.
        
        Returns:
            int: Size of vocabulary
        """
        if self.vocabulary is None:
            return 0
        return len(self.vocabulary)
    
    def get_document_similarity_matrix(self, tfidf_matrix: np.ndarray) -> np.ndarray:
        """
        Calculate document similarity matrix from TF-IDF matrix.
        
        Args:
            tfidf_matrix (np.ndarray): TF-IDF matrix
            
        Returns:
            np.ndarray: Document similarity matrix
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        return cosine_similarity(tfidf_matrix)


class AdvancedVectorizer(TextVectorizer):
    """
    Advanced vectorization with additional features like topic modeling.
    """
    
    def __init__(self, max_features: int = 5000, n_topics: int = 10):
        """
        Initialize advanced vectorizer.
        
        Args:
            max_features (int): Maximum number of features
            n_topics (int): Number of topics for LDA
        """
        super().__init__(max_features)
        self.n_topics = n_topics
        self.lda_model = None
        self.topic_features = None
    
    def fit_lda(self, tfidf_matrix: np.ndarray) -> None:
        """
        Fit LDA topic model on TF-IDF matrix.
        
        Args:
            tfidf_matrix (np.ndarray): TF-IDF matrix
        """
        self.lda_model = LatentDirichletAllocation(
            n_components=self.n_topics,
            random_state=42,
            max_iter=100
        )
        
        self.lda_model.fit(tfidf_matrix)
        self.topic_features = self.lda_model.transform(tfidf_matrix)
    
    def get_topic_words(self, topic_id: int, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top words for a specific topic.
        
        Args:
            topic_id (int): Topic ID
            top_n (int): Number of top words to return
            
        Returns:
            List[Tuple[str, float]]: List of (word, weight) tuples
        """
        if self.lda_model is None or self.feature_names is None:
            raise ValueError("LDA model not fitted.")
        
        topic_words = self.lda_model.components_[topic_id]
        top_indices = topic_words.argsort()[-top_n:][::-1]
        
        return [(self.feature_names[i], topic_words[i]) for i in top_indices]
    
    def get_document_topics(self, doc_index: int) -> List[Tuple[int, float]]:
        """
        Get topic distribution for a specific document.
        
        Args:
            doc_index (int): Document index
            
        Returns:
            List[Tuple[int, float]]: List of (topic_id, probability) tuples
        """
        if self.topic_features is None:
            raise ValueError("Topic features not computed.")
        
        doc_topics = self.topic_features[doc_index]
        topic_distribution = [(i, prob) for i, prob in enumerate(doc_topics)]
        
        # Sort by probability
        topic_distribution.sort(key=lambda x: x[1], reverse=True)
        
        return topic_distribution
    
    def cluster_documents(self, tfidf_matrix: np.ndarray, n_clusters: int = 5) -> np.ndarray:
        """
        Cluster documents using K-means.
        
        Args:
            tfidf_matrix (np.ndarray): TF-IDF matrix
            n_clusters (int): Number of clusters
            
        Returns:
            np.ndarray: Cluster labels
        """
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(tfidf_matrix)
        
        return cluster_labels


# Utility functions
def create_skill_enhanced_features(texts: List[str], skills_list: List[List[str]]) -> np.ndarray:
    """
    Create enhanced features by combining TF-IDF with skill presence indicators.
    
    Args:
        texts (List[str]): List of texts
        skills_list (List[List[str]]): List of skills for each text
        
    Returns:
        np.ndarray: Enhanced feature matrix
    """
    # Create base vectorizer
    vectorizer = TextVectorizer()
    tfidf_features = vectorizer.fit_transform(texts)
    
    # Create skill presence features
    all_unique_skills = list(set([skill for skills in skills_list for skill in skills]))
    skill_features = []
    
    for skills in skills_list:
        skill_vector = [1 if skill in skills else 0 for skill in all_unique_skills]
        skill_features.append(skill_vector)
    
    skill_features = np.array(skill_features)
    
    # Combine features
    enhanced_features = np.hstack([tfidf_features, skill_features])
    
    return enhanced_features


def analyze_feature_importance(vectorizer: TextVectorizer, texts: List[str], 
                             labels: List[str] = None) -> Dict[str, List[Tuple[str, float]]]:
    """
    Analyze feature importance by category if labels are provided.
    
    Args:
        vectorizer (TextVectorizer): Fitted vectorizer
        texts (List[str]): List of texts
        labels (List[str]): Category labels for texts
        
    Returns:
        Dict[str, List[Tuple[str, float]]]: Dictionary mapping categories to feature importance
    """
    if labels is None:
        return {'overall': vectorizer.get_feature_importance()}
    
    # Group texts by category
    category_texts = {}
    for text, label in zip(texts, labels):
        if label not in category_texts:
            category_texts[label] = []
        category_texts[label].append(text)
    
    # Analyze each category
    category_importance = {}
    for category, cat_texts in category_texts.items():
        # Create category-specific vectorizer
        cat_vectorizer = TextVectorizer()
        cat_vectorizer.fit_transform(cat_texts)
        category_importance[category] = cat_vectorizer.get_feature_importance()
    
    return category_importance


if __name__ == "__main__":
    # Example usage
    sample_texts = [
        "Experienced Data Scientist with Python, Machine Learning, and SQL skills",
        "Software Developer skilled in Java, JavaScript, and React",
        "Business Analyst with expertise in SQL, Excel, and Tableau",
        "DevOps Engineer with Docker, Kubernetes, and AWS experience"
    ]
    
    # Create vectorizer
    vectorizer = TextVectorizer()
    
    # Fit and transform
    tfidf_matrix = vectorizer.fit_transform(sample_texts)
    
    print(f"Vocabulary size: {vectorizer.get_vocabulary_size()}")
    print(f"Feature matrix shape: {tfidf_matrix.shape}")
    
    # Get top features
    top_features = vectorizer.get_feature_importance(top_n=5)
    print("Top features:", top_features)
    
    # Calculate similarity matrix
    similarity_matrix = vectorizer.get_document_similarity_matrix(tfidf_matrix)
    print("Similarity matrix:")
    print(similarity_matrix)
    
    # Advanced vectorization with topics
    advanced_vectorizer = AdvancedVectorizer(n_topics=2)
    advanced_vectorizer.fit_transform(sample_texts)
    advanced_vectorizer.fit_lda(tfidf_matrix)
    
    print("\nTopic words:")
    for topic_id in range(2):
        topic_words = advanced_vectorizer.get_topic_words(topic_id, top_n=5)
        print(f"Topic {topic_id}: {topic_words}")
