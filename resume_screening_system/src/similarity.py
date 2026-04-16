"""
Similarity Calculation Module for Resume Screening System

This module handles similarity calculations between resumes and job descriptions
using various similarity metrics and scoring approaches.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.metrics import jaccard_score
from typing import List, Dict, Tuple, Optional
import itertools

class SimilarityCalculator:
    """
    A comprehensive similarity calculator for resume-job matching.
    """
    
    def __init__(self):
        """Initialize the similarity calculator."""
        self.similarity_weights = {
            'cosine': 0.6,
            'skills': 0.3,
            'experience': 0.1
        }
    
    def calculate_cosine_similarity(self, resume_vectors: np.ndarray, 
                                 job_vectors: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity between resume and job vectors.
        
        Args:
            resume_vectors (np.ndarray): TF-IDF vectors for resumes
            job_vectors (np.ndarray): TF-IDF vectors for job descriptions
            
        Returns:
            np.ndarray: Cosine similarity matrix
        """
        return cosine_similarity(resume_vectors, job_vectors)
    
    def calculate_euclidean_similarity(self, resume_vectors: np.ndarray, 
                                    job_vectors: np.ndarray) -> np.ndarray:
        """
        Calculate Euclidean similarity (converted to similarity score).
        
        Args:
            resume_vectors (np.ndarray): TF-IDF vectors for resumes
            job_vectors (np.ndarray): TF-IDF vectors for job descriptions
            
        Returns:
            np.ndarray: Euclidean similarity matrix
        """
        distances = euclidean_distances(resume_vectors, job_vectors)
        # Convert distances to similarities (higher = more similar)
        max_dist = np.max(distances)
        similarities = 1 - (distances / max_dist)
        return similarities
    
    def calculate_jaccard_similarity(self, resume_skills: List[List[str]], 
                                  job_skills: List[List[str]]) -> np.ndarray:
        """
        Calculate Jaccard similarity between skill sets.
        
        Args:
            resume_skills (List[List[str]]): Skills for each resume
            job_skills (List[List[str]]): Skills for each job
            
        Returns:
            np.ndarray: Jaccard similarity matrix
        """
        n_resumes = len(resume_skills)
        n_jobs = len(job_skills)
        
        similarity_matrix = np.zeros((n_resumes, n_jobs))
        
        for i, resume_skill_set in enumerate(resume_skills):
            for j, job_skill_set in enumerate(job_skills):
                # Convert to sets
                resume_set = set(resume_skill_set)
                job_set = set(job_skill_set)
                
                # Calculate Jaccard similarity
                intersection = len(resume_set.intersection(job_set))
                union = len(resume_set.union(job_set))
                
                if union > 0:
                    similarity_matrix[i][j] = intersection / union
                else:
                    similarity_matrix[i][j] = 0.0
        
        return similarity_matrix
    
    def calculate_skill_overlap_score(self, resume_skills: List[List[str]], 
                                    job_skills: List[List[str]]) -> np.ndarray:
        """
        Calculate skill overlap score with weighting for important skills.
        
        Args:
            resume_skills (List[List[str]]): Skills for each resume
            job_skills (List[List[str]]): Skills for each job
            
        Returns:
            np.ndarray: Skill overlap score matrix
        """
        n_resumes = len(resume_skills)
        n_jobs = len(job_skills)
        
        score_matrix = np.zeros((n_resumes, n_jobs))
        
        for i, resume_skill_set in enumerate(resume_skills):
            for j, job_skill_set in enumerate(job_skills):
                resume_set = set(resume_skill_set)
                job_set = set(job_skill_set)
                
                # Calculate overlap ratio (resume skills / required skills)
                if len(job_set) > 0:
                    overlap = len(resume_set.intersection(job_set))
                    score_matrix[i][j] = overlap / len(job_set)
                else:
                    score_matrix[i][j] = 0.0
        
        return score_matrix
    
    def calculate_experience_match_score(self, resume_experience: List[float], 
                                       job_requirements: List[float]) -> np.ndarray:
        """
        Calculate experience match score based on years of experience.
        
        Args:
            resume_experience (List[float]): Years of experience for each resume
            job_requirements (List[float]): Required years of experience for each job
            
        Returns:
            np.ndarray: Experience match score matrix
        """
        n_resumes = len(resume_experience)
        n_jobs = len(job_requirements)
        
        score_matrix = np.zeros((n_resumes, n_jobs))
        
        for i, exp_years in enumerate(resume_experience):
            for j, req_years in enumerate(job_requirements):
                if req_years == 0:
                    score_matrix[i][j] = 1.0  # No experience requirement
                elif exp_years >= req_years:
                    # Bonus for exceeding requirements
                    score_matrix[i][j] = min(1.0, 1.0 + (exp_years - req_years) * 0.1)
                else:
                    # Penalty for not meeting requirements
                    score_matrix[i][j] = exp_years / req_years
        
        return score_matrix
    
    def calculate_weighted_similarity(self, cosine_scores: np.ndarray, 
                                   skill_scores: np.ndarray, 
                                   experience_scores: np.ndarray) -> np.ndarray:
        """
        Calculate weighted combination of different similarity scores.
        
        Args:
            cosine_scores (np.ndarray): Cosine similarity scores
            skill_scores (np.ndarray): Skill similarity scores
            experience_scores (np.ndarray): Experience match scores
            
        Returns:
            np.ndarray: Weighted similarity scores
        """
        weighted_score = (
            self.similarity_weights['cosine'] * cosine_scores +
            self.similarity_weights['skills'] * skill_scores +
            self.similarity_weights['experience'] * experience_scores
        )
        
        return weighted_score
    
    def calculate_comprehensive_similarity(self, 
                                         resume_vectors: np.ndarray,
                                         job_vectors: np.ndarray,
                                         resume_skills: List[List[str]],
                                         job_skills: List[List[str]],
                                         resume_experience: List[float] = None,
                                         job_requirements: List[float] = None) -> Dict[str, np.ndarray]:
        """
        Calculate comprehensive similarity using multiple metrics.
        
        Args:
            resume_vectors (np.ndarray): TF-IDF vectors for resumes
            job_vectors (np.ndarray): TF-IDF vectors for job descriptions
            resume_skills (List[List[str]]): Skills for each resume
            job_skills (List[List[str]]): Skills for each job
            resume_experience (List[float]): Years of experience for resumes
            job_requirements (List[float]): Required experience for jobs
            
        Returns:
            Dict[str, np.ndarray]: Dictionary of different similarity scores
        """
        similarities = {}
        
        # Text-based similarities
        similarities['cosine'] = self.calculate_cosine_similarity(resume_vectors, job_vectors)
        similarities['euclidean'] = self.calculate_euclidean_similarity(resume_vectors, job_vectors)
        
        # Skill-based similarities
        similarities['jaccard'] = self.calculate_jaccard_similarity(resume_skills, job_skills)
        similarities['skill_overlap'] = self.calculate_skill_overlap_score(resume_skills, job_skills)
        
        # Experience-based similarities
        if resume_experience is not None and job_requirements is not None:
            similarities['experience'] = self.calculate_experience_match_score(
                resume_experience, job_requirements
            )
        else:
            similarities['experience'] = np.ones((len(resume_skills), len(job_skills)))
        
        # Weighted combination
        similarities['weighted'] = self.calculate_weighted_similarity(
            similarities['cosine'],
            similarities['skill_overlap'],
            similarities['experience']
        )
        
        return similarities
    
    def get_top_matches(self, similarity_matrix: np.ndarray, 
                       resume_names: List[str] = None,
                       job_names: List[str] = None,
                       top_k: int = 5) -> List[Dict]:
        """
        Get top matches for each resume or job.
        
        Args:
            similarity_matrix (np.ndarray): Similarity matrix
            resume_names (List[str]): Names of resumes
            job_names (List[str]): Names of jobs
            top_k (int): Number of top matches to return
            
        Returns:
            List[Dict]: List of top matches for each resume
        """
        if resume_names is None:
            resume_names = [f"Resume_{i}" for i in range(similarity_matrix.shape[0])]
        
        if job_names is None:
            job_names = [f"Job_{i}" for i in range(similarity_matrix.shape[1])]
        
        top_matches = []
        
        for i, resume_name in enumerate(resume_names):
            # Get top k job matches for this resume
            job_scores = similarity_matrix[i]
            top_indices = np.argsort(job_scores)[::-1][:top_k]
            
            matches = []
            for job_idx in top_indices:
                matches.append({
                    'job_name': job_names[job_idx],
                    'job_index': job_idx,
                    'similarity_score': job_scores[job_idx]
                })
            
            top_matches.append({
                'resume_name': resume_name,
                'resume_index': i,
                'matches': matches
            })
        
        return top_matches
    
    def calculate_similarity_statistics(self, similarity_matrix: np.ndarray) -> Dict[str, float]:
        """
        Calculate statistics for similarity matrix.
        
        Args:
            similarity_matrix (np.ndarray): Similarity matrix
            
        Returns:
            Dict[str, float]: Statistics dictionary
        """
        stats = {
            'mean_similarity': np.mean(similarity_matrix),
            'std_similarity': np.std(similarity_matrix),
            'min_similarity': np.min(similarity_matrix),
            'max_similarity': np.max(similarity_matrix),
            'median_similarity': np.median(similarity_matrix)
        }
        
        # Calculate percentage of high matches (>0.7)
        high_matches = np.sum(similarity_matrix > 0.7) / similarity_matrix.size
        stats['high_match_percentage'] = high_matches
        
        return stats


class AdvancedSimilarityCalculator(SimilarityCalculator):
    """
    Advanced similarity calculator with additional features.
    """
    
    def __init__(self):
        """Initialize advanced similarity calculator."""
        super().__init__()
        self.skill_weights = self._create_skill_weights()
    
    def _create_skill_weights(self) -> Dict[str, float]:
        """
        Create weights for different skill categories.
        
        Returns:
            Dict[str, float]: Skill category weights
        """
        return {
            'programming_languages': 1.0,
            'machine_learning': 1.2,
            'cloud_platforms': 1.1,
            'databases': 0.9,
            'devops_tools': 0.8,
            'web_technologies': 0.8,
            'data_tools': 0.7,
            'methodologies': 0.6,
            'soft_skills': 0.4,
            'business_skills': 0.5
        }
    
    def calculate_weighted_skill_similarity(self, 
                                          resume_skills: List[List[str]],
                                          job_skills: List[List[str]],
                                          skill_categories: Dict[str, List[str]]) -> np.ndarray:
        """
        Calculate weighted skill similarity based on skill categories.
        
        Args:
            resume_skills (List[List[str]]): Skills for each resume
            job_skills (List[List[str]]): Skills for each job
            skill_categories (Dict[str, List[str]]): Skills categorized by type
            
        Returns:
            np.ndarray: Weighted skill similarity matrix
        """
        n_resumes = len(resume_skills)
        n_jobs = len(job_skills)
        
        similarity_matrix = np.zeros((n_resumes, n_jobs))
        
        for i, resume_skill_set in enumerate(resume_skills):
            for j, job_skill_set in enumerate(job_skills):
                resume_set = set(resume_skill_set)
                job_set = set(job_skill_set)
                
                weighted_score = 0.0
                total_weight = 0.0
                
                for category, category_skills in skill_categories.items():
                    category_weight = self.skill_weights.get(category, 1.0)
                    
                    # Calculate overlap in this category
                    resume_category_skills = resume_set.intersection(set(category_skills))
                    job_category_skills = job_set.intersection(set(category_skills))
                    
                    if len(job_category_skills) > 0:
                        overlap = len(resume_category_skills) / len(job_category_skills)
                        weighted_score += overlap * category_weight
                        total_weight += category_weight
                
                if total_weight > 0:
                    similarity_matrix[i][j] = weighted_score / total_weight
                else:
                    similarity_matrix[i][j] = 0.0
        
        return similarity_matrix
    
    def calculate_semantic_similarity(self, 
                                    resume_texts: List[str],
                                    job_texts: List[str]) -> np.ndarray:
        """
        Calculate semantic similarity using word embeddings (placeholder).
        
        Args:
            resume_texts (List[str]): Resume texts
            job_texts (List[str]): Job description texts
            
        Returns:
            np.ndarray: Semantic similarity matrix
        """
        # This is a placeholder for semantic similarity
        # In practice, you would use word embeddings like Word2Vec, GloVe, or BERT
        
        # For now, return cosine similarity as a proxy
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        
        all_texts = resume_texts + job_texts
        
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        
        resume_vectors = tfidf_matrix[:len(resume_texts)]
        job_vectors = tfidf_matrix[len(resume_texts):]
        
        return cosine_similarity(resume_vectors, job_vectors)


# Utility functions
def normalize_similarity_scores(scores: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize similarity scores to a standard range.
    
    Args:
        scores (np.ndarray): Similarity scores
        method (str): Normalization method ('minmax', 'zscore')
        
    Returns:
        np.ndarray: Normalized scores
    """
    if method == 'minmax':
        min_score = np.min(scores)
        max_score = np.max(scores)
        if max_score > min_score:
            return (scores - min_score) / (max_score - min_score)
        else:
            return scores
    elif method == 'zscore':
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        if std_score > 0:
            return (scores - mean_score) / std_score
        else:
            return scores
    else:
        return scores


def create_similarity_heatmap_data(similarity_matrix: np.ndarray, 
                                 resume_names: List[str],
                                 job_names: List[str]) -> Dict:
    """
    Create data for similarity heatmap visualization.
    
    Args:
        similarity_matrix (np.ndarray): Similarity matrix
        resume_names (List[str]): Resume names
        job_names (List[str]): Job names
        
    Returns:
        Dict: Data for heatmap visualization
    """
    return {
        'z': similarity_matrix.tolist(),
        'x': job_names,
        'y': resume_names,
        'type': 'heatmap',
        'colorscale': 'Viridis'
    }


if __name__ == "__main__":
    # Example usage
    calculator = SimilarityCalculator()
    
    # Sample data
    resume_vectors = np.random.rand(3, 100)  # 3 resumes, 100 features
    job_vectors = np.random.rand(2, 100)     # 2 jobs, 100 features
    
    resume_skills = [['python', 'ml', 'sql'], ['java', 'react'], ['aws', 'docker']]
    job_skills = [['python', 'ml'], ['java', 'aws']]
    
    resume_experience = [5.0, 3.0, 4.0]
    job_requirements = [4.0, 3.0]
    
    # Calculate similarities
    similarities = calculator.calculate_comprehensive_similarity(
        resume_vectors, job_vectors, resume_skills, job_skills,
        resume_experience, job_requirements
    )
    
    print("Similarity scores:")
    for metric, scores in similarities.items():
        print(f"{metric}:")
        print(scores)
        print()
    
    # Get top matches
    top_matches = calculator.get_top_matches(
        similarities['weighted'],
        resume_names=['John', 'Sarah', 'Mike'],
        job_names=['Data Scientist', 'Software Engineer'],
        top_k=2
    )
    
    print("Top matches:")
    for match in top_matches:
        print(f"{match['resume_name']}:")
        for m in match['matches']:
            print(f"  {m['job_name']}: {m['similarity_score']:.3f}")
        print()
