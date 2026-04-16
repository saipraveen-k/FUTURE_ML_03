"""
Ranking Module for Resume Screening System

This module handles candidate ranking based on similarity scores,
skill matches, and other relevant factors.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import json
from datetime import datetime

class CandidateRanker:
    """
    A comprehensive candidate ranking system.
    """
    
    def __init__(self):
        """Initialize the candidate ranker."""
        self.ranking_weights = {
            'similarity_score': 0.5,
            'skill_match': 0.3,
            'experience_match': 0.15,
            'skill_diversity': 0.05
        }
        
        self.candidate_data = None
        self.ranking_results = None
    
    def calculate_skill_diversity_score(self, skills: List[str]) -> float:
        """
        Calculate skill diversity score based on skill categories.
        
        Args:
            skills (List[str]): List of skills
            
        Returns:
            float: Skill diversity score (0-1)
        """
        if not skills:
            return 0.0
        
        # Define skill categories
        categories = {
            'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'go', 'rust'],
            'data_science': ['machine learning', 'ml', 'deep learning', 'nlp', 'tensorflow', 'pytorch'],
            'databases': ['sql', 'mysql', 'postgresql', 'mongodb', 'redis'],
            'cloud': ['aws', 'azure', 'google cloud', 'gcp'],
            'web': ['react', 'angular', 'vue', 'node.js', 'django', 'flask'],
            'devops': ['docker', 'kubernetes', 'jenkins', 'ci/cd'],
            'tools': ['git', 'tableau', 'power bi', 'excel']
        }
        
        # Count categories represented
        skill_set = set([skill.lower() for skill in skills])
        categories_represented = 0
        
        for category, category_skills in categories.items():
            if any(cat_skill in skill_set for cat_skill in category_skills):
                categories_represented += 1
        
        # Normalize by total categories
        diversity_score = categories_represented / len(categories)
        
        return diversity_score
    
    def calculate_comprehensive_score(self, 
                                    similarity_score: float,
                                    skill_match_score: float,
                                    experience_match_score: float,
                                    skill_diversity_score: float) -> float:
        """
        Calculate comprehensive ranking score.
        
        Args:
            similarity_score (float): Text similarity score
            skill_match_score (float): Skill match score
            experience_match_score (float): Experience match score
            skill_diversity_score (float): Skill diversity score
            
        Returns:
            float: Comprehensive score (0-1)
        """
        score = (
            self.ranking_weights['similarity_score'] * similarity_score +
            self.ranking_weights['skill_match'] * skill_match_score +
            self.ranking_weights['experience_match'] * experience_match_score +
            self.ranking_weights['skill_diversity'] * skill_diversity_score
        )
        
        return min(1.0, score)  # Cap at 1.0
    
    def rank_candidates_for_job(self, 
                               candidates_data: List[Dict],
                               job_data: Dict,
                               similarity_scores: np.ndarray,
                               skill_match_scores: np.ndarray,
                               experience_match_scores: np.ndarray) -> List[Dict]:
        """
        Rank candidates for a specific job.
        
        Args:
            candidates_data (List[Dict]): List of candidate data
            job_data (Dict): Job description data
            similarity_scores (np.ndarray): Similarity scores for all candidates
            skill_match_scores (np.ndarray): Skill match scores for all candidates
            experience_match_scores (np.ndarray): Experience match scores for all candidates
            
        Returns:
            List[Dict]: Ranked candidates with scores
        """
        ranked_candidates = []
        
        for i, candidate in enumerate(candidates_data):
            # Extract candidate skills
            candidate_skills = candidate.get('extracted_skills', [])
            
            # Calculate skill diversity
            skill_diversity = self.calculate_skill_diversity_score(candidate_skills)
            
            # Calculate comprehensive score
            comprehensive_score = self.calculate_comprehensive_score(
                similarity_score=similarity_scores[i],
                skill_match_score=skill_match_scores[i],
                experience_match_score=experience_match_scores[i],
                skill_diversity_score=skill_diversity
            )
            
            # Create candidate ranking data
            ranked_candidate = {
                'candidate_id': candidate.get('candidate_id', i),
                'candidate_name': candidate.get('candidate_name', f'Candidate_{i}'),
                'email': candidate.get('email', ''),
                'phone': candidate.get('phone', ''),
                'experience_years': candidate.get('experience_years', 0),
                'similarity_score': similarity_scores[i],
                'skill_match_score': skill_match_scores[i],
                'experience_match_score': experience_match_scores[i],
                'skill_diversity_score': skill_diversity,
                'comprehensive_score': comprehensive_score,
                'extracted_skills': candidate_skills,
                'missing_skills': candidate.get('missing_skills', []),
                'job_id': job_data.get('job_id', ''),
                'job_title': job_data.get('job_title', ''),
                'ranking_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            ranked_candidates.append(ranked_candidate)
        
        # Sort by comprehensive score (descending)
        ranked_candidates.sort(key=lambda x: x['comprehensive_score'], reverse=True)
        
        # Add rank positions
        for rank, candidate in enumerate(ranked_candidates, 1):
            candidate['rank'] = rank
        
        return ranked_candidates
    
    def rank_all_candidates(self, 
                           candidates_data: List[Dict],
                           jobs_data: List[Dict],
                           similarity_matrix: np.ndarray,
                           skill_match_matrix: np.ndarray,
                           experience_match_matrix: np.ndarray) -> Dict[str, List[Dict]]:
        """
        Rank candidates for all jobs.
        
        Args:
            candidates_data (List[Dict]): List of all candidate data
            jobs_data (List[Dict]): List of all job data
            similarity_matrix (np.ndarray): Similarity matrix (candidates x jobs)
            skill_match_matrix (np.ndarray): Skill match matrix (candidates x jobs)
            experience_match_matrix (np.ndarray): Experience match matrix (candidates x jobs)
            
        Returns:
            Dict[str, List[Dict]]: Dictionary mapping job titles to ranked candidates
        """
        all_rankings = {}
        
        for j, job in enumerate(jobs_data):
            job_title = job.get('job_title', f'Job_{j}')
            
            # Extract scores for this job
            job_similarity_scores = similarity_matrix[:, j]
            job_skill_scores = skill_match_matrix[:, j]
            job_experience_scores = experience_match_matrix[:, j]
            
            # Add missing skills to candidate data
            for i, candidate in enumerate(candidates_data):
                job_skills = job.get('required_skills', '').split(',')
                candidate_skills = candidate.get('extracted_skills', [])
                missing_skills = list(set(job_skills) - set(candidate_skills))
                candidate['missing_skills'] = missing_skills
            
            # Rank candidates for this job
            ranked_candidates = self.rank_candidates_for_job(
                candidates_data=candidates_data,
                job_data=job,
                similarity_scores=job_similarity_scores,
                skill_match_scores=job_skill_scores,
                experience_match_scores=job_experience_scores
            )
            
            all_rankings[job_title] = ranked_candidates
        
        self.ranking_results = all_rankings
        return all_rankings
    
    def get_top_candidates(self, job_title: str, top_n: int = 5) -> List[Dict]:
        """
        Get top N candidates for a specific job.
        
        Args:
            job_title (str): Job title
            top_n (int): Number of top candidates to return
            
        Returns:
            List[Dict]: Top N candidates
        """
        if self.ranking_results is None:
            raise ValueError("No ranking results available. Run rank_all_candidates first.")
        
        if job_title not in self.ranking_results:
            raise ValueError(f"Job title '{job_title}' not found in rankings.")
        
        return self.ranking_results[job_title][:top_n]
    
    def get_candidate_summary(self, candidate_id: int) -> Dict:
        """
        Get summary for a specific candidate across all jobs.
        
        Args:
            candidate_id (int): Candidate ID
            
        Returns:
            Dict: Candidate summary
        """
        if self.ranking_results is None:
            raise ValueError("No ranking results available. Run rank_all_candidates first.")
        
        candidate_jobs = []
        
        for job_title, candidates in self.ranking_results.items():
            for candidate in candidates:
                if candidate['candidate_id'] == candidate_id:
                    candidate_jobs.append({
                        'job_title': job_title,
                        'rank': candidate['rank'],
                        'comprehensive_score': candidate['comprehensive_score'],
                        'similarity_score': candidate['similarity_score'],
                        'skill_match_score': candidate['skill_match_score'],
                        'missing_skills': candidate['missing_skills']
                    })
        
        if not candidate_jobs:
            return {}
        
        # Sort by score
        candidate_jobs.sort(key=lambda x: x['comprehensive_score'], reverse=True)
        
        return {
            'candidate_id': candidate_id,
            'candidate_name': candidate_jobs[0].get('candidate_name', ''),
            'total_jobs_applied': len(candidate_jobs),
            'best_job': candidate_jobs[0]['job_title'],
            'best_rank': candidate_jobs[0]['rank'],
            'best_score': candidate_jobs[0]['comprehensive_score'],
            'job_applications': candidate_jobs
        }
    
    def generate_ranking_report(self, output_file: str) -> None:
        """
        Generate comprehensive ranking report.
        
        Args:
            output_file (str): Output file path
        """
        if self.ranking_results is None:
            raise ValueError("No ranking results available. Run rank_all_candidates first.")
        
        report = {
            'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'ranking_weights': self.ranking_weights,
            'total_jobs': len(self.ranking_results),
            'job_rankings': {}
        }
        
        for job_title, candidates in self.ranking_results.items():
            report['job_rankings'][job_title] = {
                'total_candidates': len(candidates),
                'top_candidates': candidates[:5],
                'statistics': {
                    'avg_score': np.mean([c['comprehensive_score'] for c in candidates]),
                    'max_score': max([c['comprehensive_score'] for c in candidates]),
                    'min_score': min([c['comprehensive_score'] for c in candidates])
                }
            }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
    
    def export_rankings_to_csv(self, output_file: str) -> None:
        """
        Export rankings to CSV file.
        
        Args:
            output_file (str): Output CSV file path
        """
        if self.ranking_results is None:
            raise ValueError("No ranking results available. Run rank_all_candidates first.")
        
        all_candidates = []
        
        for job_title, candidates in self.ranking_results.items():
            for candidate in candidates:
                candidate_row = {
                    'job_title': job_title,
                    'rank': candidate['rank'],
                    'candidate_id': candidate['candidate_id'],
                    'candidate_name': candidate['candidate_name'],
                    'email': candidate['email'],
                    'phone': candidate['phone'],
                    'experience_years': candidate['experience_years'],
                    'similarity_score': candidate['similarity_score'],
                    'skill_match_score': candidate['skill_match_score'],
                    'experience_match_score': candidate['experience_match_score'],
                    'skill_diversity_score': candidate['skill_diversity_score'],
                    'comprehensive_score': candidate['comprehensive_score'],
                    'extracted_skills': ', '.join(candidate['extracted_skills']),
                    'missing_skills': ', '.join(candidate['missing_skills'])
                }
                all_candidates.append(candidate_row)
        
        df = pd.DataFrame(all_candidates)
        df.to_csv(output_file, index=False)


class AdvancedRanker(CandidateRanker):
    """
    Advanced ranking system with additional features.
    """
    
    def __init__(self):
        """Initialize advanced ranker."""
        super().__init__()
        self.skill_importance_weights = self._create_skill_importance_weights()
    
    def _create_skill_importance_weights(self) -> Dict[str, float]:
        """
        Create importance weights for different skills.
        
        Returns:
            Dict[str, float]: Skill importance weights
        """
        return {
            # High importance skills
            'python': 1.2, 'machine learning': 1.3, 'tensorflow': 1.2, 'pytorch': 1.2,
            'aws': 1.1, 'azure': 1.1, 'docker': 1.1, 'kubernetes': 1.1,
            
            # Medium importance skills
            'sql': 1.0, 'java': 1.0, 'javascript': 1.0, 'react': 1.0,
            'tableau': 1.0, 'power bi': 1.0, 'excel': 0.9,
            
            # Lower importance skills
            'html': 0.8, 'css': 0.8, 'git': 0.9, 'linux': 0.9
        }
    
    def calculate_weighted_skill_score(self, candidate_skills: List[str], 
                                     job_skills: List[str]) -> float:
        """
        Calculate weighted skill match score.
        
        Args:
            candidate_skills (List[str]): Candidate's skills
            job_skills (List[str]): Required job skills
            
        Returns:
            float: Weighted skill match score
        """
        if not job_skills:
            return 1.0
        
        candidate_set = set([skill.lower() for skill in candidate_skills])
        job_set = set([skill.lower() for skill in job_skills])
        
        weighted_score = 0.0
        total_weight = 0.0
        
        for skill in job_set:
            skill_weight = self.skill_importance_weights.get(skill, 1.0)
            total_weight += skill_weight
            
            if skill in candidate_set:
                weighted_score += skill_weight
        
        if total_weight > 0:
            return weighted_score / total_weight
        else:
            return 0.0
    
    def calculate_experience_bonus(self, candidate_experience: float, 
                                 required_experience: float) -> float:
        """
        Calculate experience bonus/penalty.
        
        Args:
            candidate_experience (float): Candidate's years of experience
            required_experience (float): Required years of experience
            
        Returns:
            float: Experience bonus/penalty score
        """
        if required_experience == 0:
            return 1.0
        
        ratio = candidate_experience / required_experience
        
        if ratio >= 1.5:
            return 1.2  # Significant bonus for over-qualification
        elif ratio >= 1.0:
            return 1.0 + (ratio - 1.0) * 0.2  # Small bonus for meeting/exceeding
        elif ratio >= 0.8:
            return ratio  # Proportional score for close matches
        else:
            return ratio * 0.8  # Penalty for under-qualification
    
    def rank_with_advanced_scoring(self, 
                                 candidates_data: List[Dict],
                                 jobs_data: List[Dict],
                                 similarity_matrix: np.ndarray,
                                 skill_match_matrix: np.ndarray,
                                 experience_match_matrix: np.ndarray) -> Dict[str, List[Dict]]:
        """
        Rank candidates with advanced scoring methods.
        
        Args:
            candidates_data (List[Dict]): List of candidate data
            jobs_data (List[Dict]): List of job data
            similarity_matrix (np.ndarray): Similarity matrix
            skill_match_matrix (np.ndarray): Skill match matrix
            experience_match_matrix (np.ndarray): Experience match matrix
            
        Returns:
            Dict[str, List[Dict]]: Advanced ranking results
        """
        # Update ranking weights for advanced scoring
        self.ranking_weights = {
            'similarity_score': 0.4,
            'skill_match': 0.4,
            'experience_match': 0.15,
            'skill_diversity': 0.05
        }
        
        return self.rank_all_candidates(
            candidates_data, jobs_data, 
            similarity_matrix, skill_match_matrix, 
            experience_match_matrix
        )


# Utility functions
def create_ranking_summary_table(rankings: Dict[str, List[Dict]]) -> pd.DataFrame:
    """
    Create summary table of rankings.
    
    Args:
        rankings (Dict[str, List[Dict]]): Ranking results
        
    Returns:
        pd.DataFrame: Summary table
    """
    summary_data = []
    
    for job_title, candidates in rankings.items():
        top_candidate = candidates[0] if candidates else {}
        
        summary_data.append({
            'job_title': job_title,
            'total_candidates': len(candidates),
            'top_candidate': top_candidate.get('candidate_name', ''),
            'top_score': top_candidate.get('comprehensive_score', 0),
            'avg_score': np.mean([c['comprehensive_score'] for c in candidates]) if candidates else 0,
            'high_score_candidates': len([c for c in candidates if c['comprehensive_score'] > 0.7])
        })
    
    return pd.DataFrame(summary_data)


def filter_candidates_by_score(rankings: Dict[str, List[Dict]], 
                              min_score: float = 0.5) -> Dict[str, List[Dict]]:
    """
    Filter candidates by minimum score threshold.
    
    Args:
        rankings (Dict[str, List[Dict]]): Ranking results
        min_score (float): Minimum score threshold
        
    Returns:
        Dict[str, List[Dict]]: Filtered rankings
    """
    filtered_rankings = {}
    
    for job_title, candidates in rankings.items():
        filtered_candidates = [c for c in candidates if c['comprehensive_score'] >= min_score]
        filtered_rankings[job_title] = filtered_candidates
    
    return filtered_rankings


if __name__ == "__main__":
    # Example usage
    ranker = CandidateRanker()
    
    # Sample data
    candidates = [
        {'candidate_id': 1, 'candidate_name': 'John', 'email': 'john@email.com', 
         'experience_years': 5, 'extracted_skills': ['python', 'ml', 'sql']},
        {'candidate_id': 2, 'candidate_name': 'Sarah', 'email': 'sarah@email.com', 
         'experience_years': 3, 'extracted_skills': ['java', 'react']}
    ]
    
    jobs = [
        {'job_id': 1, 'job_title': 'Data Scientist', 'required_skills': 'python,ml,sql'},
        {'job_id': 2, 'job_title': 'Software Engineer', 'required_skills': 'java,react'}
    ]
    
    # Sample scores
    similarity_matrix = np.array([[0.8, 0.3], [0.4, 0.9]])
    skill_match_matrix = np.array([[0.9, 0.2], [0.3, 0.8]])
    experience_match_matrix = np.array([[1.0, 0.8], [0.6, 1.0]])
    
    # Rank candidates
    rankings = ranker.rank_all_candidates(
        candidates, jobs, similarity_matrix, skill_match_matrix, experience_match_matrix
    )
    
    print("Ranking results:")
    for job_title, ranked_candidates in rankings.items():
        print(f"\n{job_title}:")
        for candidate in ranked_candidates[:3]:
            print(f"  {candidate['rank']}. {candidate['candidate_name']} - Score: {candidate['comprehensive_score']:.3f}")
    
    # Export to CSV
    ranker.export_rankings_to_csv('test_rankings.csv')
    print("\nRankings exported to test_rankings.csv")
