"""
Evaluation Module for Resume Screening System

This module handles evaluation of the screening system performance
and provides insights into candidate-job matching effectiveness.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import os
import json
from datetime import datetime
from advanced_visualizations import AdvancedVisualizer
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

class SystemEvaluator:
    """
    Comprehensive evaluation system for resume screening.
    """
    
    def __init__(self):
        """Initialize the system evaluator."""
        self.evaluation_results = {}
        self.visualization_dir = "outputs/visualizations"
        
        # Create visualization directory if it doesn't exist
        os.makedirs(self.visualization_dir, exist_ok=True)
    
    def calculate_skill_coverage_metrics(self, 
                                       candidates_skills: List[List[str]],
                                       jobs_skills: List[List[str]]) -> Dict[str, float]:
        """
        Calculate skill coverage metrics across all candidates and jobs.
        
        Args:
            candidates_skills (List[List[str]]): Skills for each candidate
            jobs_skills (List[List[str]]): Skills required for each job
            
        Returns:
            Dict[str, float]: Skill coverage metrics
        """
        metrics = {}
        
        # Flatten all skills
        all_candidate_skills = set([skill.lower() for skills in candidates_skills for skill in skills])
        all_job_skills = set([skill.lower() for skills in jobs_skills for skill in skills])
        
        # Overall skill coverage
        covered_skills = all_candidate_skills.intersection(all_job_skills)
        uncovered_skills = all_job_skills - all_candidate_skills
        
        metrics['total_job_skills'] = len(all_job_skills)
        metrics['total_candidate_skills'] = len(all_candidate_skills)
        metrics['covered_skills'] = len(covered_skills)
        metrics['uncovered_skills'] = len(uncovered_skills)
        metrics['skill_coverage_rate'] = len(covered_skills) / len(all_job_skills) if all_job_skills else 0
        
        # Calculate skill frequency
        skill_freq = {}
        for skills in candidates_skills:
            for skill in skills:
                skill_freq[skill.lower()] = skill_freq.get(skill.lower(), 0) + 1
        
        # Most common skills
        if skill_freq:
            sorted_skills = sorted(skill_freq.items(), key=lambda x: x[1], reverse=True)
            metrics['top_5_skills'] = sorted_skills[:5]
        else:
            metrics['top_5_skills'] = []
        
        return metrics
    
    def calculate_ranking_quality_metrics(self, 
                                        rankings: Dict[str, List[Dict]]) -> Dict[str, float]:
        """
        Calculate metrics to assess ranking quality.
        
        Args:
            rankings (Dict[str, List[Dict]]): Ranking results
            
        Returns:
            Dict[str, float]: Ranking quality metrics
        """
        metrics = {}
        
        all_scores = []
        all_ranks = []
        
        for job_title, candidates in rankings.items():
            job_scores = [c['comprehensive_score'] for c in candidates]
            all_scores.extend(job_scores)
            all_ranks.extend(range(1, len(candidates) + 1))
        
        if all_scores:
            metrics['mean_score'] = np.mean(all_scores)
            metrics['std_score'] = np.std(all_scores)
            metrics['min_score'] = np.min(all_scores)
            metrics['max_score'] = np.max(all_scores)
            metrics['score_range'] = metrics['max_score'] - metrics['min_score']
            
            # Score distribution
            high_scores = len([s for s in all_scores if s > 0.7])
            medium_scores = len([s for s in all_scores if 0.4 <= s <= 0.7])
            low_scores = len([s for s in all_scores if s < 0.4])
            
            metrics['high_score_percentage'] = high_scores / len(all_scores)
            metrics['medium_score_percentage'] = medium_scores / len(all_scores)
            metrics['low_score_percentage'] = low_scores / len(all_scores)
        else:
            metrics.update({
                'mean_score': 0, 'std_score': 0, 'min_score': 0, 'max_score': 0,
                'score_range': 0, 'high_score_percentage': 0, 'medium_score_percentage': 0,
                'low_score_percentage': 0
            })
        
        return metrics
    
    def calculate_skill_gap_analysis(self, 
                                   candidates_skills: List[List[str]],
                                   jobs_skills: List[List[str]]) -> Dict:
        """
        Analyze skill gaps between candidates and job requirements.
        
        Args:
            candidates_skills (List[List[str]]): Skills for each candidate
            jobs_skills (List[List[str]]): Skills required for each job
            
        Returns:
            Dict: Skill gap analysis results
        """
        gap_analysis = {
            'overall_missing_skills': {},
            'job_specific_gaps': {},
            'critical_missing_skills': []
        }
        
        # Overall missing skills across all jobs
        all_job_skills = set([skill.lower() for skills in jobs_skills for skill in skills])
        all_candidate_skills = set([skill.lower() for skills in candidates_skills for skill in skills])
        
        missing_skills = all_job_skills - all_candidate_skills
        
        # Count missing skill frequency
        missing_skill_freq = {}
        for job_skills in jobs_skills:
            for skill in job_skills:
                if skill.lower() in missing_skills:
                    missing_skill_freq[skill.lower()] = missing_skill_freq.get(skill.lower(), 0) + 1
        
        gap_analysis['overall_missing_skills'] = dict(sorted(missing_skill_freq.items(), 
                                                            key=lambda x: x[1], reverse=True))
        
        # Job-specific gaps
        for i, job_skills in enumerate(jobs_skills):
            job_missing = []
            for skill in job_skills:
                if skill.lower() not in all_candidate_skills:
                    job_missing.append(skill)
            
            if job_missing:
                gap_analysis['job_specific_gaps'][f'Job_{i}'] = job_missing
        
        # Identify critical missing skills (appearing in >50% of jobs)
        total_jobs = len(jobs_skills)
        critical_skills = [skill for skill, freq in missing_skill_freq.items() 
                         if freq > total_jobs * 0.5]
        gap_analysis['critical_missing_skills'] = critical_skills
        
        return gap_analysis
    
    def evaluate_candidate_distribution(self, 
                                     rankings: Dict[str, List[Dict]]) -> Dict:
        """
        Evaluate how candidates are distributed across jobs.
        
        Args:
            rankings (Dict[str, List[Dict]]): Ranking results
            
        Returns:
            Dict: Candidate distribution analysis
        """
        distribution = {
            'candidates_per_job': {},
            'job_popularity': {},
            'candidate_competition': {}
        }
        
        # Candidates per job
        for job_title, candidates in rankings.items():
            distribution['candidates_per_job'][job_title] = len(candidates)
        
        # Job popularity (based on average candidate scores)
        for job_title, candidates in rankings.items():
            if candidates:
                avg_score = np.mean([c['comprehensive_score'] for c in candidates])
                distribution['job_popularity'][job_title] = avg_score
            else:
                distribution['job_popularity'][job_title] = 0
        
        # Candidate competition (how many jobs each candidate appears in)
        candidate_job_count = {}
        for job_title, candidates in rankings.items():
            for candidate in candidates:
                candidate_id = candidate['candidate_id']
                candidate_job_count[candidate_id] = candidate_job_count.get(candidate_id, 0) + 1
        
        if candidate_job_count:
            distribution['candidate_competition'] = {
                'avg_jobs_per_candidate': np.mean(list(candidate_job_count.values())),
                'max_jobs_per_candidate': max(candidate_job_count.values()),
                'min_jobs_per_candidate': min(candidate_job_count.values())
            }
        else:
            distribution['candidate_competition'] = {
                'avg_jobs_per_candidate': 0, 'max_jobs_per_candidate': 0, 'min_jobs_per_candidate': 0
            }
        
        return distribution
    
    def generate_visualization_plots(self, 
                                   rankings: Dict[str, List[Dict]], 
                                   skill_metrics: Dict,
                                   save_plots: bool = True) -> Dict[str, str]:
        """
        Generate advanced business-ready visualization plots for the screening system.
        
        Args:
            rankings (Dict[str, List[Dict]]): Ranking results
            skill_metrics (Dict): Skill analysis metrics
            save_plots (bool): Whether to save plots to files
            
        Returns:
            Dict[str, str]: Dictionary with plot file paths
        """
        # Extract candidate skills and job skills from rankings
        candidates_skills = []
        jobs_skills = []
        
        for job_title, candidates in rankings.items():
            # Extract job skills (from first candidate's missing skills)
            if candidates and 'missing_skills' in candidates[0]:
                # Reconstruct job skills from candidate data
                job_skills = set()
                for candidate in candidates:
                    if 'extracted_skills' in candidate:
                        job_skills.update(candidate['extracted_skills'])
                    if 'missing_skills' in candidate:
                        job_skills.update(candidate['missing_skills'])
                jobs_skills.append(list(job_skills))
            
            # Extract candidate skills
            for candidate in candidates:
                if 'extracted_skills' in candidate:
                    candidates_skills.append(candidate['extracted_skills'])
        
        # Initialize advanced visualizer
        visualizer = AdvancedVisualizer(self.visualization_dir)
        
        # Generate all business-ready visualizations
        plot_paths = visualizer.generate_business_visualizations(
            rankings=rankings,
            candidates_skills=candidates_skills,
            jobs_skills=jobs_skills,
            save_plots=save_plots
        )
        
        return plot_paths
    
    def generate_comprehensive_report(self, 
                                    rankings: Dict[str, List[Dict]],
                                    candidates_skills: List[List[str]],
                                    jobs_skills: List[List[str]],
                                    output_file: str = None) -> Dict:
        """
        Generate comprehensive evaluation report.
        
        Args:
            rankings (Dict[str, List[Dict]]): Ranking results
            candidates_skills (List[List[str]]): Skills for each candidate
            jobs_skills (List[List[str]]): Skills required for each job
            output_file (str): Output file path
            
        Returns:
            Dict: Comprehensive evaluation report
        """
        report = {
            'evaluation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'system_performance': {},
            'skill_analysis': {},
            'ranking_quality': {},
            'candidate_distribution': {},
            'recommendations': []
        }
        
        # Calculate all metrics
        report['skill_analysis'] = self.calculate_skill_coverage_metrics(
            candidates_skills, jobs_skills
        )
        
        report['ranking_quality'] = self.calculate_ranking_quality_metrics(rankings)
        
        report['candidate_distribution'] = self.evaluate_candidate_distribution(rankings)
        
        gap_analysis = self.calculate_skill_gap_analysis(candidates_skills, jobs_skills)
        report['skill_analysis']['gap_analysis'] = gap_analysis
        
        # Generate recommendations
        recommendations = []
        
        # Skill coverage recommendations
        if report['skill_analysis']['skill_coverage_rate'] < 0.7:
            recommendations.append(
                "Low skill coverage rate detected. Consider expanding candidate pool or "
                "providing training for missing skills."
            )
        
        # Score distribution recommendations
        if report['ranking_quality']['high_score_percentage'] < 0.3:
            recommendations.append(
                "Low percentage of high-scoring candidates. Consider reviewing job requirements "
                "or expanding search criteria."
            )
        
        # Critical missing skills recommendations
        if gap_analysis['critical_missing_skills']:
            recommendations.append(
                f"Critical missing skills identified: {', '.join(gap_analysis['critical_missing_skills'])}. "
                "Consider targeting candidates with these skills or providing training."
            )
        
        report['recommendations'] = recommendations
        
        # Save report if output file specified
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
        
        self.evaluation_results = report
        return report
    
    def export_evaluation_summary(self, output_file: str) -> None:
        """
        Export evaluation summary to a readable text file.
        
        Args:
            output_file (str): Output file path
        """
        if not self.evaluation_results:
            raise ValueError("No evaluation results available. Run generate_comprehensive_report first.")
        
        with open(output_file, 'w') as f:
            f.write("RESUME SCREENING SYSTEM - EVALUATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Generated on: {self.evaluation_results['evaluation_date']}\n\n")
            
            # Skill Analysis
            f.write("SKILL ANALYSIS\n")
            f.write("-" * 20 + "\n")
            skill_analysis = self.evaluation_results['skill_analysis']
            f.write(f"Total Job Skills: {skill_analysis['total_job_skills']}\n")
            f.write(f"Total Candidate Skills: {skill_analysis['total_candidate_skills']}\n")
            f.write(f"Skill Coverage Rate: {skill_analysis['skill_coverage_rate']:.2%}\n")
            f.write(f"Covered Skills: {skill_analysis['covered_skills']}\n")
            f.write(f"Uncovered Skills: {skill_analysis['uncovered_skills']}\n\n")
            
            if skill_analysis.get('top_5_skills'):
                f.write("Top 5 Skills:\n")
                for skill, count in skill_analysis['top_5_skills']:
                    f.write(f"  - {skill}: {count} candidates\n")
                f.write("\n")
            
            # Ranking Quality
            f.write("RANKING QUALITY\n")
            f.write("-" * 20 + "\n")
            ranking_quality = self.evaluation_results['ranking_quality']
            f.write(f"Mean Score: {ranking_quality['mean_score']:.3f}\n")
            f.write(f"Score Range: {ranking_quality['score_range']:.3f}\n")
            f.write(f"High Score Candidates: {ranking_quality['high_score_percentage']:.1%}\n")
            f.write(f"Medium Score Candidates: {ranking_quality['medium_score_percentage']:.1%}\n")
            f.write(f"Low Score Candidates: {ranking_quality['low_score_percentage']:.1%}\n\n")
            
            # Candidate Distribution
            f.write("CANDIDATE DISTRIBUTION\n")
            f.write("-" * 25 + "\n")
            distribution = self.evaluation_results['candidate_distribution']
            
            f.write("Candidates per Job:\n")
            for job, count in distribution['candidates_per_job'].items():
                f.write(f"  - {job}: {count} candidates\n")
            f.write("\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS\n")
            f.write("-" * 20 + "\n")
            for i, recommendation in enumerate(self.evaluation_results['recommendations'], 1):
                f.write(f"{i}. {recommendation}\n")


# Utility functions
def create_skill_frequency_matrix(candidates_skills: List[List[str]], 
                                jobs_skills: List[List[str]]) -> pd.DataFrame:
    """
    Create a frequency matrix of skills across candidates and jobs.
    
    Args:
        candidates_skills (List[List[str]]): Skills for each candidate
        jobs_skills (List[List[str]]): Skills required for each job
        
    Returns:
        pd.DataFrame: Skill frequency matrix
    """
    all_skills = set()
    for skills in candidates_skills + jobs_skills:
        all_skills.update(skills)
    
    all_skills = sorted(list(all_skills))
    
    # Create candidate skill frequency
    candidate_freq = {}
    for skill in all_skills:
        count = sum(1 for skills in candidates_skills if skill in skills)
        candidate_freq[skill] = count
    
    # Create job skill frequency
    job_freq = {}
    for skill in all_skills:
        count = sum(1 for skills in jobs_skills if skill in skills)
        job_freq[skill] = count
    
    df = pd.DataFrame({
        'skill': all_skills,
        'candidate_frequency': [candidate_freq[skill] for skill in all_skills],
        'job_frequency': [job_freq[skill] for skill in all_skills]
    })
    
    df['gap'] = df['job_frequency'] - df['candidate_frequency']
    
    return df


def calculate_system_efficiency_metrics(rankings: Dict[str, List[Dict]], 
                                      processing_time: float = None) -> Dict:
    """
    Calculate system efficiency metrics.
    
    Args:
        rankings (Dict[str, List[Dict]]): Ranking results
        processing_time (float): Time taken for processing (seconds)
        
    Returns:
        Dict: Efficiency metrics
    """
    metrics = {}
    
    total_candidates = sum(len(candidates) for candidates in rankings.values())
    total_jobs = len(rankings)
    
    metrics['total_candidates_processed'] = total_candidates
    metrics['total_jobs_processed'] = total_jobs
    metrics['candidates_per_job'] = total_candidates / total_jobs if total_jobs > 0 else 0
    
    if processing_time:
        metrics['processing_time_seconds'] = processing_time
        metrics['candidates_per_second'] = total_candidates / processing_time if processing_time > 0 else 0
    
    return metrics


if __name__ == "__main__":
    # Example usage
    evaluator = SystemEvaluator()
    
    # Sample data
    sample_rankings = {
        'Data Scientist': [
            {'candidate_id': 1, 'comprehensive_score': 0.85},
            {'candidate_id': 2, 'comprehensive_score': 0.72},
            {'candidate_id': 3, 'comprehensive_score': 0.61}
        ],
        'Software Engineer': [
            {'candidate_id': 2, 'comprehensive_score': 0.91},
            {'candidate_id': 1, 'comprehensive_score': 0.45},
            {'candidate_id': 4, 'comprehensive_score': 0.78}
        ]
    }
    
    candidates_skills = [['python', 'ml', 'sql'], ['java', 'react'], ['aws', 'docker'], ['python', 'aws']]
    jobs_skills = [['python', 'ml', 'sql'], ['java', 'react', 'aws']]
    
    # Generate comprehensive report
    report = evaluator.generate_comprehensive_report(
        sample_rankings, candidates_skills, jobs_skills
    )
    
    print("Evaluation Report:")
    print(json.dumps(report, indent=2, default=str))
    
    # Generate visualizations
    plot_paths = evaluator.generate_visualization_plots(
        sample_rankings, report['skill_analysis']
    )
    
    print("\nGenerated plots:")
    for plot_name, path in plot_paths.items():
        print(f"{plot_name}: {path}")
    
    # Export summary
    evaluator.export_evaluation_summary('evaluation_summary.txt')
    print("\nEvaluation summary exported to evaluation_summary.txt")
