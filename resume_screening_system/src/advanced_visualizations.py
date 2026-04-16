"""
Advanced Visualization System for Resume Screening
Business-ready, insightful visualizations with meaningful insights
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import os
from collections import Counter, defaultdict

class AdvancedVisualizer:
    """
    Advanced visualization system for resume screening insights
    """
    
    def __init__(self, visualization_dir: str = "outputs/visualizations"):
        self.visualization_dir = visualization_dir
        os.makedirs(visualization_dir, exist_ok=True)
        
        # Set style for professional look
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        
    def generate_business_visualizations(self, 
                                       rankings: Dict[str, List[Dict]],
                                       candidates_skills: List[List[str]],
                                       jobs_skills: List[List[str]],
                                       save_plots: bool = True) -> Dict[str, str]:
        """
        Generate all business-ready visualizations with meaningful insights
        
        Args:
            rankings: Candidate rankings per job
            candidates_skills: Skills extracted from candidates
            jobs_skills: Skills required for jobs
            
        Returns:
            Dictionary with plot paths
        """
        plot_paths = {}
        
        # 1. Job Performance Analysis (FIXED - average scores instead of constant counts)
        plot_paths['job_performance'] = self._create_job_performance_analysis(rankings, save_plots)
        
        # 2. Enhanced Score Distribution (IMPROVED - with mean/median lines)
        plot_paths['score_distribution'] = self._create_enhanced_score_distribution(rankings, save_plots)
        
        # 3. Skill Coverage Analysis (FIXED - coverage percentages instead of constant frequencies)
        plot_paths['skill_coverage'] = self._create_skill_coverage_analysis(candidates_skills, jobs_skills, save_plots)
        
        # 4. Improved Heatmap (REDUCED CLUTTER)
        plot_paths['score_heatmap'] = self._create_improved_heatmap(rankings, save_plots)
        
        # 5. NEW: Top Candidates Performance
        plot_paths['top_candidates'] = self._create_top_candidates_chart(rankings, save_plots)
        
        # 6. NEW: Skill Gap Analysis
        plot_paths['skill_gaps'] = self._create_skill_gap_analysis(rankings, jobs_skills, save_plots)
        
        return plot_paths
    
    def _create_job_performance_analysis(self, rankings: Dict[str, List[Dict]], save_plots: bool) -> str:
        """
        FIXED: Replace constant candidate counts with meaningful average scores per job
        
        Business Insight: Shows which jobs have the best candidate matches overall
        """
        # Calculate average score per job
        job_performance = []
        for job_title, candidates in rankings.items():
            if candidates:
                avg_score = np.mean([c['comprehensive_score'] for c in candidates])
                max_score = np.max([c['comprehensive_score'] for c in candidates])
                job_performance.append({
                    'Job Title': job_title,
                    'Average Score': avg_score,
                    'Max Score': max_score,
                    'Candidate Count': len(candidates)
                })
        
        # Sort by average score (descending)
        job_performance.sort(key=lambda x: x['Average Score'], reverse=True)
        
        # Take top 10 jobs for readability
        top_jobs = job_performance[:10]
        
        plt.figure(figsize=(14, 8))
        
        # Create bar chart
        job_names = [job['Job Title'][:20] + '...' if len(job['Job Title']) > 20 else job['Job Title'] 
                    for job in top_jobs]
        avg_scores = [job['Average Score'] for job in top_jobs]
        
        bars = plt.bar(job_names, avg_scores, color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Add value labels and max score indicators
        for i, (bar, job) in enumerate(zip(bars, top_jobs)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{job['Average Score']:.3f}", ha='center', va='bottom', fontweight='bold')
            # Add max score as small text
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.02,
                    f"Max: {job['Max Score']:.3f}", ha='center', va='top', fontsize=8, color='darkred')
        
        plt.title('Top 10 Jobs by Average Candidate Match Score', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Job Titles', fontsize=12, fontweight='semibold')
        plt.ylabel('Average Match Score', fontsize=12, fontweight='semibold')
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, max(avg_scores) * 1.2)
        plt.grid(True, alpha=0.3)
        
        # Add business interpretation
        plt.figtext(0.5, 0.02, 
                   'Business Insight: Jobs with higher average scores indicate better candidate fit. Focus recruitment on lower-scoring jobs.',
                   ha='center', fontsize=10, style='italic', wrap=True)
        
        plt.tight_layout()
        
        if save_plots:
            path = os.path.join(self.visualization_dir, 'job_performance_analysis.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            return path
        return "job_performance_analysis.png"
    
    def _create_enhanced_score_distribution(self, rankings: Dict[str, List[Dict]], save_plots: bool) -> str:
        """
        IMPROVED: Enhanced histogram with mean, median, and quartile lines
        
        Business Insight: Shows the overall quality of candidate matches and identifies outliers
        """
        # Collect all scores
        all_scores = []
        for candidates in rankings.values():
            all_scores.extend([c['comprehensive_score'] for c in candidates])
        
        if not all_scores:
            return "no_scores.png"
        
        plt.figure(figsize=(12, 7))
        
        # Create histogram
        n, bins, patches = plt.hist(all_scores, bins=20, alpha=0.7, color='#A23B72', 
                                   edgecolor='black', linewidth=0.5)
        
        # Calculate statistics
        mean_score = np.mean(all_scores)
        median_score = np.median(all_scores)
        q1_score = np.percentile(all_scores, 25)
        q3_score = np.percentile(all_scores, 75)
        
        # Add statistical lines
        plt.axvline(mean_score, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_score:.3f}')
        plt.axvline(median_score, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_score:.3f}')
        plt.axvline(q1_score, color='orange', linestyle=':', linewidth=1.5, label=f'Q1: {q1_score:.3f}')
        plt.axvline(q3_score, color='orange', linestyle=':', linewidth=1.5, label=f'Q3: {q3_score:.3f}')
        
        plt.title('Distribution of Candidate Match Scores', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Match Score', fontsize=12, fontweight='semibold')
        plt.ylabel('Number of Candidates', fontsize=12, fontweight='semibold')
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        
        # Add statistics box
        stats_text = f'Total Candidates: {len(all_scores)}\n'
        stats_text += f'Mean: {mean_score:.3f}\n'
        stats_text += f'Median: {median_score:.3f}\n'
        stats_text += f'Std Dev: {np.std(all_scores):.3f}'
        
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=10)
        
        # Add business interpretation
        plt.figtext(0.5, 0.02, 
                   'Business Insight: Right-skewed distribution indicates most candidates have moderate scores. Consider adjusting job requirements.',
                   ha='center', fontsize=10, style='italic', wrap=True)
        
        plt.tight_layout()
        
        if save_plots:
            path = os.path.join(self.visualization_dir, 'enhanced_score_distribution.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            return path
        return "enhanced_score_distribution.png"
    
    def _create_skill_coverage_analysis(self, candidates_skills: List[List[str]], jobs_skills: List[List[str]], save_plots: bool) -> str:
        """
        FIXED: Replace constant skill frequencies with meaningful coverage percentages
        
        Business Insight: Shows which skills are well-covered vs. gaps in the talent pool
        """
        # Calculate skill coverage
        all_job_skills = set()
        for skills in jobs_skills:
            all_job_skills.update(skills)
        
        all_candidate_skills = set()
        for skills in candidates_skills:
            all_candidate_skills.update(skills)
        
        # Calculate coverage percentage for each skill
        skill_coverage = {}
        for skill in all_job_skills:
            candidates_with_skill = sum(1 for skills in candidates_skills if skill in skills)
            coverage_percentage = (candidates_with_skill / len(candidates_skills)) * 100
            skill_coverage[skill] = coverage_percentage
        
        # Sort by coverage percentage (descending)
        sorted_skills = sorted(skill_coverage.items(), key=lambda x: x[1], reverse=True)
        
        # Take top 15 skills for readability
        top_skills = sorted_skills[:15]
        
        plt.figure(figsize=(14, 8))
        
        skills, coverage = zip(*top_skills)
        
        # Create horizontal bar chart
        bars = plt.barh(range(len(skills)), coverage, color='#F18F01', alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Color code based on coverage level
        for i, (bar, cov) in enumerate(zip(bars, coverage)):
            if cov >= 80:
                bar.set_color('#2E86AB')  # Blue - Good coverage
            elif cov >= 50:
                bar.set_color('#F18F01')  # Orange - Moderate coverage
            else:
                bar.set_color('#C73E1D')  # Red - Poor coverage
        
        # Add value labels
        for i, (bar, cov) in enumerate(zip(bars, coverage)):
            plt.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f"{cov:.1f}%", ha='left', va='center', fontweight='bold')
        
        plt.title('Skill Coverage Analysis - Percentage of Candidates with Each Skill', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Coverage Percentage (%)', fontsize=12, fontweight='semibold')
        plt.ylabel('Skills', fontsize=12, fontweight='semibold')
        plt.yticks(range(len(skills)), skills)
        plt.xlim(0, max(coverage) * 1.2)
        plt.grid(True, alpha=0.3, axis='x')
        
        # Add legend for coverage levels
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#2E86AB', label='Good Coverage (>=80%)'),
            Patch(facecolor='#F18F01', label='Moderate Coverage (50-79%)'),
            Patch(facecolor='#C73E1D', label='Poor Coverage (<50%)')
        ]
        plt.legend(handles=legend_elements, loc='lower right')
        
        # Add business interpretation
        plt.figtext(0.5, 0.02, 
                   'Business Insight: Red skills indicate critical gaps. Consider training programs or targeted recruitment for these skills.',
                   ha='center', fontsize=10, style='italic', wrap=True)
        
        plt.tight_layout()
        
        if save_plots:
            path = os.path.join(self.visualization_dir, 'skill_coverage_analysis.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            return path
        return "skill_coverage_analysis.png"
    
    def _create_improved_heatmap(self, rankings: Dict[str, List[Dict]], save_plots: bool) -> str:
        """
        IMPROVED: Reduce clutter and improve readability
        
        Business Insight: Shows candidate-job fit patterns and identifies best matches
        """
        # Limit to top jobs and candidates for readability
        max_jobs = min(8, len(rankings))
        max_candidates = 10
        
        # Get top jobs by average score
        job_scores = [(job, np.mean([c['comprehensive_score'] for c in candidates])) 
                     for job, candidates in rankings.items() if candidates]
        job_scores.sort(key=lambda x: x[1], reverse=True)
        top_jobs = [job for job, _ in job_scores[:max_jobs]]
        
        # Create score matrix
        score_matrix = np.zeros((max_candidates, len(top_jobs)))
        job_titles = []
        
        for j, job_title in enumerate(top_jobs):
            job_titles.append(job_title[:15] + '...' if len(job_title) > 15 else job_title)
            candidates = rankings[job_title][:max_candidates]
            
            for i, candidate in enumerate(candidates):
                score_matrix[i, j] = candidate['comprehensive_score']
        
        plt.figure(figsize=(12, 8))
        
        # Create heatmap with better colors
        sns.heatmap(score_matrix, annot=True, cmap='RdYlGn', center=0.5,
                   xticklabels=job_titles, yticklabels=[f'Candidate {i+1}' for i in range(max_candidates)],
                   fmt='.3f', cbar_kws={'label': 'Match Score'})
        
        plt.title('Candidate-Job Match Score Heatmap (Top Jobs & Candidates)', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Job Titles', fontsize=12, fontweight='semibold')
        plt.ylabel('Candidates', fontsize=12, fontweight='semibold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # Add business interpretation
        plt.figtext(0.5, 0.02, 
                   'Business Insight: Green cells indicate strong matches. Use this to identify best candidate-job pairings.',
                   ha='center', fontsize=10, style='italic', wrap=True)
        
        plt.tight_layout()
        
        if save_plots:
            path = os.path.join(self.visualization_dir, 'improved_score_heatmap.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            return path
        return "improved_score_heatmap.png"
    
    def _create_top_candidates_chart(self, rankings: Dict[str, List[Dict]], save_plots: bool) -> str:
        """
        NEW: Top candidates performance chart
        
        Business Insight: Identifies the strongest candidates across all jobs
        """
        # Calculate average score for each candidate across all jobs
        candidate_scores = defaultdict(list)
        candidate_names = set()
        
        for job_title, candidates in rankings.items():
            for candidate in candidates:
                candidate_name = candidate['candidate_name']
                candidate_names.add(candidate_name)
                candidate_scores[candidate_name].append(candidate['comprehensive_score'])
        
        # Calculate average scores
        candidate_avg_scores = []
        for name in candidate_names:
            scores = candidate_scores[name]
            avg_score = np.mean(scores)
            max_score = np.max(scores)
            job_count = len(scores)
            candidate_avg_scores.append({
                'Name': name,
                'Average Score': avg_score,
                'Max Score': max_score,
                'Jobs Applied': job_count
            })
        
        # Sort by average score (descending)
        candidate_avg_scores.sort(key=lambda x: x['Average Score'], reverse=True)
        
        # Take top 10 candidates
        top_candidates = candidate_avg_scores[:10]
        
        plt.figure(figsize=(14, 8))
        
        names = [cand['Name'] for cand in top_candidates]
        avg_scores = [cand['Average Score'] for cand in top_candidates]
        max_scores = [cand['Max Score'] for cand in top_candidates]
        
        x = np.arange(len(names))
        width = 0.35
        
        # Create grouped bar chart
        bars1 = plt.bar(x - width/2, avg_scores, width, label='Average Score', 
                       color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=0.5)
        bars2 = plt.bar(x + width/2, max_scores, width, label='Best Score', 
                       color='#A23B72', alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=9)
        
        plt.title('Top 10 Candidates by Performance Across All Jobs', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Candidates', fontsize=12, fontweight='semibold')
        plt.ylabel('Match Score', fontsize=12, fontweight='semibold')
        plt.xticks(x, names, rotation=45, ha='right')
        plt.legend(loc='upper right')
        plt.ylim(0, max(max_scores) * 1.2)
        plt.grid(True, alpha=0.3)
        
        # Add business interpretation
        plt.figtext(0.5, 0.02, 
                   'Business Insight: Top performers should be prioritized for interviews. Consider fast-tracking high-scoring candidates.',
                   ha='center', fontsize=10, style='italic', wrap=True)
        
        plt.tight_layout()
        
        if save_plots:
            path = os.path.join(self.visualization_dir, 'top_candidates_performance.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            return path
        return "top_candidates_performance.png"
    
    def _create_skill_gap_analysis(self, rankings: Dict[str, List[Dict]], jobs_skills: List[List[str]], save_plots: bool) -> str:
        """
        NEW: Skill gap analysis showing most commonly missing skills
        
        Business Insight: Identifies critical skill gaps across the candidate pool
        """
        # Collect all missing skills
        missing_skills_count = Counter()
        total_candidates = 0
        
        for job_title, candidates in rankings.items():
            total_candidates += len(candidates)
            for candidate in candidates:
                if 'missing_skills' in candidate:
                    missing_skills_count.update(candidate['missing_skills'])
        
        # Calculate percentage of candidates missing each skill
        skill_gap_percentage = {}
        for skill, count in missing_skills_count.items():
            percentage = (count / total_candidates) * 100
            skill_gap_percentage[skill] = percentage
        
        # Sort by percentage (descending)
        sorted_gaps = sorted(skill_gap_percentage.items(), key=lambda x: x[1], reverse=True)
        
        # Take top 12 missing skills
        top_gaps = sorted_gaps[:12]
        
        plt.figure(figsize=(14, 8))
        
        skills, gaps = zip(*top_gaps)
        
        # Create bar chart
        bars = plt.bar(skills, gaps, color='#C73E1D', alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bar, gap in zip(bars, gaps):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{gap:.1f}%", ha='center', va='bottom', fontweight='bold')
        
        plt.title('Most Critical Skill Gaps - Percentage of Candidates Missing Each Skill', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Skills', fontsize=12, fontweight='semibold')
        plt.ylabel('Percentage of Candidates Missing Skill (%)', fontsize=12, fontweight='semibold')
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, max(gaps) * 1.2)
        plt.grid(True, alpha=0.3)
        
        # Add threshold line
        plt.axhline(y=50, color='orange', linestyle='--', linewidth=2, label='50% Threshold')
        plt.legend(loc='upper right')
        
        # Add business interpretation
        plt.figtext(0.5, 0.02, 
                   'Business Insight: Skills with high gap percentages indicate critical shortages. Consider training or adjusting job requirements.',
                   ha='center', fontsize=10, style='italic', wrap=True)
        
        plt.tight_layout()
        
        if save_plots:
            path = os.path.join(self.visualization_dir, 'skill_gap_analysis.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            return path
        return "skill_gap_analysis.png"
    
    def generate_visualization_summary(self, plot_paths: Dict[str, str]) -> str:
        """
        Generate a summary of all visualizations with business interpretations
        """
        summary = "ADVANCED VISUALIZATION SYSTEM - BUSINESS INSIGHTS\n"
        summary += "=" * 60 + "\n\n"
        
        interpretations = {
            'job_performance': {
                'title': 'Job Performance Analysis',
                'insight': 'Shows which jobs have the best candidate matches. Use this to prioritize recruitment efforts.',
                'action': 'Focus on jobs with low average scores - they may need adjusted requirements or targeted sourcing.'
            },
            'score_distribution': {
                'title': 'Score Distribution Analysis',
                'insight': 'Reveals the overall quality of candidate matches and identifies scoring patterns.',
                'action': 'Right-skewed distribution suggests most candidates are moderately qualified. Consider refining job requirements.'
            },
            'skill_coverage': {
                'title': 'Skill Coverage Analysis',
                'insight': 'Identifies which skills are well-covered vs. gaps in the talent pool.',
                'action': 'Invest in training for skills with <50% coverage or adjust job requirements to match available talent.'
            },
            'score_heatmap': {
                'title': 'Candidate-Job Match Heatmap',
                'insight': 'Shows detailed fit patterns between candidates and job positions.',
                'action': 'Use green cells to identify ideal candidate-job pairings for priority interviews.'
            },
            'top_candidates': {
                'title': 'Top Candidates Performance',
                'insight': 'Highlights the strongest performers across all job applications.',
                'action': 'Fast-track top performers for interviews. Consider them for multiple positions if suitable.'
            },
            'skill_gaps': {
                'title': 'Critical Skill Gaps',
                'insight': 'Identifies the most significant skill shortages in the candidate pool.',
                'action': 'Address critical gaps through training programs or partnerships with educational institutions.'
            }
        }
        
        for plot_name, path in plot_paths.items():
            if plot_name in interpretations:
                interp = interpretations[plot_name]
                summary += f"CHART: {interp['title']}\n"
                summary += f"File: {path}\n"
                summary += f"Insight: {interp['insight']}\n"
                summary += f"Action: {interp['action']}\n"
                summary += "-" * 40 + "\n\n"
        
        return summary
