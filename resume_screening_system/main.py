"""
Resume Screening System - Main Execution Script

This script runs the complete resume screening pipeline and generates
all output files including ranked candidates and insights.
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append('src')

# Import modules
from preprocess import TextPreprocessor
from skill_extraction import SkillExtractor
from vectorize import TextVectorizer
from similarity import SimilarityCalculator
from ranking import CandidateRanker
from evaluate import SystemEvaluator

def main():
    """Main execution function."""
    print("=" * 60)
    print("RESUME SCREENING SYSTEM - MAIN EXECUTION")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Initialize modules
    print("Initializing modules...")
    preprocessor = TextPreprocessor()
    skill_extractor = SkillExtractor()
    vectorizer = TextVectorizer(max_features=1000, ngram_range=(1, 2))
    similarity_calc = SimilarityCalculator()
    ranker = CandidateRanker()
    evaluator = SystemEvaluator()
    print("Modules initialized successfully!")
    print()
    
    # Load data
    print("Loading data...")
    try:
        resumes_df = pd.read_csv('data/resumes.csv')
        jobs_df = pd.read_csv('data/job_descriptions.csv')
        print(f"Loaded {len(resumes_df)} resumes and {len(jobs_df)} job descriptions")
        print()
        
        # Process the new job dataset format
        # Map columns to expected format
        jobs_df = jobs_df[['Job Id', 'Job Title', 'Job Description', 'skills']].copy()
        jobs_df.columns = ['job_id', 'job_title', 'job_description', 'required_skills']
        
        # Clean up the skills column - remove quotes and extra formatting
        jobs_df['required_skills'] = jobs_df['required_skills'].astype(str).str.replace('{', '').str.replace('}', '').str.replace('"', '').str.replace("'", '')
        
        # Take a sample of the dataset for manageable processing
        if len(jobs_df) > 50:
            jobs_df = jobs_df.sample(n=50, random_state=42).reset_index(drop=True)
            print(f"Sampled {len(jobs_df)} job descriptions for processing")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure data files are in the correct location.")
        return
    
    # Process data
    print("Processing data...")
    
    # Step 1: Text preprocessing
    print("  - Preprocessing resume texts...")
    resumes_df['processed_text'] = resumes_df['resume_text'].apply(preprocessor.preprocess)
    
    print("  - Preprocessing job descriptions...")
    jobs_df['processed_text'] = jobs_df['job_description'].apply(preprocessor.preprocess)
    
    # Step 2: Skill extraction
    print("  - Extracting skills from resumes...")
    resumes_df['extracted_skills'] = resumes_df['resume_text'].apply(skill_extractor.extract_skills)
    
    print("  - Extracting skills from job descriptions...")
    jobs_df['extracted_skills'] = jobs_df['job_description'].apply(skill_extractor.extract_skills)
    
    # Step 3: Text vectorization
    print("  - Vectorizing texts...")
    all_texts = resumes_df['processed_text'].tolist() + jobs_df['processed_text'].tolist()
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    n_resumes = len(resumes_df)
    resume_vectors = tfidf_matrix[:n_resumes]
    job_vectors = tfidf_matrix[n_resumes:]
    
    print(f"    Vocabulary size: {vectorizer.get_vocabulary_size()}")
    print(f"    Resume vectors shape: {resume_vectors.shape}")
    print(f"    Job vectors shape: {job_vectors.shape}")
    
    # Step 4: Similarity calculation
    print("  - Calculating similarities...")
    similarities = similarity_calc.calculate_comprehensive_similarity(
        resume_vectors=resume_vectors,
        job_vectors=job_vectors,
        resume_skills=resumes_df['extracted_skills'].tolist(),
        job_skills=jobs_df['extracted_skills'].tolist(),
        resume_experience=resumes_df['experience_years'].tolist(),
        job_requirements=[3.0] * len(jobs_df)  # 3 years requirement for all jobs
    )
    
    # Step 5: Candidate ranking
    print("  - Ranking candidates...")
    
    # Prepare candidate data
    candidates_data = []
    for _, row in resumes_df.iterrows():
        candidates_data.append({
            'candidate_id': row['candidate_id'],
            'candidate_name': row['candidate_name'],
            'email': row['email'],
            'phone': row['phone'],
            'experience_years': row['experience_years'],
            'extracted_skills': row['extracted_skills']
        })
    
    # Prepare job data
    jobs_data = []
    for _, row in jobs_df.iterrows():
        jobs_data.append({
            'job_id': row['job_id'],
            'job_title': row['job_title'],
            'required_skills': row['required_skills']
        })
    
    # Rank candidates
    rankings = ranker.rank_all_candidates(
        candidates_data=candidates_data,
        jobs_data=jobs_data,
        similarity_matrix=similarities['cosine'],
        skill_match_matrix=similarities['skill_overlap'],
        experience_match_matrix=similarities['experience']
    )
    
    print("Data processing completed!")
    print()
    
    # Step 6: Generating outputs...
    print("Generating outputs...")
    
    # Create outputs directory if it doesn't exist
    os.makedirs('outputs', exist_ok=True)
    
    # Export rankings to CSV
    print("  - Exporting ranked candidates...")
    ranker.export_rankings_to_csv('outputs/ranked_candidates.csv')
    
    # Generate evaluation report
    print("  - Generating evaluation report...")
    evaluation_report = evaluator.generate_comprehensive_report(
        rankings=rankings,
        candidates_skills=resumes_df['extracted_skills'].tolist(),
        jobs_skills=jobs_df['extracted_skills'].tolist(),
        output_file='outputs/evaluation_report.json'
    )
    
    # Export insights
    print("  - Exporting insights...")
    evaluator.export_evaluation_summary('outputs/insights.txt')
    
    # Generate ADVANCED visualizations
    print("  - Generating advanced business visualizations...")
    from advanced_visualizations import AdvancedVisualizer
    visualizer = AdvancedVisualizer('outputs/visualizations')
    
    # Generate all business-ready visualizations
    plot_paths = visualizer.generate_business_visualizations(
        rankings=rankings,
        candidates_skills=resumes_df['extracted_skills'].tolist(),
        jobs_skills=jobs_df['extracted_skills'].tolist(),
        save_plots=True
    )
    
    # Generate visualization summary with business insights
    print("  - Creating visualization summary...")
    viz_summary = visualizer.generate_visualization_summary(plot_paths)
    
    # Save visualization summary
    with open('outputs/visualization_insights.txt', 'w') as f:
        f.write(viz_summary)
    
    # Create job summary
    print("  - Creating job summary...")
    summary_data = []
    for job_title, candidates in rankings.items():
        top_candidate = candidates[0] if candidates else {}
        summary_data.append({
            'Job Title': job_title,
            'Total Candidates': len(candidates),
            'Top Candidate': top_candidate.get('candidate_name', ''),
            'Top Score': top_candidate.get('comprehensive_score', 0),
            'Average Score': np.mean([c['comprehensive_score'] for c in candidates]) if candidates else 0
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('outputs/job_summary.csv', index=False)
    
    # Create skill analysis
    print("  - Creating skill analysis...")
    all_resume_skills = []
    for skills in resumes_df['extracted_skills']:
        all_resume_skills.extend(skills)
    
    all_job_skills = []
    for skills in jobs_df['extracted_skills']:
        all_job_skills.extend(skills)
    
    skill_analysis = {
        'total_resume_skills': len(set(all_resume_skills)),
        'total_job_skills': len(set(all_job_skills)),
        'common_skills': list(set(all_resume_skills) & set(all_job_skills)),
        'missing_skills': list(set(all_job_skills) - set(all_resume_skills))
    }
    
    with open('outputs/skill_analysis.txt', 'w') as f:
        f.write("SKILL ANALYSIS REPORT\n")
        f.write("=" * 30 + "\n\n")
        f.write(f"Total Resume Skills: {skill_analysis['total_resume_skills']}\n")
        f.write(f"Total Job Skills: {skill_analysis['total_job_skills']}\n")
        f.write(f"Common Skills: {len(skill_analysis['common_skills'])}\n")
        f.write(f"Missing Skills: {len(skill_analysis['missing_skills'])}\n\n")
        
        f.write("Common Skills:\n")
        for skill in sorted(skill_analysis['common_skills']):
            f.write(f"  - {skill}\n")
        
        f.write("\nMissing Skills:\n")
        for skill in sorted(skill_analysis['missing_skills']):
            f.write(f"  - {skill}\n")
    
    print("Outputs generated successfully!")
    print()
    
    # Display summary
    print("=" * 60)
    print("EXECUTION SUMMARY")
    print("=" * 60)
    
    print(f"Processed {len(resumes_df)} resumes for {len(jobs_df)} job positions")
    print(f"Generated {sum(len(candidates) for candidates in rankings.values())} total candidate-job matches")
    print()
    
    print("KEY METRICS:")
    skill_coverage = evaluation_report['skill_analysis']['skill_coverage_rate']
    avg_score = evaluation_report['ranking_quality']['mean_score']
    high_score_pct = evaluation_report['ranking_quality']['high_score_percentage']
    
    print(f"  - Skill Coverage Rate: {skill_coverage:.1%}")
    print(f"  - Average Match Score: {avg_score:.3f}")
    print(f"  - High Score Candidates: {high_score_pct:.1%}")
    print()
    
    print("TOP CANDIDATES:")
    candidate_performance = {}
    for candidates in rankings.values():
        for candidate in candidates:
            name = candidate['candidate_name']
            if name not in candidate_performance:
                candidate_performance[name] = []
            candidate_performance[name].append(candidate['comprehensive_score'])
    
    candidate_avg_scores = {name: np.mean(scores) for name, scores in candidate_performance.items()}
    top_performers = sorted(candidate_avg_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    
    for i, (name, avg_score) in enumerate(top_performers, 1):
        print(f"  {i}. {name}: {avg_score:.3f}")
    print()
    
    print("MOST COMPETITIVE JOBS:")
    job_competition = {job: len(candidates) for job, candidates in rankings.items()}
    most_competitive = sorted(job_competition.items(), key=lambda x: x[1], reverse=True)[:3]
    
    for i, (job, count) in enumerate(most_competitive, 1):
        print(f"  {i}. {job}: {count} candidates")
    print()
    
    print("OUTPUT FILES GENERATED:")
    output_files = [
        'outputs/ranked_candidates.csv',
        'outputs/evaluation_report.json',
        'outputs/insights.txt',
        'outputs/job_summary.csv',
        'outputs/skill_analysis.txt'
    ]
    
    for file_path in output_files:
        if os.path.exists(file_path):
            print(f"  - {file_path}")
    
    print("\nVisualization files:")
    for plot_name, path in plot_paths.items():
        print(f"  - {path}")
    print()
    
    print("BUSINESS IMPACT:")
    total_candidates = len(resumes_df)
    total_jobs = len(jobs_df)
    total_matches = sum(len(candidates) for candidates in rankings.values())
    
    # Time savings estimation
    manual_screening_time = total_candidates * total_jobs * 15 / 60  # hours
    automated_screening_time = total_matches * 2 / 60  # hours
    time_saved = manual_screening_time - automated_screening_time
    
    print(f"  - Processing time saved: {time_saved:.1f} hours")
    print(f"  - Efficiency improvement: {(time_saved/manual_screening_time)*100:.1f}%")
    print(f"  - Consistent scoring across all candidates: Yes")
    print(f"  - Skill gap identification: Yes")
    print(f"  - Data-driven insights: Yes")
    print()
    
    print("=" * 60)
    print("EXECUTION COMPLETED SUCCESSFULLY!")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    print("\nNext steps:")
    print("1. Review the ranked_candidates.csv file for detailed rankings")
    print("2. Check insights.txt for system recommendations")
    print("3. Run the Streamlit dashboard: streamlit run app/dashboard.py")
    print("4. Open the Jupyter notebook for detailed analysis: jupyter notebook notebook/analysis.ipynb")

if __name__ == "__main__":
    main()
