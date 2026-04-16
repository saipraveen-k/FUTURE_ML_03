"""
Resume Screening System - Streamlit Dashboard

This interactive dashboard allows users to:
- Upload and analyze resumes
- Select job roles
- View candidate rankings and scores
- Analyze skill gaps
- Generate insights and reports
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Import our modules
from preprocess import TextPreprocessor
from skill_extraction import SkillExtractor
from vectorize import TextVectorizer
from similarity import SimilarityCalculator
from ranking import CandidateRanker
from evaluate import SystemEvaluator

# Page configuration
st.set_page_config(
    page_title="Resume Screening System",
    page_icon=":briefcase:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .skill-tag {
        display: inline-block;
        background-color: #e3f2fd;
        color: #1565c0;
        padding: 0.25rem 0.5rem;
        margin: 0.1rem;
        border-radius: 0.25rem;
        font-size: 0.875rem;
    }
    .missing-skill {
        background-color: #ffebee;
        color: #c62828;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = False
if 'rankings' not in st.session_state:
    st.session_state.rankings = None
if 'evaluation_report' not in st.session_state:
    st.session_state.evaluation_report = None

@st.cache_data
def load_data():
    """Load and cache the datasets."""
    try:
        # Get the correct path to data files
        data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        resumes_df = pd.read_csv(os.path.join(data_dir, 'resumes.csv'))
        jobs_df = pd.read_csv(os.path.join(data_dir, 'job_descriptions.csv'))
        
        # Process the new job dataset format
        # Map columns to expected format
        jobs_df = jobs_df[['Job Id', 'Job Title', 'Job Description', 'skills']].copy()
        jobs_df.columns = ['job_id', 'job_title', 'job_description', 'required_skills']
        
        # Clean up the skills column - remove quotes and extra formatting
        jobs_df['required_skills'] = jobs_df['required_skills'].astype(str).str.replace('{', '').str.replace('}', '').str.replace('"', '').str.replace("'", '')
        
        # Take a sample of the dataset for manageable processing
        if len(jobs_df) > 50:
            jobs_df = jobs_df.sample(n=50, random_state=42).reset_index(drop=True)
        
        return resumes_df, jobs_df
    except FileNotFoundError:
        st.error("Data files not found. Please ensure the data files are in the correct location.")
        return None, None

@st.cache_resource
def initialize_modules():
    """Initialize and cache the processing modules."""
    preprocessor = TextPreprocessor()
    skill_extractor = SkillExtractor()
    vectorizer = TextVectorizer(max_features=1000, ngram_range=(1, 2))
    similarity_calc = SimilarityCalculator()
    ranker = CandidateRanker()
    evaluator = SystemEvaluator()
    
    return preprocessor, skill_extractor, vectorizer, similarity_calc, ranker, evaluator

def process_data(resumes_df, jobs_df, preprocessor, skill_extractor, vectorizer, similarity_calc, ranker):
    """Process the data and generate rankings."""
    with st.spinner("Processing data... This may take a few moments."):
        # Preprocess texts
        resumes_df['processed_text'] = resumes_df['resume_text'].apply(preprocessor.preprocess)
        jobs_df['processed_text'] = jobs_df['job_description'].apply(preprocessor.preprocess)
        
        # Extract skills
        resumes_df['extracted_skills'] = resumes_df['resume_text'].apply(skill_extractor.extract_skills)
        jobs_df['extracted_skills'] = jobs_df['job_description'].apply(skill_extractor.extract_skills)
        
        # Vectorize texts
        all_texts = resumes_df['processed_text'].tolist() + jobs_df['processed_text'].tolist()
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        
        n_resumes = len(resumes_df)
        resume_vectors = tfidf_matrix[:n_resumes]
        job_vectors = tfidf_matrix[n_resumes:]
        
        # Calculate similarities
        similarities = similarity_calc.calculate_comprehensive_similarity(
            resume_vectors=resume_vectors,
            job_vectors=job_vectors,
            resume_skills=resumes_df['extracted_skills'].tolist(),
            job_skills=jobs_df['extracted_skills'].tolist(),
            resume_experience=resumes_df['experience_years'].tolist(),
            job_requirements=[3.0] * len(jobs_df)
        )
        
        # Prepare data for ranking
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
        
        return resumes_df, jobs_df, rankings

def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<h1 class="main-header">:briefcase: Resume Screening System</h1>', unsafe_allow_html=True)
    
    # Load data
    resumes_df, jobs_df = load_data()
    if resumes_df is None or jobs_df is None:
        st.stop()
    
    # Initialize modules
    preprocessor, skill_extractor, vectorizer, similarity_calc, ranker, evaluator = initialize_modules()
    
    # Sidebar
    st.sidebar.title("Dashboard Controls")
    
    # Data processing button
    if st.sidebar.button("Process Data & Generate Rankings", type="primary"):
        resumes_df, jobs_df, rankings = process_data(resumes_df, jobs_df, preprocessor, skill_extractor, vectorizer, similarity_calc, ranker)
        
        st.session_state.processed_data = True
        st.session_state.rankings = rankings
        st.session_state.resumes_df = resumes_df
        st.session_state.jobs_df = jobs_df
        
        # Generate evaluation report
        evaluation_report = evaluator.generate_comprehensive_report(
            rankings=rankings,
            candidates_skills=resumes_df['extracted_skills'].tolist(),
            jobs_skills=jobs_df['extracted_skills'].tolist()
        )
        st.session_state.evaluation_report = evaluation_report
        
        st.sidebar.success("Data processed successfully!")
    
    # Main content
    if st.session_state.processed_data:
        rankings = st.session_state.rankings
        resumes_df = st.session_state.resumes_df
        jobs_df = st.session_state.jobs_df
        evaluation_report = st.session_state.evaluation_report
        
        # Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Job Rankings", "Candidate Analysis", "Skill Analysis", "System Insights"])
        
        with tab1:
            st.header("System Overview")
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_candidates = len(resumes_df)
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{total_candidates}</h3>
                    <p>Total Candidates</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                total_jobs = len(jobs_df)
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{total_jobs}</h3>
                    <p>Total Jobs</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                skill_coverage = evaluation_report['skill_analysis']['skill_coverage_rate']
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{skill_coverage:.1%}</h3>
                    <p>Skill Coverage</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                avg_score = evaluation_report['ranking_quality']['mean_score']
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{avg_score:.3f}</h3>
                    <p>Average Score</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Score distribution
            st.subheader("Score Distribution")
            
            all_scores = []
            for candidates in rankings.values():
                all_scores.extend([c['comprehensive_score'] for c in candidates])
            
            fig = px.histogram(
                x=all_scores,
                nbins=20,
                title="Distribution of Candidate Scores",
                labels={'x': 'Score', 'y': 'Count'},
                color_discrete_sequence=['#1f77b4']
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Top jobs by candidate interest
            st.subheader("Job Popularity")
            
            job_candidate_counts = {job: len(candidates) for job, candidates in rankings.items()}
            job_df = pd.DataFrame(list(job_candidate_counts.items()), columns=['Job', 'Candidates'])
            job_df = job_df.sort_values('Candidates', ascending=True)
            
            fig = px.bar(
                job_df,
                x='Candidates',
                y='Job',
                orientation='h',
                title="Number of Candidates per Job",
                color_discrete_sequence=['#ff7f0e']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.header("Job Rankings")
            
            # Job selection
            selected_job = st.selectbox("Select a Job:", list(rankings.keys()))
            
            if selected_job:
                job_candidates = rankings[selected_job]
                
                # Display top candidates
                st.subheader(f"Top Candidates for {selected_job}")
                
                # Create candidate table
                candidate_data = []
                for candidate in job_candidates:
                    candidate_data.append({
                        'Rank': candidate['rank'],
                        'Name': candidate['candidate_name'],
                        'Score': candidate['comprehensive_score'],
                        'Experience': candidate['experience_years'],
                        'Skill Match': candidate['skill_match_score'],
                        'Similarity': candidate['similarity_score']
                    })
                
                candidate_df = pd.DataFrame(candidate_data)
                
                # Format scores
                candidate_df['Score'] = candidate_df['Score'].round(3)
                candidate_df['Skill Match'] = candidate_df['Skill Match'].round(3)
                candidate_df['Similarity'] = candidate_df['Similarity'].round(3)
                
                st.dataframe(candidate_df, use_container_width=True)
                
                # Detailed candidate view
                st.subheader("Candidate Details")
                
                selected_candidate = st.selectbox(
                    "Select a candidate for details:",
                    options=[c['candidate_name'] for c in job_candidates],
                    format_func=lambda x: f"{x} (Rank: {next(c['rank'] for c in job_candidates if c['candidate_name'] == x)})"
                )
                
                if selected_candidate:
                    candidate = next(c for c in job_candidates if c['candidate_name'] == selected_candidate)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Candidate Information**")
                        st.write(f"**Name:** {candidate['candidate_name']}")
                        st.write(f"**Email:** {candidate['email']}")
                        st.write(f"**Phone:** {candidate['phone']}")
                        st.write(f"**Experience:** {candidate['experience_years']} years")
                        
                        st.write("**Score Breakdown**")
                        st.write(f"**Overall Score:** {candidate['comprehensive_score']:.3f}")
                        st.write(f"**Skill Match:** {candidate['skill_match_score']:.3f}")
                        st.write(f"**Text Similarity:** {candidate['similarity_score']:.3f}")
                        st.write(f"**Experience Match:** {candidate['experience_match_score']:.3f}")
                        st.write(f"**Skill Diversity:** {candidate['skill_diversity_score']:.3f}")
                    
                    with col2:
                        st.write("**Extracted Skills**")
                        skills_html = ""
                        for skill in candidate['extracted_skills']:
                            skills_html += f'<span class="skill-tag">{skill}</span>'
                        st.markdown(skills_html, unsafe_allow_html=True)
                        
                        st.write("**Missing Skills**")
                        if candidate['missing_skills']:
                            missing_html = ""
                            for skill in candidate['missing_skills']:
                                missing_html += f'<span class="skill-tag missing-skill">{skill}</span>'
                            st.markdown(missing_html, unsafe_allow_html=True)
                        else:
                            st.write("No missing skills!")
        
        with tab3:
            st.header("Candidate Analysis")
            
            # Candidate performance overview
            st.subheader("Candidate Performance Across All Jobs")
            
            candidate_performance = {}
            for candidates in rankings.values():
                for candidate in candidates:
                    name = candidate['candidate_name']
                    if name not in candidate_performance:
                        candidate_performance[name] = []
                    candidate_performance[name].append(candidate['comprehensive_score'])
            
            # Calculate average scores
            candidate_avg_scores = {name: np.mean(scores) for name, scores in candidate_performance.items()}
            candidate_max_scores = {name: np.max(scores) for name, scores in candidate_performance.items()}
            candidate_job_counts = {name: len(scores) for name, scores in candidate_performance.items()}
            
            performance_df = pd.DataFrame({
                'Candidate': list(candidate_avg_scores.keys()),
                'Average Score': list(candidate_avg_scores.values()),
                'Best Score': list(candidate_max_scores.values()),
                'Jobs Applied': list(candidate_job_counts.values())
            }).sort_values('Average Score', ascending=False)
            
            # Format scores
            performance_df['Average Score'] = performance_df['Average Score'].round(3)
            performance_df['Best Score'] = performance_df['Best Score'].round(3)
            
            st.dataframe(performance_df, use_container_width=True)
            
            # Top performers chart
            st.subheader("Top Performing Candidates")
            
            top_performers = performance_df.head(10)
            
            fig = px.bar(
                top_performers,
                x='Average Score',
                y='Candidate',
                orientation='h',
                title="Top 10 Candidates by Average Score",
                color='Average Score',
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Experience vs Score analysis
            st.subheader("Experience vs Score Analysis")
            
            candidate_experience = {}
            for candidates in rankings.values():
                for candidate in candidates:
                    name = candidate['candidate_name']
                    if name not in candidate_experience:
                        candidate_experience[name] = candidate['experience_years']
            
            exp_score_df = pd.DataFrame({
                'Candidate': list(candidate_avg_scores.keys()),
                'Experience': [candidate_experience[name] for name in candidate_avg_scores.keys()],
                'Average Score': list(candidate_avg_scores.values())
            })
            
            fig = px.scatter(
                exp_score_df,
                x='Experience',
                y='Average Score',
                hover_data=['Candidate'],
                title="Experience Years vs Average Score",
                color_discrete_sequence=['#2ca02c']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.header("Skill Analysis")
            
            # Skill coverage metrics
            st.subheader("Skill Coverage Analysis")
            
            skill_analysis = evaluation_report['skill_analysis']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Job Skills", skill_analysis['total_job_skills'])
                st.metric("Total Candidate Skills", skill_analysis['total_candidate_skills'])
                st.metric("Covered Skills", skill_analysis['covered_skills'])
                st.metric("Uncovered Skills", skill_analysis['uncovered_skills'])
            
            with col2:
                st.metric("Skill Coverage Rate", f"{skill_analysis['skill_coverage_rate']:.1%}")
                
                if skill_analysis.get('top_5_skills'):
                    st.write("**Top 5 Most Common Skills**")
                    for skill, count in skill_analysis['top_5_skills']:
                        st.write(f"**{skill}**: {count} candidates")
            
            # Skill gap analysis
            st.subheader("Skill Gap Analysis")
            
            gap_analysis = skill_analysis['gap_analysis']
            
            if gap_analysis['critical_missing_skills']:
                st.write("**Critical Missing Skills** (appearing in >50% of jobs):")
                critical_skills_html = ""
                for skill in gap_analysis['critical_missing_skills']:
                    critical_skills_html += f'<span class="skill-tag missing-skill">{skill}</span>'
                st.markdown(critical_skills_html, unsafe_allow_html=True)
            
            # Missing skills frequency
            if gap_analysis['overall_missing_skills']:
                st.write("**Missing Skills Frequency**")
                
                missing_skills_df = pd.DataFrame(
                    list(gap_analysis['overall_missing_skills'].items()),
                    columns=['Skill', 'Frequency']
                ).head(10)
                
                fig = px.bar(
                    missing_skills_df,
                    x='Frequency',
                    y='Skill',
                    orientation='h',
                    title="Top 10 Missing Skills",
                    color_discrete_sequence=['#d62728']
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Skill diversity analysis
            st.subheader("Skill Diversity Analysis")
            
            all_candidates = []
            for candidates in rankings.values():
                all_candidates.extend(candidates)
            
            diversity_scores = [c['skill_diversity_score'] for c in all_candidates]
            
            fig = px.histogram(
                x=diversity_scores,
                nbins=15,
                title="Skill Diversity Score Distribution",
                labels={'x': 'Diversity Score', 'y': 'Count'},
                color_discrete_sequence=['#9467bd']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab5:
            st.header("System Insights")
            
            # System performance metrics
            st.subheader("System Performance")
            
            ranking_quality = evaluation_report['ranking_quality']
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean Score", f"{ranking_quality['mean_score']:.3f}")
            
            with col2:
                st.metric("Score Range", f"{ranking_quality['score_range']:.3f}")
            
            with col3:
                st.metric("High Score %", f"{ranking_quality['high_score_percentage']:.1%}")
            
            with col4:
                st.metric("Low Score %", f"{ranking_quality['low_score_percentage']:.1%}")
            
            # Score distribution breakdown
            st.subheader("Score Distribution Breakdown")
            
            score_categories = ['High (>0.7)', 'Medium (0.4-0.7)', 'Low (<0.4)']
            score_percentages = [
                ranking_quality['high_score_percentage'],
                ranking_quality['medium_score_percentage'],
                ranking_quality['low_score_percentage']
            ]
            
            fig = go.Figure(data=[go.Pie(labels=score_categories, values=score_percentages)])
            fig.update_layout(title="Score Distribution Categories")
            st.plotly_chart(fig, use_container_width=True)
            
            # Recommendations
            st.subheader("System Recommendations")
            
            recommendations = evaluation_report['recommendations']
            
            if recommendations:
                for i, recommendation in enumerate(recommendations, 1):
                    st.write(f"**{i}.** {recommendation}")
            else:
                st.write("No specific recommendations at this time.")
            
            # Business impact
            st.subheader("Business Impact Analysis")
            
            total_candidates = len(resumes_df)
            total_jobs = len(jobs_df)
            total_matches = sum(len(candidates) for candidates in rankings.values())
            
            # Time savings estimation
            manual_screening_time = total_candidates * total_jobs * 15 / 60  # hours
            automated_screening_time = total_matches * 2 / 60  # hours
            time_saved = manual_screening_time - automated_screening_time
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Matches", total_matches)
                st.metric("Avg Matches per Job", f"{total_matches/total_jobs:.1f}")
                st.metric("Time Saved (hours)", f"{time_saved:.1f}")
            
            with col2:
                st.metric("Manual Screening Time (hrs)", f"{manual_screening_time:.1f}")
                st.metric("Automated Review Time (hrs)", f"{automated_screening_time:.1f}")
                st.metric("Efficiency Improvement", f"{(time_saved/manual_screening_time)*100:.1f}%")
            
            # Export functionality
            st.subheader("Export Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("Export Rankings (CSV)"):
                    # Create CSV data
                    csv_data = []
                    for job_title, candidates in rankings.items():
                        for candidate in candidates:
                            csv_data.append({
                                'Job Title': job_title,
                                'Rank': candidate['rank'],
                                'Candidate Name': candidate['candidate_name'],
                                'Email': candidate['email'],
                                'Score': candidate['comprehensive_score'],
                                'Skills': ', '.join(candidate['extracted_skills']),
                                'Missing Skills': ', '.join(candidate['missing_skills'])
                            })
                    
                    export_df = pd.DataFrame(csv_data)
                    csv = export_df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"rankings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
            
            with col2:
                if st.button("Export Summary (TXT)"):
                    summary_text = f"""
Resume Screening System - Summary Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SYSTEM METRICS:
- Total Candidates: {total_candidates}
- Total Jobs: {total_jobs}
- Total Matches: {total_matches}
- Skill Coverage Rate: {skill_analysis['skill_coverage_rate']:.1%}
- Average Score: {ranking_quality['mean_score']:.3f}

TOP CANDIDATES:
{performance_df.head(5).to_string()}

RECOMMENDATIONS:
{chr(10).join([f"{i+1}. {rec}" for i, rec in enumerate(recommendations)])}
                    """
                    st.download_button(
                        label="Download Summary",
                        data=summary_text,
                        file_name=f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
            
            with col3:
                if st.button("Reset System"):
                    st.session_state.processed_data = False
                    st.session_state.rankings = None
                    st.session_state.evaluation_report = None
                    st.experimental_rerun()
    
    else:
        # Initial screen
        st.info("Click 'Process Data & Generate Rankings' in the sidebar to start the analysis.")
        
        # Show data preview
        st.subheader("Data Preview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Resumes Data**")
            st.dataframe(resumes_df.head(), use_container_width=True)
        
        with col2:
            st.write("**Job Descriptions**")
            st.dataframe(jobs_df.head(), use_container_width=True)
        
        # System features
        st.subheader("System Features")
        
        features = [
            "Automated skill extraction using NLP",
            "TF-IDF vectorization for text similarity",
            "Comprehensive candidate ranking system",
            "Skill gap analysis and identification",
            "Interactive visualizations and insights",
            "Export functionality for results"
        ]
        
        for feature in features:
            st.write(f"**{feature}**")

if __name__ == "__main__":
    main()
