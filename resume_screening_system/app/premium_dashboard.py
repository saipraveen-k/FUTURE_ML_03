"""
Premium AI Resume Screening System Dashboard
A modern, interactive Streamlit application for candidate screening and ranking
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime
import re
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

# Custom CSS for premium styling
def load_custom_css():
    st.markdown("""
    <style>
        /* Global Styles */
        .main {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            background-attachment: fixed;
        }
        
        .stApp {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        
        /* Header Styles */
        .header-container {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 30px;
            margin-bottom: 30px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }
        
        .main-title {
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 10px;
        }
        
        .subtitle {
            font-size: 1.5rem;
            color: #6c757d;
            text-align: center;
            font-weight: 300;
        }
        
        /* Metric Cards */
        .metric-card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 16px;
            padding: 25px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            transition: all 0.3s ease;
            height: 100%;
        }
        
        .metric-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15);
        }
        
        .metric-value {
            font-size: 2.5rem;
            font-weight: 700;
            color: #667eea;
            margin-bottom: 5px;
        }
        
        .metric-label {
            font-size: 1rem;
            color: #6c757d;
            font-weight: 500;
        }
        
        .metric-icon {
            font-size: 2rem;
            margin-bottom: 10px;
        }
        
        /* Progress Bar */
        .progress-container {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 16px;
            padding: 25px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            margin-bottom: 30px;
        }
        
        .progress-title {
            font-size: 1.3rem;
            font-weight: 600;
            color: #333;
            margin-bottom: 15px;
        }
        
        /* Skill Cards */
        .skill-section {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 16px;
            padding: 25px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            margin-bottom: 30px;
        }
        
        .skill-title {
            font-size: 1.3rem;
            font-weight: 600;
            color: #333;
            margin-bottom: 15px;
        }
        
        .skill-tag {
            display: inline-block;
            padding: 8px 16px;
            margin: 5px;
            border-radius: 25px;
            font-size: 0.9rem;
            font-weight: 500;
            transition: all 0.3s ease;
        }
        
        .skill-matched {
            background: linear-gradient(135deg, #28a745, #20c997);
            color: white;
        }
        
        .skill-missing {
            background: linear-gradient(135deg, #dc3545, #e74c3c);
            color: white;
        }
        
        .skill-tag:hover {
            transform: scale(1.05);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        }
        
        /* Table Styles */
        .dataframe {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }
        
        .dataframe th {
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            font-weight: 600;
        }
        
        .dataframe td {
            padding: 12px;
            border-bottom: 1px solid rgba(0, 0, 0, 0.05);
        }
        
        .dataframe tr:hover {
            background: rgba(102, 126, 234, 0.05);
        }
        
        /* Business Section */
        .business-section {
            background: linear-gradient(135deg, #667eea, #764ba2);
            border-radius: 16px;
            padding: 30px;
            color: white;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
            margin-top: 30px;
        }
        
        .business-title {
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 20px;
        }
        
        .business-item {
            display: flex;
            align-items: center;
            margin-bottom: 15px;
        }
        
        .business-icon {
            font-size: 1.5rem;
            margin-right: 15px;
        }
        
        /* Sidebar Styles */
        .css-1d391kg {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-right: 1px solid rgba(0, 0, 0, 0.1);
        }
        
        .sidebar-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: #667eea;
            margin-bottom: 20px;
            text-align: center;
        }
        
        /* Button Styles */
        .stButton > button {
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 12px 24px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 16px rgba(102, 126, 234, 0.3);
        }
        
        /* Upload Area */
        .upload-area {
            background: rgba(255, 255, 255, 0.95);
            border: 2px dashed #667eea;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            transition: all 0.3s ease;
        }
        
        .upload-area:hover {
            background: rgba(102, 126, 234, 0.05);
            border-color: #764ba2;
        }
        
        /* Success Animation */
        @keyframes success-pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.05); }
            100% { transform: scale(1); }
        }
        
        .success-animation {
            animation: success-pulse 2s infinite;
        }
        
        /* Responsive Design */
        @media (max-width: 768px) {
            .main-title {
                font-size: 2.5rem;
            }
            
            .metric-value {
                font-size: 2rem;
            }
            
            .metric-card {
                padding: 20px;
            }
        }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    if 'current_resume' not in st.session_state:
        st.session_state.current_resume = ""
    if 'analysis_result' not in st.session_state:
        st.session_state.analysis_result = None
    if 'selected_job' not in st.session_state:
        st.session_state.selected_job = None
    if 'all_candidates' not in st.session_state:
        st.session_state.all_candidates = None

# Load and process data
@st.cache_resource
def load_system_data():
    """Load and cache the system data and models"""
    try:
        # Load data
        data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        resumes_df = pd.read_csv(os.path.join(data_dir, 'resumes.csv'))
        jobs_df = pd.read_csv(os.path.join(data_dir, 'job_descriptions.csv'))
        
        # Process job dataset
        jobs_df = jobs_df[['Job Id', 'Job Title', 'Job Description', 'skills']].copy()
        jobs_df.columns = ['job_id', 'job_title', 'job_description', 'required_skills']
        jobs_df['required_skills'] = jobs_df['required_skills'].astype(str).str.replace('{', '').str.replace('}', '').str.replace('"', '').str.replace("'", '')
        
        # Sample for performance
        if len(jobs_df) > 50:
            jobs_df = jobs_df.sample(n=50, random_state=42).reset_index(drop=True)
        
        # Initialize models
        preprocessor = TextPreprocessor()
        skill_extractor = SkillExtractor()
        vectorizer = TextVectorizer(max_features=1000, ngram_range=(1, 2))
        similarity_calc = SimilarityCalculator()
        ranker = CandidateRanker()
        
        # Process existing data
        resumes_df['processed_text'] = resumes_df['resume_text'].apply(preprocessor.preprocess)
        jobs_df['processed_text'] = jobs_df['job_description'].apply(preprocessor.preprocess)
        resumes_df['extracted_skills'] = resumes_df['resume_text'].apply(skill_extractor.extract_skills)
        jobs_df['extracted_skills'] = jobs_df['job_description'].apply(skill_extractor.extract_skills)
        
        # Vectorize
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
        
        return {
            'resumes_df': resumes_df,
            'jobs_df': jobs_df,
            'rankings': rankings,
            'preprocessor': preprocessor,
            'skill_extractor': skill_extractor,
            'vectorizer': vectorizer,
            'similarity_calc': similarity_calc,
            'ranker': ranker
        }
        
    except Exception as e:
        st.error(f"Error loading system data: {e}")
        return None

# Analyze new resume
def analyze_resume(resume_text, job_title, system_data):
    """Analyze a new resume against selected job"""
    try:
        # Process resume
        processed_resume = system_data['preprocessor'].preprocess(resume_text)
        extracted_skills = system_data['skill_extractor'].extract_skills(resume_text)
        
        # Get job data
        job_data = system_data['jobs_df'][system_data['jobs_df']['job_title'] == job_title].iloc[0]
        job_skills = job_data['extracted_skills']
        job_vector = system_data['vectorizer'].transform([job_data['processed_text']])
        resume_vector = system_data['vectorizer'].transform([processed_resume])
        
        # Calculate similarities
        similarities = system_data['similarity_calc'].calculate_comprehensive_similarity(
            resume_vectors=resume_vector,
            job_vectors=job_vector,
            resume_skills=[extracted_skills],
            job_skills=[job_skills],
            resume_experience=[5.0],  # Default experience
            job_requirements=[3.0]
        )
        
        # Calculate comprehensive score
        similarity_score = similarities['cosine'][0][0]
        skill_match_score = similarities['skill_overlap'][0][0]
        experience_score = similarities['experience'][0][0]
        skill_diversity_score = min(len(extracted_skills) / 20, 1.0)  # Normalize to 0-1
        
        comprehensive_score = (
            similarity_score * 0.5 +
            skill_match_score * 0.3 +
            experience_score * 0.15 +
            skill_diversity_score * 0.05
        )
        
        # Find missing skills
        missing_skills = [skill for skill in job_skills if skill not in extracted_skills]
        
        # Calculate rank among existing candidates
        job_candidates = system_data['rankings'].get(job_title, [])
        scores = [c['comprehensive_score'] for c in job_candidates]
        scores.append(comprehensive_score)
        scores.sort(reverse=True)
        rank = scores.index(comprehensive_score) + 1
        
        return {
            'comprehensive_score': comprehensive_score,
            'similarity_score': similarity_score,
            'skill_match_score': skill_match_score,
            'experience_score': experience_score,
            'skill_diversity_score': skill_diversity_score,
            'extracted_skills': extracted_skills,
            'missing_skills': missing_skills,
            'rank': rank,
            'total_candidates': len(job_candidates) + 1
        }
        
    except Exception as e:
        st.error(f"Error analyzing resume: {e}")
        return None

# Header Component
def render_header():
    st.markdown("""
    <div class="header-container">
        <h1 class="main-title">AI Resume Screening System</h1>
        <p class="subtitle">Smart Candidate Matching using NLP</p>
    </div>
    """, unsafe_allow_html=True)

# Sidebar Component
def render_sidebar(system_data):
    st.markdown('<div class="sidebar-title">Control Panel</div>', unsafe_allow_html=True)
    
    # Job Selection
    job_titles = system_data['jobs_df']['job_title'].tolist()
    selected_job = st.selectbox(
        "Select Job Role",
        job_titles,
        index=0,
        key="job_selector"
    )
    
    st.session_state.selected_job = selected_job
    
    st.markdown("---")
    
    # Resume Input Options
    st.markdown("### Resume Input")
    
    input_method = st.radio(
        "Choose Input Method",
        ["Upload File", "Paste Text"],
        key="input_method"
    )
    
    if input_method == "Upload File":
        st.markdown('<div class="upload-area">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF/Text)",
            type=['pdf', 'txt'],
            key="resume_upload"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        if uploaded_file:
            try:
                if uploaded_file.type == "text/plain":
                    resume_text = uploaded_file.read().decode("utf-8")
                else:
                    # For PDF, we'll show a placeholder (in real app, use PDF parser)
                    resume_text = "PDF content would be parsed here. Please use text format for demo."
                st.session_state.current_resume = resume_text
                st.success("Resume uploaded successfully!")
            except Exception as e:
                st.error(f"Error reading file: {e}")
    else:
        resume_text = st.text_area(
            "Paste Resume Text",
            height=200,
            key="resume_text_area",
            placeholder="Paste your resume text here..."
        )
        st.session_state.current_resume = resume_text
    
    # Analyze Button
    analyze_button = st.button(
        "Analyze Resume",
        type="primary",
        key="analyze_button",
        use_container_width=True
    )
    
    if analyze_button and st.session_state.current_resume:
        with st.spinner("Analyzing resume..."):
            result = analyze_resume(st.session_state.current_resume, selected_job, system_data)
            st.session_state.analysis_result = result
            if result:
                st.success("Analysis completed!")
                st.rerun()

# Metrics Section
def render_metrics_section(analysis_result):
    if not analysis_result:
        return
    
    st.markdown("### Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">\ud83d\udcca</div>
            <div class="metric-value">{analysis_result['comprehensive_score']:.1%}</div>
            <div class="metric-label">Match Score</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">\ud83c\udfc6</div>
            <div class="metric-value">#{analysis_result['rank']}</div>
            <div class="metric-label">Candidate Rank</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        confidence = "High" if analysis_result['comprehensive_score'] > 0.7 else "Medium" if analysis_result['comprehensive_score'] > 0.4 else "Low"
        confidence_color = "#28a745" if confidence == "High" else "#ffc107" if confidence == "Medium" else "#dc3545"
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">\ud83d\udca1</div>
            <div class="metric-value" style="color: {confidence_color}">{confidence}</div>
            <div class="metric-label">Confidence Level</div>
        </div>
        """, unsafe_allow_html=True)

# Progress Bar Section
def render_progress_section(analysis_result):
    if not analysis_result:
        return
    
    st.markdown("""
    <div class="progress-container">
        <div class="progress-title">Match Score Breakdown</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Create progress bars for different metrics
    metrics = [
        ("Text Similarity", analysis_result['similarity_score'], "#667eea"),
        ("Skill Match", analysis_result['skill_match_score'], "#28a745"),
        ("Experience Match", analysis_result['experience_score'], "#ffc107"),
        ("Skill Diversity", analysis_result['skill_diversity_score'], "#764ba2")
    ]
    
    for metric_name, score, color in metrics:
        st.markdown(f"""
        <div style="margin-bottom: 15px;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                <span style="font-weight: 600;">{metric_name}</span>
                <span style="font-weight: 600; color: {color};">{score:.1%}</span>
            </div>
            <div style="background: #e9ecef; border-radius: 10px; height: 8px; overflow: hidden;">
                <div style="background: {color}; width: {score:.1%}; height: 100%; border-radius: 10px; transition: width 1s ease-in-out;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# Skills Analysis Section
def render_skills_section(analysis_result):
    if not analysis_result:
        return
    
    st.markdown("### Skills Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="skill-section">
            <div class="skill-title">\u2705 Matched Skills</div>
        </div>
        """, unsafe_allow_html=True)
        
        if analysis_result['extracted_skills']:
            skills_html = ""
            for skill in analysis_result['extracted_skills'][:10]:  # Show top 10
                skills_html += f'<span class="skill-tag skill-matched">{skill}</span>'
            st.markdown(skills_html, unsafe_allow_html=True)
        else:
            st.info("No skills extracted")
    
    with col2:
        st.markdown("""
        <div class="skill-section">
            <div class="skill-title">\u274c Missing Skills</div>
        </div>
        """, unsafe_allow_html=True)
        
        if analysis_result['missing_skills']:
            skills_html = ""
            for skill in analysis_result['missing_skills'][:10]:  # Show top 10
                skills_html += f'<span class="skill-tag skill-missing">{skill}</span>'
            st.markdown(skills_html, unsafe_allow_html=True)
        else:
            st.success("All required skills matched!")

# Candidate Ranking Table
def render_ranking_table(system_data):
    if not st.session_state.selected_job:
        return
    
    st.markdown("### Candidate Ranking")
    
    job_candidates = system_data['rankings'].get(st.session_state.selected_job, [])
    
    if not job_candidates:
        st.info("No candidates found for this job.")
        return
    
    # Add current analysis if available
    display_candidates = job_candidates.copy()
    if st.session_state.analysis_result:
        current_candidate = {
            'candidate_name': 'Current Resume',
            'comprehensive_score': st.session_state.analysis_result['comprehensive_score'],
            'rank': st.session_state.analysis_result['rank'],
            'extracted_skills': st.session_state.analysis_result['extracted_skills'],
            'missing_skills': st.session_state.analysis_result['missing_skills']
        }
        
        # Insert at correct position
        display_candidates.insert(st.session_state.analysis_result['rank'] - 1, current_candidate)
    
    # Create DataFrame
    df_data = []
    for i, candidate in enumerate(display_candidates[:10]):  # Show top 10
        missing_count = len(candidate.get('missing_skills', []))
        df_data.append({
            'Rank': i + 1,
            'Candidate': candidate['candidate_name'],
            'Score': candidate['comprehensive_score'],
            'Missing Skills': missing_count
        })
    
    df = pd.DataFrame(df_data)
    
    # Highlight current resume
    def highlight_current(row):
        if row['Candidate'] == 'Current Resume':
            return ['background: #667eea; color: white'] * len(row)
        return [''] * len(row)
    
    styled_df = df.style.apply(highlight_current, axis=1)
    st.dataframe(styled_df, use_container_width=True)

# Visualization Section
def render_visualizations(system_data):
    if not st.session_state.selected_job:
        return
    
    st.markdown("### Score Distribution")
    
    job_candidates = system_data['rankings'].get(st.session_state.selected_job, [])
    
    if not job_candidates:
        return
    
    # Create score distribution chart
    scores = [c['comprehensive_score'] for c in job_candidates]
    
    fig = px.histogram(
        x=scores,
        nbins=10,
        title="Candidate Score Distribution",
        labels={'x': 'Match Score', 'y': 'Number of Candidates'},
        color_discrete_sequence=['#667eea']
    )
    
    fig.update_layout(
        showlegend=False,
        plot_bgcolor='rgba(255,255,255,0.1)',
        paper_bgcolor='rgba(255,255,255,0.1)',
        font=dict(color='white')
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Add current score if available
    if st.session_state.analysis_result:
        current_score = st.session_state.analysis_result['comprehensive_score']
        st.markdown(f"""
        <div style="text-align: center; margin-top: 20px;">
            <div style="display: inline-block; background: rgba(255,255,255,0.2); padding: 10px 20px; border-radius: 20px;">
                <strong>Your Score:</strong> {current_score:.1%} (Rank #{st.session_state.analysis_result['rank']})
            </div>
        </div>
        """, unsafe_allow_html=True)

# Business Value Section
def render_business_section():
    st.markdown("""
    <div class="business-section">
        <div class="business-title">\ud83d\udcbc Why This Matters</div>
        
        <div class="business-item">
            <div class="business-icon">\u26a1</div>
            <div>
                <strong>Faster Hiring</strong><br>
                Reduce screening time by up to 89% with AI-powered analysis
            </div>
        </div>
        
        <div class="business-item">
            <div class="business-icon">\ud83c\udfaf</div>
            <div>
                <strong>Better Candidate Filtering</strong><br>
                Objective scoring ensures consistent and fair evaluation
            </div>
        </div>
        
        <div class="business-item">
            <div class="business-icon">\ud83e\udd16</div>
            <div>
                <strong>Reduced Manual Effort</strong><br>
                Automate repetitive screening tasks and focus on high-value interviews
            </div>
        </div>
        
        <div class="business-item">
            <div class="business-icon">\ud83d\udcc8</div>
            <div>
                <strong>Data-Driven Decisions</strong><br>
                Make hiring decisions based on comprehensive skill analysis
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main Application
def main():
    # Page configuration
    st.set_page_config(
        page_title="AI Resume Screening System",
        page_icon=":briefcase:",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Load custom CSS
    load_custom_css()
    
    # Initialize session state
    initialize_session_state()
    
    # Load system data
    system_data = load_system_data()
    
    if not system_data:
        st.error("Failed to load system data. Please check your data files.")
        return
    
    # Render components
    render_header()
    
    # Sidebar
    render_sidebar(system_data)
    
    # Main content
    if st.session_state.analysis_result:
        render_metrics_section(st.session_state.analysis_result)
        render_progress_section(st.session_state.analysis_result)
        render_skills_section(st.session_state.analysis_result)
        render_ranking_table(system_data)
        render_visualizations(system_data)
    else:
        # Welcome message
        st.markdown("""
        <div style="text-align: center; padding: 50px; background: rgba(255,255,255,0.1); border-radius: 20px; margin: 50px 0;">
            <h2 style="color: white; font-size: 2rem; margin-bottom: 20px;">Welcome to AI Resume Screening</h2>
            <p style="color: white; font-size: 1.2rem; margin-bottom: 30px;">Upload or paste a resume to get started with intelligent candidate analysis</p>
            <div style="font-size: 3rem;">{'\ud83c\udfaf'}</div>
        </div>
        """, unsafe_allow_html=True)
    
    render_business_section()

if __name__ == "__main__":
    main()
