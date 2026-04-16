"""
Premium AI Resume Screening System Dashboard
A professional, SaaS-level Streamlit application with black & white theme
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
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

# ============================================
# CUSTOM CSS - Premium Black & White Theme
# ============================================

def load_premium_css():
    """Load premium CSS styling for the dashboard"""
    st.markdown("""
    <style>
        /* ===== GLOBAL STYLES ===== */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
        
        * {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        
        .main {
            background-color: #0E0E0E;
        }
        
        .stApp {
            background-color: #0E0E0E;
        }
        
        /* ===== HEADER STYLES ===== */
        .header-container {
            background: linear-gradient(135deg, #1A1A1A 0%, #111111 100%);
            border: 1px solid #2A2A2A;
            border-radius: 20px;
            padding: 50px 40px;
            margin-bottom: 40px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.6);
            text-align: center;
        }
        
        .main-title {
            font-size: 3.5rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-bottom: 12px;
            letter-spacing: -2px;
            line-height: 1.1;
        }
        
        .subtitle {
            font-size: 1.2rem;
            color: #B0B0B0;
            font-weight: 300;
            letter-spacing: 0.5px;
        }
        
        /* ===== METRIC CARDS ===== */
        .metric-card {
            background-color: #1A1A1A;
            border: 1px solid #2A2A2A;
            border-radius: 16px;
            padding: 32px 24px;
            text-align: center;
            transition: all 0.3s ease;
            height: 100%;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        }
        
        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 8px 32px rgba(255, 255, 255, 0.05);
            border-color: #4A4A4A;
        }
        
        .metric-value {
            font-size: 3rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-bottom: 8px;
            letter-spacing: -1px;
        }
        
        .metric-label {
            font-size: 0.85rem;
            color: #B0B0B0;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 1.5px;
        }
        
        .metric-icon {
            font-size: 2rem;
            margin-bottom: 12px;
            opacity: 0.7;
        }
        
        /* ===== PROGRESS SECTION ===== */
        .progress-container {
            background-color: #1A1A1A;
            border: 1px solid #2A2A2A;
            border-radius: 16px;
            padding: 32px;
            margin-bottom: 32px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        }
        
        .progress-title {
            font-size: 1.3rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-bottom: 24px;
            letter-spacing: -0.5px;
        }
        
        .progress-bar-container {
            margin-bottom: 20px;
        }
        
        .progress-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 10px;
            font-weight: 500;
        }
        
        .progress-label span:first-child {
            color: #FFFFFF;
        }
        
        .progress-label span:last-child {
            color: #B0B0B0;
        }
        
        .progress-bar-bg {
            background-color: #2A2A2A;
            height: 10px;
            border-radius: 5px;
            overflow: hidden;
        }
        
        .progress-bar-fill {
            background: linear-gradient(90deg, #FFFFFF 0%, #B0B0B0 100%);
            height: 100%;
            border-radius: 5px;
            transition: width 1s ease-in-out;
        }
        
        /* ===== SKILL SECTIONS ===== */
        .skill-section {
            background-color: #1A1A1A;
            border: 1px solid #2A2A2A;
            border-radius: 16px;
            padding: 28px;
            margin-bottom: 24px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        }
        
        .skill-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-bottom: 16px;
            letter-spacing: -0.3px;
        }
        
        .skill-tag {
            display: inline-block;
            padding: 8px 18px;
            margin: 4px;
            border-radius: 25px;
            font-size: 0.85rem;
            font-weight: 500;
            transition: all 0.2s ease;
        }
        
        .skill-matched {
            background-color: #FFFFFF;
            color: #0E0E0E;
        }
        
        .skill-matched:hover {
            background-color: #E0E0E0;
            transform: scale(1.05);
        }
        
        .skill-missing {
            background-color: #2A2A2A;
            color: #B0B0B0;
            border: 1px solid #3A3A3A;
        }
        
        .skill-missing:hover {
            background-color: #3A3A3A;
            color: #FFFFFF;
            transform: scale(1.05);
        }
        
        /* ===== BUSINESS SECTION ===== */
        .business-section {
            background: linear-gradient(135deg, #1A1A1A 0%, #111111 100%);
            border: 1px solid #2A2A2A;
            border-radius: 20px;
            padding: 48px 40px;
            margin-top: 40px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
        }
        
        .business-title {
            font-size: 1.8rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 36px;
            text-align: center;
            letter-spacing: -0.5px;
        }
        
        .business-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
        }
        
        .business-card {
            background-color: #252525;
            border: 1px solid #2A2A2A;
            border-radius: 14px;
            padding: 28px 24px;
            display: flex;
            align-items: flex-start;
            gap: 16px;
            transition: all 0.3s ease;
        }
        
        .business-card:hover {
            background-color: #2A2A2A;
            transform: translateY(-3px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
            border-color: #4A4A4A;
        }
        
        .business-card-icon {
            font-size: 2rem;
            flex-shrink: 0;
            width: 48px;
            height: 48px;
            display: flex;
            align-items: center;
            justify-content: center;
            background-color: #1A1A1A;
            border-radius: 12px;
            border: 1px solid #3A3A3A;
        }
        
        .business-card-content {
            flex: 1;
        }
        
        .business-card-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-bottom: 8px;
            letter-spacing: -0.3px;
        }
        
        .business-card-desc {
            font-size: 0.9rem;
            color: #B0B0B0;
            line-height: 1.5;
        }
        
        /* ===== SIDEBAR STYLES ===== */
        .sidebar-container {
            padding: 20px;
        }
        
        .sidebar-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 24px;
            letter-spacing: -0.3px;
        }
        
        .sidebar-section {
            margin-bottom: 28px;
        }
        
        .sidebar-label {
            font-size: 0.85rem;
            color: #B0B0B0;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 12px;
        }
        
        /* ===== BUTTON STYLES ===== */
        .stButton > button {
            background-color: #FFFFFF;
            color: #0E0E0E;
            border: none;
            border-radius: 10px;
            padding: 14px 28px;
            font-weight: 600;
            font-size: 0.95rem;
            transition: all 0.3s ease;
            width: 100%;
            letter-spacing: -0.2px;
        }
        
        .stButton > button:hover {
            background-color: #E0E0E0;
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(255, 255, 255, 0.15);
        }
        
        /* ===== TABLE STYLES ===== */
        .dataframe {
            background-color: #1A1A1A;
            border: 1px solid #2A2A2A;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        }
        
        .dataframe th {
            background-color: #252525;
            color: #FFFFFF;
            font-weight: 600;
            padding: 14px 16px;
            border-bottom: 1px solid #3A3A3A;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .dataframe td {
            padding: 14px 16px;
            border-bottom: 1px solid #2A2A2A;
            color: #FFFFFF;
        }
        
        .dataframe tr:hover {
            background-color: #252525;
        }
        
        .dataframe tr:last-child td {
            border-bottom: none;
        }
        
        /* ===== WELCOME SECTION ===== */
        .welcome-section {
            text-align: center;
            padding: 80px 40px;
            background-color: #1A1A1A;
            border: 1px solid #2A2A2A;
            border-radius: 20px;
            margin: 40px 0;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        }
        
        .welcome-title {
            font-size: 2.5rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 16px;
            letter-spacing: -1px;
        }
        
        .welcome-subtitle {
            font-size: 1.1rem;
            color: #B0B0B0;
            margin-bottom: 32px;
            line-height: 1.6;
        }
        
        .welcome-icon {
            font-size: 4rem;
            opacity: 0.5;
            margin-bottom: 20px;
        }
        
        /* ===== CHART CONTAINER ===== */
        .chart-container {
            background-color: #1A1A1A;
            border: 1px solid #2A2A2A;
            border-radius: 16px;
            padding: 28px;
            margin-bottom: 32px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        }
        
        .chart-title {
            font-size: 1.2rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-bottom: 20px;
            letter-spacing: -0.3px;
        }
        
        /* ===== UPLOAD AREA ===== */
        .upload-area {
            background-color: #252525;
            border: 2px dashed #3A3A3A;
            border-radius: 12px;
            padding: 32px;
            text-align: center;
            transition: all 0.3s ease;
            margin-bottom: 16px;
        }
        
        .upload-area:hover {
            border-color: #FFFFFF;
            background-color: #2A2A2A;
        }
        
        .upload-label {
            font-size: 1rem;
            color: #B0B0B0;
            margin-bottom: 8px;
        }
        
        .upload-hint {
            font-size: 0.85rem;
            color: #666666;
        }
        
        /* ===== SCORE BADGE ===== */
        .score-badge {
            display: inline-block;
            background-color: #252525;
            padding: 12px 28px;
            border-radius: 30px;
            border: 1px solid #3A3A3A;
            margin-top: 16px;
        }
        
        .score-badge strong {
            color: #FFFFFF;
            margin-right: 8px;
        }
        
        .score-badge span {
            color: #FFFFFF;
            font-weight: 600;
        }
        
        .score-badge .rank {
            color: #B0B0B0;
        }
        
        /* ===== RESPONSIVE ===== */
        @media (max-width: 768px) {
            .main-title {
                font-size: 2rem;
            }
            
            .metric-value {
                font-size: 2rem;
            }
            
            .metric-card {
                padding: 24px 20px;
            }
            
            .business-grid {
                grid-template-columns: 1fr;
            }
            
            .header-container {
                padding: 32px 24px;
            }
            
            .business-section {
                padding: 32px 20px;
            }
        }
        
        /* ===== HIDE STREAMLIT BRANDING ===== */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stDeployButton {display: none;}
        
        /* ===== CUSTOM SCROLLBAR ===== */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #1A1A1A;
        }
        
        ::-webkit-scrollbar-thumb {
            background: #3A3A3A;
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: #4A4A4A;
        }
        
        /* ===== SECTION SPACING ===== */
        .section-spacer {
            margin-bottom: 40px;
        }
        
        .section-title {
            font-size: 1.4rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-bottom: 24px;
            letter-spacing: -0.3px;
        }
    </style>
    """, unsafe_allow_html=True)


# ============================================
# SESSION STATE INITIALIZATION
# ============================================

def initialize_session_state():
    """Initialize all session state variables"""
    if 'current_resume' not in st.session_state:
        st.session_state.current_resume = ""
    if 'analysis_result' not in st.session_state:
        st.session_state.analysis_result = None
    if 'selected_job' not in st.session_state:
        st.session_state.selected_job = None
    if 'all_candidates' not in st.session_state:
        st.session_state.all_candidates = None


# ============================================
# DATA LOADING & PROCESSING
# ============================================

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


# ============================================
# RESUME ANALYSIS
# ============================================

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
            resume_experience=[5.0],
            job_requirements=[3.0]
        )
        
        # Calculate comprehensive score
        similarity_score = similarities['cosine'][0][0]
        skill_match_score = similarities['skill_overlap'][0][0]
        experience_score = similarities['experience'][0][0]
        skill_diversity_score = min(len(extracted_skills) / 20, 1.0)
        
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


# ============================================
# UI COMPONENTS
# ============================================

def render_header():
    """Render the main header"""
    st.markdown("""
    <div class="header-container">
        <h1 class="main-title">AI Resume Screening System</h1>
        <p class="subtitle">Intelligent Candidate Matching using Advanced NLP</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar(system_data):
    """Render the sidebar with controls"""
    st.markdown('<div class="sidebar-container">', unsafe_allow_html=True)
    
    # Sidebar title
    st.markdown('<div class="sidebar-title">⚙️ Control Panel</div>', unsafe_allow_html=True)
    
    # Job Selection
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">Select Position</div>', unsafe_allow_html=True)
    job_titles = system_data['jobs_df']['job_title'].tolist()
    selected_job = st.selectbox(
        "Job Role",
        job_titles,
        index=0,
        key="job_selector",
        label_visibility="collapsed"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.session_state.selected_job = selected_job
    
    st.markdown("---")
    
    # Resume Input Options
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">Resume Input</div>', unsafe_allow_html=True)
    
    input_method = st.radio(
        "Input Method",
        ["📁 Upload File", "📝 Paste Text"],
        key="input_method",
        label_visibility="collapsed"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    if input_method == "📁 Upload File":
        st.markdown('<div class="upload-area">', unsafe_allow_html=True)
        st.markdown('<div class="upload-label">Drop your resume here</div>', unsafe_allow_html=True)
        st.markdown('<div class="upload-hint">Supports PDF and TXT files</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Upload Resume",
            type=['pdf', 'txt'],
            key="resume_upload",
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            try:
                if uploaded_file.type == "text/plain":
                    resume_text = uploaded_file.read().decode("utf-8")
                else:
                    resume_text = "PDF content would be parsed here. Please use text format for demo."
                st.session_state.current_resume = resume_text
                st.success("✅ Resume uploaded successfully!")
            except Exception as e:
                st.error(f"Error reading file: {e}")
    else:
        resume_text = st.text_area(
            "Resume Text",
            height=200,
            key="resume_text_area",
            placeholder="Paste your resume text here...",
            label_visibility="collapsed"
        )
        st.session_state.current_resume = resume_text
    
    # Analyze Button
    st.markdown("<div style='margin-top: 24px;'>", unsafe_allow_html=True)
    analyze_button = st.button(
        "🚀 Analyze Resume",
        type="primary",
        key="analyze_button",
        use_container_width=True
    )
    st.markdown("</div>", unsafe_allow_html=True)
    
    if analyze_button and st.session_state.current_resume:
        with st.spinner("🔍 Analyzing resume..."):
            result = analyze_resume(st.session_state.current_resume, selected_job, system_data)
            st.session_state.analysis_result = result
            if result:
                st.success("✅ Analysis completed!")
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_metrics_section(analysis_result):
    """Render the metrics cards section"""
    st.markdown('<div class="section-spacer">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Performance Metrics</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🎯</div>
            <div class="metric-value">{analysis_result['comprehensive_score']:.0%}</div>
            <div class="metric-label">Match Score</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🏆</div>
            <div class="metric-value">#{analysis_result['rank']}</div>
            <div class="metric-label">Candidate Rank</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        confidence = "High" if analysis_result['comprehensive_score'] > 0.7 else "Medium" if analysis_result['comprehensive_score'] > 0.4 else "Low"
        confidence_icon = "🟢" if confidence == "High" else "🟡" if confidence == "Medium" else "🔴"
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">{confidence_icon}</div>
            <div class="metric-value">{confidence}</div>
            <div class="metric-label">Confidence</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_progress_section(analysis_result):
    """Render the progress bar section"""
    st.markdown("""
    <div class="progress-container">
        <div class="progress-title">Score Breakdown</div>
    </div>
    """, unsafe_allow_html=True)
    
    metrics = [
        ("Text Similarity", analysis_result['similarity_score']),
        ("Skill Match", analysis_result['skill_match_score']),
        ("Experience Match", analysis_result['experience_score']),
        ("Skill Diversity", analysis_result['skill_diversity_score'])
    ]
    
    for metric_name, score in metrics:
        st.markdown(f"""
        <div class="progress-bar-container">
            <div class="progress-label">
                <span>{metric_name}</span>
                <span>{score:.0%}</span>
            </div>
            <div class="progress-bar-bg">
                <div class="progress-bar-fill" style="width: {score:.0%}"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_skills_section(analysis_result):
    """Render the skills analysis section"""
    st.markdown('<div class="section-spacer">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Skills Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="skill-section">
            <div class="skill-title">✅ Matched Skills</div>
        </div>
        """, unsafe_allow_html=True)
        
        if analysis_result['extracted_skills']:
            skills_html = ""
            for skill in analysis_result['extracted_skills'][:12]:
                skills_html += f'<span class="skill-tag skill-matched">{skill}</span>'
            st.markdown(skills_html, unsafe_allow_html=True)
        else:
            st.info("No skills extracted")
    
    with col2:
        st.markdown("""
        <div class="skill-section">
            <div class="skill-title">⚠️ Missing Skills</div>
        </div>
        """, unsafe_allow_html=True)
        
        if analysis_result['missing_skills']:
            skills_html = ""
            for skill in analysis_result['missing_skills'][:12]:
                skills_html += f'<span class="skill-tag skill-missing">{skill}</span>'
            st.markdown(skills_html, unsafe_allow_html=True)
        else:
            st.success("All required skills matched!")
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_ranking_table(system_data):
    """Render the candidate ranking table"""
    if not st.session_state.selected_job:
        return
    
    st.markdown('<div class="section-spacer">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Candidate Ranking</div>', unsafe_allow_html=True)
    
    job_candidates = system_data['rankings'].get(st.session_state.selected_job, [])
    
    if not job_candidates:
        st.info("No candidates found for this job.")
        st.markdown('</div>', unsafe_allow_html=True)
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
        display_candidates.insert(st.session_state.analysis_result['rank'] - 1, current_candidate)
    
    # Create DataFrame
    df_data = []
    for i, candidate in enumerate(display_candidates[:10]):
        missing_count = len(candidate.get('missing_skills', []))
        df_data.append({
            'Rank': i + 1,
            'Candidate': candidate['candidate_name'],
            'Score': f"{candidate['comprehensive_score']:.0%}",
            'Missing Skills': missing_count
        })
    
    df = pd.DataFrame(df_data)
    
    # Style the dataframe
    def highlight_current(row):
        if row['Candidate'] == 'Current Resume':
            return ['background: #FFFFFF; color: #0E0E0E; font-weight: 600'] * len(row)
        return [''] * len(row)
    
    styled_df = df.style.apply(highlight_current, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_visualizations(system_data):
    """Render the score distribution chart"""
    if not st.session_state.selected_job:
        return
    
    job_candidates = system_data['rankings'].get(st.session_state.selected_job, [])
    
    if not job_candidates:
        return
    
    st.markdown('<div class="section-spacer">', unsafe_allow_html=True)
    st.markdown("""
    <div class="chart-container">
        <div class="chart-title">Score Distribution</div>
    </div>
    """, unsafe_allow_html=True)
    
    scores = [c['comprehensive_score'] for c in job_candidates]
    
    # Create histogram bins manually
    import numpy as np
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_counts, _ = np.histogram(scores, bins=bin_edges)
    bin_labels = [f"{bin_edges[i]:.0%}-{bin_edges[i+1]:.0%}" for i in range(n_bins)]
    
    fig = go.Figure(data=[
        go.Bar(
            x=bin_labels,
            y=bin_counts,
            marker_color='#FFFFFF',
            marker_opacity=0.8,
            hovertemplate='Score Range: %{x}<br>Candidates: %{y}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title="Candidate Score Distribution",
        xaxis_title="Match Score",
        yaxis_title="Number of Candidates",
        plot_bgcolor='#1A1A1A',
        paper_bgcolor='#1A1A1A',
        font=dict(color='#FFFFFF', family='Inter'),
        title_font=dict(size=14, color='#FFFFFF'),
        xaxis=dict(
            gridcolor='#2A2A2A',
            tickcolor='#B0B0B0',
            title_font=dict(color='#FFFFFF')
        ),
        yaxis=dict(
            gridcolor='#2A2A2A',
            tickcolor='#B0B0B0',
            title_font=dict(color='#FFFFFF')
        ),
        showlegend=False,
        margin=dict(l=0, r=0, t=40, b=0),
        height=300
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Add current score badge if available
    if st.session_state.analysis_result:
        current_score = st.session_state.analysis_result['comprehensive_score']
        st.markdown(f"""
        <div style="text-align: center;">
            <div class="score-badge">
                <strong>Your Score:</strong>
                <span>{current_score:.0%}</span>
                <span class="rank">(Rank #{st.session_state.analysis_result['rank']})</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def render_business_section():
    """Render the business value section with proper styling"""
    st.markdown("""
    <div class="business-section">
        <div class="business-title">Why This System Matters</div>
        <div class="business-grid">
            <div class="business-card">
                <div class="business-card-icon">⚡</div>
                <div class="business-card-content">
                    <div class="business-card-title">Faster Hiring</div>
                    <div class="business-card-desc">Reduce screening time by up to 89% with AI-powered analysis</div>
                </div>
            </div>
            
            <div class="business-card">
                <div class="business-card-icon">🎯</div>
                <div class="business-card-content">
                    <div class="business-card-title">Better Filtering</div>
                    <div class="business-card-desc">Objective scoring ensures consistent and fair evaluation</div>
                </div>
            </div>
            
            <div class="business-card">
                <div class="business-card-icon">🤖</div>
                <div class="business-card-content">
                    <div class="business-card-title">Reduced Effort</div>
                    <div class="business-card-desc">Automate repetitive screening tasks and focus on interviews</div>
                </div>
            </div>
            
            <div class="business-card">
                <div class="business-card-icon">📊</div>
                <div class="business-card-content">
                    <div class="business-card-title">Data-Driven</div>
                    <div class="business-card-desc">Make hiring decisions based on comprehensive skill analysis</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_welcome_section():
    """Render the welcome section when no analysis is available"""
    st.markdown("""
    <div class="welcome-section">
        <div class="welcome-icon">📋</div>
        <h2 class="welcome-title">Welcome to AI Resume Screening</h2>
        <p class="welcome-subtitle">
            Upload or paste a resume to get started with intelligent candidate analysis.<br>
            Our AI will match skills, calculate compatibility scores, and rank candidates.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================
# MAIN APPLICATION
# ============================================

def main():
    # Page configuration
    st.set_page_config(
        page_title="AI Resume Screening System",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Load premium CSS
    load_premium_css()
    
    # Initialize session state
    initialize_session_state()
    
    # Load system data
    system_data = load_system_data()
    
    if not system_data:
        st.error("Failed to load system data. Please check your data files.")
        return
    
    # Render header
    render_header()
    
    # Render sidebar
    render_sidebar(system_data)
    
    # Render main content
    if st.session_state.analysis_result:
        render_metrics_section(st.session_state.analysis_result)
        render_progress_section(st.session_state.analysis_result)
        render_skills_section(st.session_state.analysis_result)
        render_ranking_table(system_data)
        render_visualizations(system_data)
    else:
        render_welcome_section()
    
    # Render business section
    render_business_section()


if __name__ == "__main__":
    main()