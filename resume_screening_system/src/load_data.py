"""Loads the resumes, the job descriptions and uploaded resume files."""

import os
from typing import Tuple

import pandas as pd
from pypdf import PdfReader

MAX_JOBS = 50


def load_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Uses your own job_descriptions.csv when it is there, otherwise the small sample."""
    resumes_df = pd.read_csv(os.path.join(data_dir, 'resumes.csv'))

    jobs_path = os.path.join(data_dir, 'job_descriptions.csv')
    if not os.path.exists(jobs_path):
        jobs_path = os.path.join(data_dir, 'sample_jobs.csv')
    jobs_df = pd.read_csv(jobs_path)[['Job Id', 'Job Title', 'Job Description', 'skills']]
    jobs_df.columns = ['job_id', 'job_title', 'job_description', 'required_skills']
    jobs_df['required_skills'] = jobs_df['required_skills'].astype(str).str.replace(r'''[{}"']''', '', regex=True)

    if len(jobs_df) > MAX_JOBS:
        jobs_df = jobs_df.sample(n=MAX_JOBS, random_state=42).reset_index(drop=True)
    return resumes_df, jobs_df


def read_resume(uploaded_file) -> str:
    """Text of an uploaded PDF or TXT resume."""
    if uploaded_file.name.lower().endswith('.pdf'):
        text = '\n'.join(page.extract_text() for page in PdfReader(uploaded_file).pages)
    else:
        text = uploaded_file.read().decode('utf-8')
    if not text.strip():
        raise ValueError('no text found. A scanned PDF has to be converted to text first.')
    return text
