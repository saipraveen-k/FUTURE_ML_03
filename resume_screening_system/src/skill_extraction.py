"""
Skill Extraction Module for Resume Screening System

This module handles extraction of technical and professional skills from:
- Resumes
- Job descriptions

Uses keyword matching and NLP techniques to identify relevant skills.
"""

import re
import spacy
from typing import List, Set, Dict, Tuple
from collections import Counter

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Using basic text processing for skill extraction...")
    # Create a minimal nlp object for basic functionality
    import re
    import string
    class BasicNLP:
        def __init__(self):
            pass
        
        def __call__(self, text):
            # Simple tokenization
            words = re.findall(r'\b\w+\b', text)
            
            class BasicToken:
                def __init__(self, word):
                    self.text = word
                    self.label_ = 'SKILL'  # Default label
            
            return [BasicToken(word) for word in words]
    
    nlp = BasicNLP()

class SkillExtractor:
    """
    A comprehensive skill extraction class for resumes and job descriptions.
    """
    
    def __init__(self):
        """Initialize the skill extractor with predefined skill categories."""
        self.nlp = nlp
        
        # Comprehensive skill database organized by categories
        self.skill_database = {
            'programming_languages': [
                'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'go', 'rust',
                'swift', 'kotlin', 'scala', 'php', 'perl', 'r', 'matlab', 'typescript'
            ],
            'web_technologies': [
                'html', 'css', 'react', 'angular', 'vue', 'node.js', 'express', 'django',
                'flask', 'spring', 'laravel', 'rails', 'asp.net', 'bootstrap', 'jquery'
            ],
            'databases': [
                'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'cassandra',
                'oracle', 'sqlite', 'firebase', 'dynamodb', 'neo4j', 'influxdb'
            ],
            'cloud_platforms': [
                'aws', 'azure', 'google cloud', 'gcp', 'heroku', 'digitalocean', 'alibaba cloud',
                'ibm cloud', 'oracle cloud', 'vercel', 'netlify'
            ],
            'machine_learning': [
                'machine learning', 'ml', 'deep learning', 'neural networks', 'tensorflow',
                'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy', 'jupyter',
                'nlp', 'computer vision', 'reinforcement learning', 'xgboost', 'lightgbm'
            ],
            'data_tools': [
                'tableau', 'power bi', 'excel', 'spss', 'sas', 'stata', 'looker', 'grafana',
                'kibana', 'superset', 'matplotlib', 'seaborn', 'plotly', 'd3.js'
            ],
            'devops_tools': [
                'docker', 'kubernetes', 'jenkins', 'gitlab', 'github', 'terraform', 'ansible',
                'puppet', 'chef', 'bamboo', 'circleci', 'travisci', 'nginx', 'apache'
            ],
            'methodologies': [
                'agile', 'scrum', 'kanban', 'devops', 'mlops', 'cicd', 'tdd', 'bdd',
                'waterfall', 'lean', 'six sigma', 'itil', 'prince2'
            ],
            'soft_skills': [
                'leadership', 'communication', 'teamwork', 'problem solving', 'analytical',
                'critical thinking', 'project management', 'time management', 'creativity',
                'adaptability', 'collaboration', 'presentation', 'negotiation'
            ],
            'business_skills': [
                'business analysis', 'product management', 'marketing', 'sales', 'finance',
                'accounting', 'strategy', 'consulting', 'stakeholder management', 'budgeting'
            ]
        }
        
        # Create a flat list of all skills for easier matching
        self.all_skills = []
        for category, skills in self.skill_database.items():
            self.all_skills.extend(skills)
        
        # Create skill variations and synonyms
        self.skill_variations = self._create_skill_variations()
    
    def _create_skill_variations(self) -> Dict[str, List[str]]:
        """
        Create variations and synonyms for skills to improve matching.
        
        Returns:
            Dict[str, List[str]]: Dictionary mapping base skills to their variations
        """
        variations = {
            'python': ['python', 'python3', 'python 3'],
            'javascript': ['javascript', 'js', 'node.js', 'nodejs'],
            'sql': ['sql', 'mysql', 'postgresql', 'sqlite'],
            'aws': ['aws', 'amazon web services', 'amazon cloud'],
            'azure': ['azure', 'microsoft azure'],
            'machine learning': ['machine learning', 'ml', 'ml algorithms'],
            'deep learning': ['deep learning', 'dl', 'neural networks'],
            'nlp': ['nlp', 'natural language processing'],
            'ai': ['ai', 'artificial intelligence'],
            'ci/cd': ['ci/cd', 'cicd', 'ci cd', 'continuous integration'],
            'git': ['git', 'github', 'gitlab', 'version control'],
            'react': ['react', 'reactjs', 'react.js'],
            'angular': ['angular', 'angularjs', 'angular.js'],
            'vue': ['vue', 'vuejs', 'vue.js'],
            'docker': ['docker', 'containerization'],
            'kubernetes': ['kubernetes', 'k8s', 'kube'],
            'tensorflow': ['tensorflow', 'tf'],
            'pytorch': ['pytorch', 'torch'],
            'scikit-learn': ['scikit-learn', 'sklearn'],
            'tableau': ['tableau', 'tableau software'],
            'power bi': ['power bi', 'powerbi', 'power-bi'],
            'excel': ['excel', 'microsoft excel'],
        }
        
        return variations
    
    def normalize_skill(self, skill: str) -> str:
        """
        Normalize skill name to standard format.
        
        Args:
            skill (str): Raw skill name
            
        Returns:
            str: Normalized skill name
        """
        skill = skill.lower().strip()
        
        # Check if skill matches any variation
        for base_skill, variations in self.skill_variations.items():
            if skill in variations:
                return base_skill
        
        return skill
    
    def extract_skills_by_keyword_matching(self, text: str) -> List[str]:
        """
        Extract skills using keyword matching with variations.
        
        Args:
            text (str): Input text to extract skills from
            
        Returns:
            List[str]: List of extracted skills
        """
        text_lower = text.lower()
        extracted_skills = []
        
        # Check each skill and its variations
        for skill in self.all_skills:
            skill_found = False
            
            # Direct matching
            if skill.lower() in text_lower:
                skill_found = True
            else:
                # Check variations
                variations = self.skill_variations.get(skill.lower(), [skill])
                for variation in variations:
                    if variation.lower() in text_lower:
                        skill_found = True
                        break
            
            if skill_found:
                extracted_skills.append(skill)
        
        return list(set(extracted_skills))  # Remove duplicates
    
    def extract_skills_by_ner(self, text: str) -> List[str]:
        """
        Extract skills using spaCy Named Entity Recognition.
        
        Args:
            text (str): Input text to extract skills from
            
        Returns:
            List[str]: List of extracted skills
        """
        doc = self.nlp(text)
        extracted_skills = []
        
        # Handle both spaCy doc and basic NLP objects
        if hasattr(doc, 'ents'):
            # spaCy doc object
            for ent in doc.ents:
                # Check if entity text matches any skill
                entity_text = ent.text.lower()
                for skill in self.all_skills:
                    if skill.lower() in entity_text or entity_text in skill.lower():
                        extracted_skills.append(skill)
        else:
            # Basic NLP object (list of tokens)
            for token in doc:
                # Check if token text matches any skill
                token_text = token.text.lower()
                for skill in self.all_skills:
                    if skill.lower() in token_text or token_text in skill.lower():
                        extracted_skills.append(skill)
        
        return list(set(extracted_skills))
    
    def extract_skills_by_pattern_matching(self, text: str) -> List[str]:
        """
        Extract skills using regex patterns for common skill formats.
        
        Args:
            text (str): Input text to extract skills from
            
        Returns:
            List[str]: List of extracted skills
        """
        extracted_skills = []
        
        # Pattern for skills in parentheses or after colons
        patterns = [
            r'\(([^)]*[a-zA-Z]{2,}[^)]*)\)',  # Skills in parentheses
            r':\s*([^.]*[a-zA-Z]{2,}[^.]*)',   # Skills after colon
            r'proficient in\s+([^.]*[a-zA-Z]{2,}[^.]*)',  # After "proficient in"
            r'experience with\s+([^.]*[a-zA-Z]{2,}[^.]*)', # After "experience with"
            r'skilled in\s+([^.]*[a-zA-Z]{2,}[^.]*)',     # After "skilled in"
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                # Split by common separators and check for skills
                potential_skills = re.split(r'[,;\/&\s+and\s+]', match)
                for potential_skill in potential_skills:
                    potential_skill = potential_skill.strip().lower()
                    if len(potential_skill) >= 2:
                        for skill in self.all_skills:
                            if skill.lower() in potential_skill or potential_skill in skill.lower():
                                extracted_skills.append(skill)
        
        return list(set(extracted_skills))
    
    def extract_skills(self, text: str, methods: List[str] = None) -> List[str]:
        """
        Extract skills using multiple methods and combine results.
        
        Args:
            text (str): Input text to extract skills from
            methods (List[str]): List of methods to use ['keyword', 'ner', 'pattern']
            
        Returns:
            List[str]: List of extracted skills
        """
        if methods is None:
            methods = ['keyword', 'ner', 'pattern']
        
        all_extracted_skills = []
        
        if 'keyword' in methods:
            keyword_skills = self.extract_skills_by_keyword_matching(text)
            all_extracted_skills.extend(keyword_skills)
        
        if 'ner' in methods:
            ner_skills = self.extract_skills_by_ner(text)
            all_extracted_skills.extend(ner_skills)
        
        if 'pattern' in methods:
            pattern_skills = self.extract_skills_by_pattern_matching(text)
            all_extracted_skills.extend(pattern_skills)
        
        # Normalize and deduplicate
        normalized_skills = []
        seen = set()
        for skill in all_extracted_skills:
            normalized = self.normalize_skill(skill)
            if normalized not in seen:
                seen.add(normalized)
                normalized_skills.append(normalized)
        
        return normalized_skills
    
    def get_skill_categories(self, skills: List[str]) -> Dict[str, List[str]]:
        """
        Categorize extracted skills into predefined categories.
        
        Args:
            skills (List[str]): List of skills to categorize
            
        Returns:
            Dict[str, List[str]]: Dictionary mapping categories to skills
        """
        categorized_skills = {}
        
        for category, category_skills in self.skill_database.items():
            category_matches = []
            for skill in skills:
                if skill.lower() in [cs.lower() for cs in category_skills]:
                    category_matches.append(skill)
            if category_matches:
                categorized_skills[category] = category_matches
        
        return categorized_skills
    
    def calculate_skill_score(self, resume_skills: List[str], job_skills: List[str]) -> float:
        """
        Calculate skill match score between resume and job requirements.
        
        Args:
            resume_skills (List[str]): Skills extracted from resume
            job_skills (List[str]): Skills required for job
            
        Returns:
            float: Skill match score (0-1)
        """
        if not job_skills:
            return 0.0
        
        resume_skills_set = set([skill.lower() for skill in resume_skills])
        job_skills_set = set([skill.lower() for skill in job_skills])
        
        # Calculate intersection
        matching_skills = resume_skills_set.intersection(job_skills_set)
        
        # Calculate score as ratio of matching skills to required skills
        score = len(matching_skills) / len(job_skills_set)
        
        return score
    
    def identify_missing_skills(self, resume_skills: List[str], job_skills: List[str]) -> List[str]:
        """
        Identify skills that are required but not present in resume.
        
        Args:
            resume_skills (List[str]): Skills extracted from resume
            job_skills (List[str]): Skills required for job
            
        Returns:
            List[str]: List of missing skills
        """
        resume_skills_set = set([skill.lower() for skill in resume_skills])
        job_skills_set = set([skill.lower() for skill in job_skills])
        
        missing_skills = job_skills_set - resume_skills_set
        
        return list(missing_skills)


# Utility functions
def load_custom_skills(file_path: str) -> List[str]:
    """
    Load custom skills from a file.
    
    Args:
        file_path (str): Path to file containing skills
        
    Returns:
        List[str]: List of custom skills
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            skills = [line.strip() for line in file if line.strip()]
        return skills
    except FileNotFoundError:
        print(f"Custom skills file not found: {file_path}")
        return []


def save_extracted_skills(skills: List[str], file_path: str) -> None:
    """
    Save extracted skills to a file.
    
    Args:
        skills (List[str]): List of skills to save
        file_path (str): Path to save file
    """
    with open(file_path, 'w', encoding='utf-8') as file:
        for skill in skills:
            file.write(f"{skill}\n")


if __name__ == "__main__":
    # Example usage
    extractor = SkillExtractor()
    
    sample_resume = """
    Experienced Data Scientist with 5 years of experience in Python, Machine Learning, 
    and SQL. Proficient in TensorFlow, Scikit-learn, Pandas, and NumPy. Experience 
    with AWS, Docker, and Git. Strong background in data visualization using Tableau 
    and Matplotlib. Skilled in NLP and Deep Learning.
    """
    
    sample_job = """
    Looking for a Data Scientist with experience in Python, Machine Learning, 
    Deep Learning, and SQL. Must have experience with TensorFlow, PyTorch, 
    and cloud platforms like AWS or Azure. Data visualization skills with 
    Tableau or Power BI required.
    """
    
    resume_skills = extractor.extract_skills(sample_resume)
    job_skills = extractor.extract_skills(sample_job)
    
    print("Resume Skills:", resume_skills)
    print("Job Skills:", job_skills)
    
    # Calculate match score
    score = extractor.calculate_skill_score(resume_skills, job_skills)
    print(f"Skill Match Score: {score:.2f}")
    
    # Identify missing skills
    missing = extractor.identify_missing_skills(resume_skills, job_skills)
    print("Missing Skills:", missing)
    
    # Categorize skills
    categorized = extractor.get_skill_categories(resume_skills)
    print("Categorized Skills:", categorized)
