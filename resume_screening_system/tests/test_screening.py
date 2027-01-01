import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from load_data import load_data, read_resume
from skill_extraction import SkillExtractor

skills = SkillExtractor().extract_skills


@pytest.mark.parametrize('text, expected', [
    ('Experienced manager for a large retailer', set()),
    ('We go above and beyond, and excellent writing', set()),
    ('R&D budget owner', set()),
    ('Python, R and Go', {'python', 'r', 'go'}),
    ('JavaScript and HTML', {'javascript', 'html'}),
    ('C++ and C# services', {'c++', 'c#'}),
    ('sklearn, k8s, Node.js', {'scikit-learn', 'kubernetes', 'javascript'}),
    ('problem-solving', {'problem solving'}),
])
def test_finds_whole_words_only(text, expected):
    assert set(skills(text)) == expected


def test_sample_jobs_are_used_until_you_add_your_own(tmp_path):
    resumes, jobs = load_data(str(ROOT / 'data'))
    assert len(resumes) == 15 and len(jobs) > 0

    (tmp_path / 'resumes.csv').write_text('candidate_id\n1\n')
    (tmp_path / 'job_descriptions.csv').write_text(
        'Job Id,Job Title,Job Description,skills\n7,Cook,Cooks food,"{\'Python\', ""SQL""}"\n')
    _, jobs = load_data(str(tmp_path))
    assert jobs.iloc[0].tolist() == [7, 'Cook', 'Cooks food', 'Python, SQL']


def upload(data, name):
    file = io.BytesIO(data)
    file.name = name
    return file


def test_reads_text_and_pdf_resumes():
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('helvetica', size=12)
    pdf.cell(text='Python developer')
    assert 'Python developer' in read_resume(upload(bytes(pdf.output()), 'cv.PDF'))
    assert read_resume(upload(b'Python', 'cv.txt')) == 'Python'
    with pytest.raises(ValueError, match='no text found'):
        read_resume(upload(b' ', 'cv.txt'))
