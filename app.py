from flask import Flask, request, render_template, redirect, url_for
import os
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import docx

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(path):
    text = []
    with open(path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)

def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text(path):
    ext = path.rsplit('.', 1)[1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(path)
    elif ext == 'docx':
        return extract_text_from_docx(path)
    elif ext == 'txt':
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    else:
        return ''

def analyze_match(resume_text, jd_text, top_k=10):
    # Create TF-IDF vectors for both documents and compute cosine similarity
    vectorizer = TfidfVectorizer(stop_words='english')
    docs = [resume_text, jd_text]
    tfidf = vectorizer.fit_transform(docs)
    sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

    # Find top matching terms by looking at cosine similarities of terms
    # Get feature names and scores by multiplying resume tfidf with jd tfidf
    import numpy as np
    resume_vec = tfidf[0].toarray()[0]
    jd_vec = tfidf[1].toarray()[0]
    term_scores = resume_vec * jd_vec  # elementwise product highlights shared important terms
    indices = term_scores.argsort()[::-1][:top_k]
    feature_names = vectorizer.get_feature_names_out()
    top_terms = [(feature_names[i], float(term_scores[i])) for i in indices if term_scores[i] > 0]
    return float(sim), top_terms

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Either upload a file or accept pasted resume text
        jd_text = request.form.get('jd_text', '').strip()
        resume_text = request.form.get('resume_text', '').strip()
        uploaded_file = request.files.get('resume_file')
        if uploaded_file and uploaded_file.filename != '' and allowed_file(uploaded_file.filename):
            filename = secure_filename(uploaded_file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            uploaded_file.save(save_path)
            resume_text = extract_text(save_path)
        if not resume_text:
            return render_template('index.html', error='Please provide a resume (file or paste text) and a job description.', jd_text=jd_text, resume_text=resume_text)
        if not jd_text:
            return render_template('index.html', error='Please provide a job description.', jd_text=jd_text, resume_text=resume_text)

        score, top_terms = analyze_match(resume_text, jd_text)
        # Convert score to percentage
        percentage = round(score * 100, 2)
        return render_template('result.html', score=percentage, top_terms=top_terms, jd_text=jd_text, resume_text=resume_text)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
