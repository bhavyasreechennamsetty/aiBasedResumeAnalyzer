# AI Resume Analyzer (Simple)

This is a simple end-to-end AI Resume Analyzer that:
- accepts a resume file (.pdf, .docx, .txt) or pasted resume text,
- accepts a job description text,
- computes similarity using TF-IDF + cosine similarity,
- highlights top matching keywords and returns a match score.

## Run locally
1. Create a virtual environment and activate it:
   python3 -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
2. Install dependencies:
   pip install -r requirements.txt
3. Run the app:
   python app.py
4. Open http://127.0.0.1:5000 in your browser.

## Notes
- This is intentionally lightweight and does not use large LLMs.
- For production, add file validation, security, and better parsing.
