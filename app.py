from flask import Flask, render_template, request
import os
from pdfminer.high_level import extract_text
import spacy

# AI libraries
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Upload folder setup
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create uploads folder if not exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Skills database
skills_db = [
    "python", "java", "c++", "html", "css",
    "javascript", "react", "node", "sql",
    "machine learning", "data analysis"
]

# Job descriptions (AI comparison)
job_descriptions = {
    "Data Scientist": "python machine learning data analysis pandas numpy statistics",
    "Web Developer": "html css javascript react frontend backend web development",
    "Java Developer": "java spring boot backend api development",
    "Software Developer": "c++ java python data structures algorithms problem solving"
}

# Extract text from PDF
def extract_resume_text(file_path):
    return extract_text(file_path)

# Extract skills
def extract_skills(text):
    doc = nlp(text.lower())
    found_skills = []

    for token in doc:
        if token.text in skills_db:
            found_skills.append(token.text)

    return list(set(found_skills))

# Calculate score
def calculate_score(skills):
    score = len(skills) * 10
    return min(score, 100)

# Get missing skills
def get_missing_skills(found_skills):
    return list(set(skills_db) - set(found_skills))

# AI-based job recommendation
def recommend_jobs(text):
    scores = {}

    for job, desc in job_descriptions.items():
        documents = [text, desc]

        cv = CountVectorizer()
        matrix = cv.fit_transform(documents)

        similarity = cosine_similarity(matrix)[0][1]
        scores[job] = similarity

    best_job = max(scores, key=scores.get)
    return best_job

# Routes
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        # Check file
        if "resume" not in request.files:
            return "No file part"

        file = request.files["resume"]

        if file.filename == "":
            return "No file selected"

        # Save file
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(file_path)

        # Process file
        text = extract_resume_text(file_path)
        skills = extract_skills(text)
        missing_skills = get_missing_skills(skills)
        score = calculate_score(skills)
        jobs = recommend_jobs(text)

        return render_template(
            "result.html",
            skills=skills,
            missing_skills=missing_skills,
            score=score,
            jobs=jobs
        )

    return render_template("index.html")

# Run app
if __name__ == "__main__":
    app.run(debug=True)