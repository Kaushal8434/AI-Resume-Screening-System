import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils import extract_text_from_pdf, extract_text_from_txt, clean_text

# ----------- Load Resumes -----------
def load_resumes(folder_path):
    resumes = {}
    
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        
        if file.endswith(".pdf"):
            text = extract_text_from_pdf(file_path)
        elif file.endswith(".txt"):
            text = extract_text_from_txt(file_path)
        else:
            continue
        
        resumes[file] = clean_text(text)
    
    return resumes

# ----------- Main Program -----------
def main():
    print("\n===== AI Resume Screening System =====\n")
    
    print("Paste Job Description (type END and press Enter when done):\n")

    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)

    job_description = " ".join(lines)
    job_description = clean_text(job_description)

    resumes = load_resumes("resumes")

    documents = [job_description]
    resume_names = []

    for name, text in resumes.items():
        documents.append(text)
        resume_names.append(name)

    # ----------- TF-IDF Vectorization -----------
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)

    # ----------- Similarity Calculation -----------
    similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

    # ----------- Ranking -----------
    results = list(zip(resume_names, similarity_scores))
    results.sort(key=lambda x: x[1], reverse=True)

    print("\n📊 Resume Ranking Results:\n")
    
    for i, (name, score) in enumerate(results, 1):
        print(f"{i}. {name}  --->  Match Score: {round(score * 100, 2)}%")

    print("\n✅ Screening Completed Successfully!")

# ----------- Run -----------
if __name__ == "__main__":
    main()
