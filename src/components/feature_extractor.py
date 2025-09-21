import numpy as np
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class FeatureExtractor:
    """
    Handles the conversion of processed text into numerical features (vectors)
    suitable for similarity comparison. It employs a hybrid approach:
    1. TF-IDF for keyword-based relevance (Sparse Vectors).
    2. Sentence-BERT for semantic meaning (Dense Vectors).
    """

    def __init__(self, sbert_model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initializes the FeatureExtractor and its underlying models.

        Args:
            sbert_model_name (str): The name of the SentenceTransformer model to use.
                                    'all-MiniLM-L6-v2' is a good, lightweight default.
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),  # Capture single words and two-word phrases (e.g., "machine learning")
            max_df=0.85,         # Ignore terms that are too common (present in >85% of docs)
            min_df=2             # Ignore terms that are too rare (present in <2 docs)
        )
        
        # Initialize the SentenceTransformer model
        try:
            self.sbert_model = SentenceTransformer(sbert_model_name)
            logging.info(f"SentenceTransformer model '{sbert_model_name}' loaded successfully.")
        except Exception as e:
            logging.error(f"Failed to load SentenceTransformer model '{sbert_model_name}'. Ensure you have an internet connection for the first download. Error: {e}")
            raise

    def fit_tfidf(self, corpus: List[str]):
        """
        Fits the TF-IDF vectorizer on a complete corpus of documents.
        This step is crucial and must be done before transforming individual documents.
        It builds the vocabulary and calculates IDF weights based on all available text
        (all resumes + the job description).

        Args:
            corpus (List[str]): A list containing all document texts.
        """
        logging.info("Fitting TF-IDF vectorizer on the entire text corpus...")
        self.tfidf_vectorizer.fit(corpus)
        logging.info("TF-IDF vectorizer fitted. Vocabulary size: {}".format(len(self.tfidf_vectorizer.vocabulary_)))

    def extract_features(self, text: str) -> Dict[str, Any]:
        """
        Generates a complete feature set for a single document's text.
        This method should be called *after* 'fit_tfidf' has been run.

        Args:
            text (str): The processed text of a single resume or job description.

        Returns:
            Dict[str, Any]: A dictionary containing the sparse TF-IDF vector
                            and the dense semantic (SBERT) vector for the text.
        
        Raises:
            RuntimeError: If the TF-IDF vectorizer has not been fitted yet.
        """
        if not hasattr(self.tfidf_vectorizer, 'vocabulary_') or not self.tfidf_vectorizer.vocabulary_:
            logging.error("TF-IDF vectorizer has not been fitted. Please call 'fit_tfidf' on the corpus before extracting features.")
            raise RuntimeError("TF-IDF vectorizer is not fitted.")

        # 1. Generate the sparse TF-IDF vector using the pre-fitted vectorizer.
        # The output is a SciPy sparse matrix.
        tfidf_vector = self.tfidf_vectorizer.transform([text])
        
        # 2. Generate the dense Sentence-BERT vector (embedding).
        # This converts the text into a fixed-size, meaningful numerical array.
        sbert_embedding = self.sbert_model.encode(text, convert_to_numpy=True)

        features = {
            "tfidf_vector": tfidf_vector,
            "sbert_embedding": sbert_embedding
        }
        
        return features

# This special block runs only when you execute the script directly
# (e.g., `python src/components/feature_extractor.py`).
# It serves as a built-in test and demonstration of the class's functionality.
if __name__ == '__main__':
    
    # --- 1. Define Sample Data ---
    # This simulates having one job description and two resumes.
    job_description_text = """
    Seeking a Senior Python Developer with experience in REST APIs, Docker, and AWS.
    The ideal candidate will lead our backend team to build scalable microservices.
    Experience with machine learning is a plus.
    """
    resume_1_text = """
    John Doe | Senior Software Engineer
    I am a seasoned Python Developer specializing in backend systems and cloud infrastructure.
    I have extensive experience with AWS, Docker, and building REST APIs.
    In my last role, I built a machine learning pipeline.
    """
    resume_2_text = """
    Jane Smith | Web Developer
    Experienced in JavaScript and front-end frameworks like React. I am passionate
    about building beautiful user interfaces. Looking for a new challenge.
    """
    
    # The corpus MUST contain all documents to ensure a consistent vocabulary for TF-IDF.
    corpus = [job_description_text, resume_1_text, resume_2_text]

    # --- 2. Demonstrate the Class Workflow ---
    print("--- Initializing Feature Extractor ---")
    feature_extractor = FeatureExtractor()

    # The critical 'fit' step. This learns the vocabulary from all documents.
    feature_extractor.fit_tfidf(corpus)

    print("\n--- Extracting Features for Job Description ---")
    jd_features = feature_extractor.extract_features(job_description_text)
    
    print("\n--- Extracting Features for Resume 1 ---")
    resume_1_features = feature_extractor.extract_features(resume_1_text)
    
    print("\n--- Extracting Features for Resume 2 ---")
    resume_2_features = feature_extractor.extract_features(resume_2_text)

    # --- 3. Inspect the Generated Features ---
    print("\n\n--- Feature Inspection ---")
    
    # Inspect the features for the Job Description
    print("\n[Job Description Features]")
    print(f"  - TF-IDF Vector Shape: {jd_features['tfidf_vector'].shape}")
    print(f"  - SBERT Embedding Shape: {jd_features['sbert_embedding'].shape}")
    print(f"  - SBERT Embedding (first 5 values): {jd_features['sbert_embedding'][:5]}")
    
    # Inspect the features for the first (relevant) Resume
    print("\n[Resume 1 (Relevant) Features]")
    print(f"  - TF-IDF Vector Shape: {resume_1_features['tfidf_vector'].shape}")
    
    # Inspect the features for the second (less relevant) Resume
    print("\n[Resume 2 (Less Relevant) Features]")
    print(f"  - TF-IDF Vector Shape: {resume_2_features['tfidf_vector'].shape}")

    print("\n\nDemonstration complete. The features are now ready for similarity calculation.")