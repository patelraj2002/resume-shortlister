import numpy as np
import logging
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Any, List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ScoringEngine:

    def __init__(self, weights: Dict[str, float]):
        if not np.isclose(sum(weights.values()), 1.0):
            raise ValueError("The sum of weights must be equal to 1.")
        
        self.weights = weights
        logging.info(f"ScoringEngine initialized with weights: {self.weights}")

    def _calculate_keyword_similarity(self, jd_tfidf: np.ndarray, resume_tfidf: np.ndarray) -> float:
        """Calculates cosine similarity on TF-IDF vectors."""
        # cosine_similarity returns a 2D array, so we extract the single value
        return cosine_similarity(jd_tfidf, resume_tfidf)[0][0]

    def _calculate_semantic_similarity(self, jd_sbert: np.ndarray, resume_sbert: np.ndarray) -> float:
        """Calculates cosine similarity on SBERT embeddings."""
        # Reshape SBERT vectors to be 2D arrays for the function
        return cosine_similarity(jd_sbert.reshape(1, -1), resume_sbert.reshape(1, -1))[0][0]

    def _calculate_skills_similarity(self, jd_skills: List[str], resume_skills: List[str]) -> float:
        """Calculates Jaccard similarity for skill sets."""
        if not jd_skills and not resume_skills:
            return 1.0  # If both lists are empty, they are a perfect match
        if not jd_skills or not resume_skills:
            return 0.0  # If one is empty and the other isn't, there is no match
            
        set_jd = set(jd_skills)
        set_resume = set(resume_skills)
        
        intersection = len(set_jd.intersection(set_resume))
        union = len(set_jd.union(set_resume))
        
        return intersection / union if union != 0 else 0.0

    def calculate_match_score(
        self,
        jd_features: Dict[str, Any],
        resume_features: Dict[str, Any],
        jd_skills: List[str],
        resume_skills: List[str]
    ) -> Dict[str, Any]:
        """
        Computes the overall match score and provides a detailed breakdown.

        Args:
            jd_features (Dict[str, Any]): Feature dictionary for the job description.
            resume_features (Dict[str, Any]): Feature dictionary for the resume.
            jd_skills (List[str]): List of skills extracted from the JD.
            resume_skills (List[str]): List of skills extracted from the resume.

        Returns:
            Dict[str, Any]: A dictionary containing the final score and its breakdown.
        """
        # --- Calculate individual similarity scores ---
        keyword_score = self._calculate_keyword_similarity(
            jd_features['tfidf_vector'], resume_features['tfidf_vector']
        )
        semantic_score = self._calculate_semantic_similarity(
            jd_features['sbert_embedding'], resume_features['sbert_embedding']
        )
        skills_score = self._calculate_skills_similarity(jd_skills, resume_skills)
        
        # --- Calculate the final weighted score ---
        final_score = (
            self.weights['keyword'] * keyword_score +
            self.weights['semantic'] * semantic_score +
            self.weights['skills'] * skills_score
        )
        
        # Convert scores to percentage for readability
        final_score_pct = round(final_score * 100, 2)
        
        # --- Assemble the explainable result ---
        score_breakdown = {
            "overall_match_score": final_score_pct,
            "details": {
                "keyword_match": round(keyword_score * 100, 2),
                "semantic_match": round(semantic_score * 100, 2),
                "skills_match": round(skills_score * 100, 2)
            }
        }
        
        return score_breakdown


# This block demonstrates a full end-to-end run for a single resume.
# It uses the components we've built in previous phases.
if __name__ == '__main__':
    # We need to import the other components to run this test
    from nlp_processor import NLPProcessor
    from feature_extractor import FeatureExtractor
    import json

    # --- 1. Setup & Configuration ---
    # Define scoring weights
    SCORING_WEIGHTS = {'keyword': 0.4, 'semantic': 0.4, 'skills': 0.2}
    
    # Define paths and models (adjust if necessary)
    MODEL_NAME = "en_core_web_sm"
    SKILLS_PATH = "../../config/skills_taxonomy.yaml"

    # --- 2. Sample Data ---
    job_description_text = """
    We are hiring a Senior Machine Learning Engineer to join our team.
    The ideal candidate will have strong experience with Python, scikit-learn, and PyTorch.
    Responsibilities include developing and deploying machine learning models on AWS.
    Experience with Docker and CI/CD is required.
    """
    resume_text = """
    John Doe | Machine Learning Specialist
    Email: john.doe@email.com | Phone: 111-222-3333

    A skilled engineer with a background in building robust ML systems.
    Proficient in Python, PyTorch, and scikit-learn.
    I have deployed several deep learning models on AWS using Docker containers
    and have experience setting up CI/CD pipelines.
    """

    # --- 3. Run Pipeline Components ---
    # Initialize all components
    nlp_processor = NLPProcessor(spacy_model_name=MODEL_NAME, skills_taxonomy_path=SKILLS_PATH)
    feature_extractor = FeatureExtractor()
    scoring_engine = ScoringEngine(weights=SCORING_WEIGHTS)

    # NLP Processing
    print("--- Processing JD and Resume with NLP Processor ---")
    jd_nlp_data = nlp_processor.process_text(job_description_text)
    resume_nlp_data = nlp_processor.process_text(resume_text)
    
    # Feature Extraction
    print("\n--- Extracting Features with Feature Extractor ---")
    corpus = [job_description_text, resume_text]
    feature_extractor.fit_tfidf(corpus) # Fit on both documents
    jd_features = feature_extractor.extract_features(job_description_text)
    resume_features = feature_extractor.extract_features(resume_text)

    # --- 4. Calculate Match Score ---
    print("\n--- Calculating Final Match Score ---")
    match_result = scoring_engine.calculate_match_score(
        jd_features=jd_features,
        resume_features=resume_features,
        jd_skills=jd_nlp_data['skills'],
        resume_skills=resume_nlp_data['skills']
    )

    # --- 5. Display Results ---
    print("\n\n========== MATCHING RESULT ==========")
    print(json.dumps(match_result, indent=2))
    print("===================================")