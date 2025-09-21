import os
import yaml
import logging
from typing import Dict, Any, List

# Import all the components we have built
from src.components.document_parser import DocumentParser
from src.components.nlp_processor import NLPProcessor
from src.components.feature_extractor import FeatureExtractor
from src.components.scoring_engine import ScoringEngine

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ResumeScreeningPipeline:
    """
    Orchestrates the entire resume screening process, from parsing documents to
    ranking candidates based on their match with a job description.
    """

    def __init__(self, config_path: str):
        """
        Initializes the pipeline by loading configuration and setting up all components.

        Args:
            config_path (str): Path to the main YAML configuration file.
        """
        self.config = self._load_config(config_path)
        
        # Initialize all components with parameters from the config file
        self.doc_parser = DocumentParser()
        self.nlp_processor = NLPProcessor(
            spacy_model_name=self.config['model_paths']['spacy_model'],
            skills_taxonomy_path=self.config['model_paths']['skills_taxonomy']
        )
        self.feature_extractor = FeatureExtractor(
            sbert_model_name=self.config['model_paths']['sbert_model']
        )
        self.scoring_engine = ScoringEngine(
            weights=self.config['scoring_weights']
        )
        logging.info("Resume Screening Pipeline initialized successfully.")

    def _load_config(self, path: str) -> Dict[str, Any]:
        """Loads the YAML configuration file."""
        try:
            with open(path, 'r') as f:
                config = yaml.safe_load(f)
                # Add this check to prevent NoneType errors
                if config is None:
                    logging.error(f"Configuration file at {path} is empty or malformed.")
                    raise ValueError(f"Configuration file at {path} could not be parsed.")
                return config
        except FileNotFoundError:
            logging.error(f"Configuration file not found at: {path}")
            raise

    def run(self, jd_path: str, resumes_dir: str) -> List[Dict[str, Any]]:
        """
        Executes the full screening pipeline.

        Args:
            jd_path (str): The file path to the job description.
            resumes_dir (str): The directory path containing all candidate resumes.

        Returns:
            A sorted list of dictionaries, where each dictionary contains a
            resume's filename and its match score details.
        """
        # --- 1. Document Parsing ---
        logging.info("--- Phase 1: Parsing Documents ---")
        jd_text = self.doc_parser.extract_text_from_file(jd_path)
        if not jd_text:
            logging.error("Could not parse the job description. Aborting.")
            return []
        
        resume_texts = self.doc_parser.process_directory(resumes_dir)
        if not resume_texts:
            logging.error("No resumes could be parsed from the directory. Aborting.")
            return []

        # --- 2. NLP Processing ---
        logging.info("--- Phase 2: Processing Text with NLP ---")
        jd_nlp_data = self.nlp_processor.process_text(jd_text)
        
        resume_nlp_data = {}
        for filename, text in resume_texts.items():
            resume_nlp_data[filename] = self.nlp_processor.process_text(text)
        
        # --- 3. Feature Extraction ---
        logging.info("--- Phase 3: Extracting Features ---")
        corpus = [jd_text] + list(resume_texts.values())
        self.feature_extractor.fit_tfidf(corpus) # Fit TF-IDF on the entire corpus
        
        jd_features = self.feature_extractor.extract_features(jd_text)
        
        resume_features = {}
        for filename, text in resume_texts.items():
            resume_features[filename] = self.feature_extractor.extract_features(text)
            
        # --- 4. Scoring and Ranking ---
        logging.info("--- Phase 4: Scoring and Ranking Resumes ---")
        results = []
        for filename, features in resume_features.items():
            score_details = self.scoring_engine.calculate_match_score(
                jd_features=jd_features,
                resume_features=features,
                jd_skills=jd_nlp_data['skills'],
                resume_skills=resume_nlp_data[filename]['skills']
            )
            results.append({
                "resume_filename": filename,
                "score": score_details
            })
        
        # Sort results by the overall match score in descending order
        sorted_results = sorted(results, key=lambda x: x['score']['overall_match_score'], reverse=True)
        
        logging.info("--- Pipeline execution complete. ---")
        return sorted_results