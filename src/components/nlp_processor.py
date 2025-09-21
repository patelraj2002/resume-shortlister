import spacy
import yaml
import re
import logging
import json
from spacy.matcher import PhraseMatcher
from typing import Dict, Any, List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# More robust regex patterns for contact info
EMAIL_REGEX = r"[\w\.-]+@[\w\.-]+\.\w+"
PHONE_REGEX = r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}" # Handles formats like (123) 456-7890, 123-456-7890 etc.

class NLPProcessor:
    """
    Processes raw text from resumes to extract structured information such as
    contact details, skills, and other named entities.
    """

    def __init__(self, spacy_model_name: str, skills_taxonomy_path: str):
        """
        Initializes the NLPProcessor.

        Args:
            spacy_model_name (str): The name of the spaCy model to load.
            skills_taxonomy_path (str): Path to the YAML file containing the skills taxonomy.
        """
        try:
            self.nlp = spacy.load(spacy_model_name)
            logging.info(f"spaCy model '{spacy_model_name}' loaded successfully.")
        except IOError:
            logging.error(f"spaCy model '{spacy_model_name}' not found. Please run 'python -m spacy download {spacy_model_name}'")
            raise

        self.skills_taxonomy = self._load_skills_taxonomy(skills_taxonomy_path)
        self.skill_matcher = self._setup_skill_matcher()

    def _load_skills_taxonomy(self, path: str) -> List[str]:
        """Loads skills from the given YAML file."""
        try:
            with open(path, 'r') as f:
                taxonomy = yaml.safe_load(f)
                # Flatten the skills from all categories into a single list
                all_skills = [skill for category in taxonomy.values() for skill in category]
                logging.info(f"Loaded {len(all_skills)} skills from taxonomy.")
                return all_skills
        except FileNotFoundError:
            logging.error(f"Skills taxonomy file not found at: {path}")
            return []

    def _setup_skill_matcher(self) -> PhraseMatcher:
        """Initializes the spaCy PhraseMatcher with the skills taxonomy."""
        matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        # Create spaCy doc objects for each skill for efficient matching
        skill_patterns = [self.nlp.make_doc(skill) for skill in self.skills_taxonomy]
        matcher.add("SKILL", skill_patterns)
        return matcher

    def _extract_name(self, doc: spacy.tokens.Doc) -> str:
        """Extracts a candidate's name using NER."""
        # Find PERSON entities, often the first one is the candidate's name
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return ent.text
        return "Name not found"

    def _extract_contact_info(self, text: str) -> Dict[str, str]:
        """Extracts email and phone number using regular expressions."""
        email = re.search(EMAIL_REGEX, text)
        phone = re.search(PHONE_REGEX, text)
        return {
            "email": email.group(0) if email else "Not found",
            "phone": phone.group(0) if phone else "Not found"
        }

    def _extract_skills(self, doc: spacy.tokens.Doc) -> List[str]:
        """Extracts skills using the configured PhraseMatcher."""
        matches = self.skill_matcher(doc)
        # Get the matched text, convert to lowercase, and remove duplicates
        found_skills = {doc[start:end].text.lower() for _, start, end in matches}
        return sorted(list(found_skills))

    def process_text(self, resume_text: str) -> Dict[str, Any]:
        """
        The main method to process resume text and extract all features.

        Args:
            resume_text (str): The raw text content of a resume.

        Returns:
            Dict[str, Any]: A dictionary containing the extracted structured data.
        """
        if not resume_text:
            logging.warning("Input text is empty. Skipping processing.")
            return {}
            
        # Process the text with the spaCy pipeline
        doc = self.nlp(resume_text)

        # Extract features using helper methods
        contact_info = self._extract_contact_info(resume_text)
        name = self._extract_name(doc)
        skills = self._extract_skills(doc)

        # Assemble the final structured output
        structured_data = {
            "name": name,
            "email": contact_info["email"],
            "phone": contact_info["phone"],
            "skills": skills,
            # Placeholders for future enhancements
            "experience": [], 
            "education": []
        }
        
        logging.info(f"Successfully processed text for candidate: {name}")
        return structured_data

# Example of how to use this class for testing
if __name__ == '__main__':
    # Define a sample resume text for testing
    sample_resume = """
    John Doe
    (123) 456-7890 | john.doe@email.com | linkedin.com/in/johndoe

    Senior Software Engineer with 8+ years of experience in Python, Java, and cloud technologies.
    Proficient in AWS and Docker. Proven track record of building scalable systems.

    SKILLS
    - Programming: Python, JavaScript, SQL
    - Cloud: AWS, GCP, Kubernetes
    - Databases: PostgreSQL, MongoDB
    - ML: Scikit-learn, TensorFlow

    EXPERIENCE
    Lead Developer, Tech Corp (2018 - Present)
    - Led a team to develop a microservices architecture using Python and Docker.

    EDUCATION
    M.S. in Computer Science, State University (2015)
    """

    # Configuration paths (adjust if your script is in a different location)
    MODEL_NAME = "en_core_web_sm"
    SKILLS_PATH = "../../config/skills_taxonomy.yaml"

    # Instantiate and process
    nlp_processor = NLPProcessor(spacy_model_name=MODEL_NAME, skills_taxonomy_path=SKILLS_PATH)
    extracted_features = nlp_processor.process_text(sample_resume)

    # Pretty-print the JSON-like output
    print("\n--- Extracted Features ---")
    print(json.dumps(extracted_features, indent=2))