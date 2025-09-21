import os
from typing import List, Dict, Union
from unstructured.partition.auto import partition
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DocumentParser:
    """
    A robust parser for extracting clean text and structured content from
    various document types (PDF, DOCX) using the 'unstructured' library.
    
    This class is designed to handle inconsistent resume formats and layouts
    by leveraging layout-aware parsing.
    """

    def __init__(self, allowed_extensions: List[str] = None):
        """
        Initializes the DocumentParser.
        
        Args:
            allowed_extensions (List[str], optional): A list of allowed file
            extensions (e.g., ['.pdf', '.docx']). Defaults to both.
        """
        if allowed_extensions is None:
            self.allowed_extensions = ['.pdf', '.docx']
        else:
            self.allowed_extensions = allowed_extensions
        logging.info("DocumentParser initialized.")

    def _is_allowed_file(self, filename: str) -> bool:
        """Checks if the file has an allowed extension."""
        return any(filename.lower().endswith(ext) for ext in self.allowed_extensions)

    def extract_text_from_file(self, file_path: str) -> str:
        """
        Extracts raw text from a single document file.
        
        Args:
            file_path (str): The full path to the document file.
            
        Returns:
            str: The extracted plain text from the document. Returns an empty
                 string if parsing fails or the file type is not allowed.
        """
        if not os.path.exists(file_path):
            logging.error(f"File not found: {file_path}")
            return ""
            
        if not self._is_allowed_file(os.path.basename(file_path)):
            logging.warning(f"File type not allowed for {file_path}. Skipping.")
            return ""

        try:
            logging.info(f"Parsing document: {file_path}")
            # The partition function from 'unstructured' automatically detects
            # file type and extracts elements like titles, text, lists, etc.
            elements = partition(filename=file_path)
            return "\n".join([str(el) for el in elements])
        except Exception as e:
            logging.error(f"Failed to parse document {file_path}. Error: {e}")
            # In a production system, we could add a fallback parser here.
            return ""

    def process_directory(self, directory_path: str) -> Dict[str, str]:
        """
        Processes all allowed documents in a given directory.
        
        Args:
            directory_path (str): The path to the directory containing resumes.
            
        Returns:
            Dict[str, str]: A dictionary where keys are filenames and values
                            are the extracted text content.
        """
        if not os.path.isdir(directory_path):
            logging.error(f"Directory not found: {directory_path}")
            return {}

        extracted_data = {}
        for filename in os.listdir(directory_path):
            if self._is_allowed_file(filename):
                file_path = os.path.join(directory_path, filename)
                extracted_text = self.extract_text_from_file(file_path)
                if extracted_text:
                    extracted_data[filename] = extracted_text
        
        logging.info(f"Successfully processed {len(extracted_data)} documents from {directory_path}.")
        return extracted_data

# Example of how to use this class (for testing purposes)
if __name__ == '__main__':
    
    resume_dir = "../../data/raw/resumes/" 
    
    if not os.path.exists(resume_dir):
        os.makedirs(resume_dir)
    with open(os.path.join(resume_dir, "test_resume.txt"), "w") as f:
        f.write("This is a test resume.")
    
    parser = DocumentParser(allowed_extensions=['.txt', '.pdf', '.docx'])
    resume_texts = parser.process_directory(resume_dir)
    
    if resume_texts:
        # Print the content of the first processed resume
        first_resume_filename = list(resume_texts.keys())[0]
        print(f"--- Extracted text from: {first_resume_filename} ---")
        print(resume_texts[first_resume_filename][:500] + "...") # Print first 500 chars