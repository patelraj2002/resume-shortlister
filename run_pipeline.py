import json
import os
from src.pipeline.main_pipeline import ResumeScreeningPipeline

# Define the main configuration file path
CONFIG_PATH = "config/config.yaml"

def main():
    """
    The main entry point for the resume screening application.
    """
    print("--- Starting AI Resume Screening System ---")
    
    # Instantiate and run the pipeline
    pipeline = ResumeScreeningPipeline(config_path=CONFIG_PATH)
    
    # Get paths from the config for consistency
    jd_dir = pipeline.config['data_paths']['raw_jds']
    resumes_dir = pipeline.config['data_paths']['raw_resumes']

    jd_filename = None
    for file in os.listdir(jd_dir):
        if file.endswith(('.txt', '.pdf', '.docx')):
            jd_filename = os.path.join(jd_dir, file)
            break
            
    if not jd_filename:
        print(f"ERROR: No job description file found in '{jd_dir}'. Please add one.")
        return
        
    print(f"\nUsing Job Description: {jd_filename}")
    print(f"Scanning Resumes in: {resumes_dir}\n")

    ranked_resumes = pipeline.run(jd_path=jd_filename, resumes_dir=resumes_dir)
    
    print("\n========== FINAL RANKING ==========")
    if not ranked_resumes:
        print("No results to display.")
    else:
        for result in ranked_resumes:
            filename = result['resume_filename']
            score = result['score']['overall_match_score']
            print(f"{filename} -> {score}% match")
            

    print("\n--- System Finished ---")

if __name__ == '__main__':
    main()