"""
Python Master file to run entire ETL MVC Pipeline
Patrick McGrath
DACSS690A

The purpose of this file is to simplify and consolidate the process of running the ETL pipeline
One file instead of several across different languages (R and Python)

"""

#load packages
import subprocess
import sys
import logging
from datetime import datetime


# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
#run shell command
def run_command(command, step_name):

    logging.info(f"Starting: {step_name}")
    try:
        result = subprocess.run(
            command,
            shell=False,  #false more secure
            check=True,
            text=True,
            capture_output=True
        )
        logging.info(f"{step_name} completed successfully.")
        logging.debug(result.stdout)

    except subprocess.CalledProcessError as e:
        logging.error(f"{step_name} FAILED")
        logging.error(e.stderr)
        sys.exit(1)


def main():
    start_time = datetime.now()
    logging.info("Pipeline run started.")

    # 1. Run preprocessing file - rename at some point
    #
    run_command(
        ["python", "test_full_preprocess_script.py"],
        "Python - Extract Data, Transform, Load to s3"
    )

    # 2. Run R model
    run_command(
        ["Rscript", "mvc_model.R"],
        "R Model Training Step"
    )

    logging.info("Pipeline completed successfully.")
    logging.info(f"Total runtime: {datetime.now() - start_time}")


if __name__ == "__main__":
    main()