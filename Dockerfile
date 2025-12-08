# MVC Injury Prediction Pipeline - Dockerfile
# This creates a containerized environment with Python, R, and all dependencies

# Start with official Python image (includes Python + pip)
FROM python:3.11-slim

# Set metadata
LABEL maintainer="your-email@example.com"
LABEL description="NYC MVC Injury Prediction Pipeline"
LABEL version="1.0"

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    R_VERSION=4.4.1

# Install system dependencies and R
RUN apt-get update && apt-get install -y \
    # Build tools
    build-essential \
    # R and dependencies
    r-base \
    r-base-dev \
    # Required for some R packages
    libxml2-dev \
    libssl-dev \
    libcurl4-openssl-dev \
    # AWS CLI (optional but useful)
    awscli \
    # Clean up to reduce image size
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements files first (for better caching)
COPY requirements.txt .
COPY install_r_packages.R .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install R packages
RUN Rscript install_r_packages.R
RUN Rscript -e "install.packages('rsample', repos='https://cran.r-project.org')"
RUN Rscript -e "install.packages('caret', repos='https://cran.r-project.org')"
RUN Rscript -e "install.packages('pROC', repos='https://cran.r-project.org')"
RUN Rscript -e "install.packages('aws.s3', repos='https://cloud.r-project.org')"
RUN Rscript -e "install.packages('arrow', repos='https://cran.r-project.org')"
RUN Rscript -e "install.packages('tidymodels', repos='https://cran.r-project.org')"

# Copy application files
COPY test_full_preprocess_script.py .
COPY mvc_model.R .
COPY run_all.py .
COPY streamlit_mvc.py .

# Create directories for data and logs
RUN mkdir -p /app/data /app/logs /app/models

# Set up volume mount points (for persisting data)
VOLUME ["/app/data", "/app/logs"]

# Expose port for Streamlit (if running dashboard)
EXPOSE 8501

# Default command (can be overridden)
CMD ["python", "run_all.py"]

# Alternative commands:
# Run ETL only: docker run mvc-pipeline python test_full_preprocess_script.py
# Run dashboard: docker run -p 8501:8501 mvc-pipeline streamlit run streamlit_mvc.py
# Interactive shell: docker run -it mvc-pipeline /bin/bash
