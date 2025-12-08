#!/usr/bin/env Rscript
# R Package Dependencies for MVC Pipeline
#file needed for docker to build and run

cat("Installing R packages for MVC Pipeline...\n")

required_packages <- c(
    "caret",
    "pROC",
    "aws.s3",
    "arrow",
    "tidyverse"   
)

install_if_missing <- function(package) {
    if (!require(package, character.only = TRUE, quietly = TRUE)) {
        cat(paste("Installing", package, "...\n"))
        install.packages(package, dependencies = TRUE, repos = "https://cran.r-project.org")
        
        if (require(package, character.only = TRUE, quietly = TRUE)) {
            cat(paste(package, "installed successfully\n"))
        } else {
            cat(paste("Failed to install", package, "\n"))
        }
    } else {
        cat(paste(package, "already installed\n"))
    }
}

for (pkg in required_packages) {
    install_if_missing(pkg)
}

cat("\nR package installation complete!\n")