#!/bin/bash

# Navigate to the backend directory
cd backend

# Create a virtual environment (optional)
# python3 -m venv venv
# source venv/bin/activate

# Install the required packages
pip install -r requirements.txt

# Run the backend application
python app.py