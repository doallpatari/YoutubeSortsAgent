import sys
import os

# Add the project directory to sys.path so it imports 'services' properly
sys.path.insert(0, r"/")

from services.job_service import process_job

msg = "Analyze the video at C:/Users/khush/Downloads/The.Bad.Guys.Breaking.In.S01E01.mkv and accurately describe what you see."
print("--- RUNNING TEST ---")
result = process_job(message=msg, voice=False)

print("\n\n--- FINAL JSON OUTPUT ---")
import json
print(json.dumps(result, indent=2))
