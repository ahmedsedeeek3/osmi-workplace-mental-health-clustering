from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "osmi_mental_health_2016.csv"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

EXPECTED_SHA256 = "0bec458b0724cc375a17eb2db0204a9f7a786260441cf702eec210d92bd4ae4d"
EXPECTED_ROWS = 1433
EXPECTED_COLUMNS = 63
RANDOM_SEED = 20250726

QUESTIONS = {
    "self_employed": "Are you self-employed?",
    "company_size": "How many employees does your company or organization have?",
    "tech_employer": "Is your employer primarily a tech company/organization?",
    "benefits": "Does your employer provide mental health benefits as part of healthcare coverage?",
    "care_options": "Do you know the options for mental health care available under your employer-provided coverage?",
    "formal_discussion": "Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?",
    "resources": "Does your employer offer resources to learn more about mental health concerns and options for seeking help?",
    "anonymity": "Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?",
    "leave_ease": "If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:",
    "mh_consequence": "Do you think that discussing a mental health disorder with your employer would have negative consequences?",
    "ph_consequence": "Do you think that discussing a physical health issue with your employer would have negative consequences?",
    "coworker_comfort": "Would you feel comfortable discussing a mental health disorder with your coworkers?",
    "supervisor_comfort": "Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?",
    "health_parity": "Do you feel that your employer takes mental health as seriously as physical health?",
    "observed_consequence": "Have you heard of or observed negative consequences for co-workers who have been open about mental health issues in your workplace?",
    "physical_interview": "Would you be willing to bring up a physical health issue with a potential employer in an interview?",
    "mental_interview": "Would you bring up a mental health issue with a potential employer in an interview?",
    "career_harm": "Do you feel that being identified as a person with a mental health issue would hurt your career?",
    "coworker_stigma": "Do you think that team members/co-workers would view you more negatively if they knew you suffered from a mental health issue?",
    "share_family": "How willing would you be to share with friends and family that you have a mental illness?",
    "unsupportive_response": "Have you observed or experienced an unsupportive or badly handled response to a mental health issue in your current or previous workplace?",
    "family_history": "Do you have a family history of mental illness?",
    "past_disorder": "Have you had a mental health disorder in the past?",
    "current_disorder": "Do you currently have a mental health disorder?",
    "diagnosed": "Have you been diagnosed with a mental health condition by a medical professional?",
    "treatment": "Have you ever sought treatment for a mental health issue from a mental health professional?",
    "treated_interference": "If you have a mental health issue, do you feel that it interferes with your work when being treated effectively?",
    "untreated_interference": "If you have a mental health issue, do you feel that it interferes with your work when NOT being treated effectively?",
    "age": "What is your age?",
    "gender": "What is your gender?",
    "country": "What country do you live in?",
    "work_country": "What country do you work in?",
    "work_position": "Which of the following best describes your work position?",
    "remote": "Do you work remotely?",
}

# Demographic and high-cardinality variables are intentionally excluded from
# cluster construction and used only for post-hoc descriptive checks.
CLUSTER_FEATURES = [
    "company_size",
    "tech_employer",
    "benefits",
    "care_options",
    "formal_discussion",
    "resources",
    "anonymity",
    "leave_ease",
    "mh_consequence",
    "ph_consequence",
    "coworker_comfort",
    "supervisor_comfort",
    "health_parity",
    "observed_consequence",
    "physical_interview",
    "mental_interview",
    "career_harm",
    "coworker_stigma",
    "share_family",
    "unsupportive_response",
    "remote",
]

PROFILE_FEATURES = [
    "benefits",
    "care_options",
    "formal_discussion",
    "resources",
    "anonymity",
    "mh_consequence",
    "coworker_comfort",
    "supervisor_comfort",
    "health_parity",
    "observed_consequence",
    "career_harm",
    "coworker_stigma",
    "family_history",
    "past_disorder",
    "current_disorder",
    "diagnosed",
    "treatment",
]
