"""HeadlineSorter: print the topic and score for new headlines with the saved fine-tuned model.

Run the notebook first (it saves headline-sorter-model/), then: python predict.py
"""

from pathlib import Path

from transformers import logging, pipeline

logging.disable_progress_bar()  # keep the output to the topic lines only

# built from the location of this file, so the script works from any folder
MODEL_DIR = Path(__file__).resolve().parent / "headline-sorter-model"

classifier = pipeline("text-classification", model=str(MODEL_DIR))

topics = list(classifier.model.config.id2label.values())
assert not any(name.startswith("LABEL_") for name in topics), "the saved model has no topic names: save it again with id2label"
print("Topics:", ", ".join(topics))

# written for this check, none of them is in headlines.csv
headlines = [
    "Striker scores twice as Alexandria side wins the derby",
    "Airline shares drop after fuel costs rise for a second month",
    "Hospital in Giza starts free eye tests for school children",
    "Phone maker fixes battery bug with a new software update",
    "Foreign ministers meet in Cairo to ease border tensions",
    "Football club agrees shirt sponsorship worth $5 million with a bank",  # fits Sports and Business
]

for headline, result in zip(headlines, classifier(headlines)):
    print(f"{result['label']:<11} {result['score']:.3f}  {headline}")
