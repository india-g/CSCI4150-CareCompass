import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- CONFIGURATION ----------------

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "otc_drugs.json"

TOP_K = 3
MIN_SCORE = 0.08


# ---------------- RAG SYSTEM ----------------

class RAG:

    def __init__(self, data_path=DATA_PATH):
        self.drugs = self.load_data(data_path)

        # Searchable medication descriptions
        self.documents = [
            drug["indications_and_usage"]
            for drug in self.drugs
        ]

        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        # Build searchable document matrix
        self.matrix = self.vectorizer.fit_transform(
            self.documents
        )

        print(f"RAG initialized with {len(self.drugs)} medication records")


    # Load medication database
    def load_data(self, data_path):
        with open(data_path, "r", encoding="utf-8") as file:
            drugs = json.load(file)

        # Remove incomplete records
        valid_drugs = [
            drug for drug in drugs
            if all(
                isinstance(drug.get(field), str)
                and drug[field].strip()
                for field in (
                    "id",
                    "name",
                    "indications_and_usage",
                    "warnings"
                )
            )
        ]

        if not valid_drugs:
            raise ValueError("No usable medication records found")

        return valid_drugs


    def is_eligible(self, drug):
        # Check if the drug has all required fields
        # Check for phrases indicating that the drug has not been evaluated by the FDA
        required_fields = [
            "id",
            "name",
            "indications_and_usage",
            "warnings"
        ]
        if not all(field in drug for field in required_fields):
            return False
        elif "not yet evaluated by the Food and Drugs Administration" in drug["indications_and_usage"] or "not yet evaluated by the FDA" in drug["indications_and_usage"] or "Not FDA evaluated" in drug["indications_and_usage"]:
            return False
        else:
            return True


    # Retrieve relevant medication information
    def retrieve(self, query, top_k=TOP_K, min_score=MIN_SCORE):

        if not query.strip() or top_k <= 0:
            return []

        # Convert user query into a TF-IDF vector
        query_vector = self.vectorizer.transform([query])

        # Calculate similarity between query and medications
        scores = cosine_similarity(
            query_vector,
            self.matrix
        ).flatten()

        # Sort medications by similarity
        ranked_indices = scores.argsort()[::-1]

        results = []
        seen_names = set()

        for index in ranked_indices:
            score = float(scores[index])

            # Stop if similarity is too low
            if score < min_score:
                break

            drug = self.drugs[index]
            name = drug["name"].strip().lower()

            # Avoid duplicate medication names
            if name in seen_names:
                continue

            #Avoid ineligible drugs
            if not self.is_eligible(drug):
                continue

            seen_names.add(name)

            results.append({
                "id": drug["id"],
                "name": drug["name"],
                "indications": drug["indications_and_usage"],
                "warnings": drug["warnings"],
                "score": score
            })

            if len(results) >= top_k:
                break

        return results


    # Prepare retrieved evidence for Gemini
    def build_context(self, results):

        if not results:
            return ""

        evidence = []

        for result in results:
            evidence.append({
                "source": "openFDA Drug Label",
                "source_id": result["id"],
                "medication": result["name"],
                "indications": result["indications"],
                "warnings": result["warnings"]
            })

        return json.dumps(evidence, indent=2)


# ---------------- STANDALONE TESTING ----------------

if __name__ == "__main__":

    rag = RAG()

    while True:
        query = input("\nEnter test symptoms (or 'exit'): ")

        if query.lower() == "exit":
            break

        results = rag.retrieve(query)

        if not results:
            print("Insufficient relevant evidence found.")
            continue

        for result in results:
            print("\nMedication:", result["name"])
            print(f"Similarity: {result['score']:.4f}")
            print("Source ID:", result["id"])
            print("Indications:", result["indications"])
            print("Warnings:", result["warnings"])
            print("-" * 50)