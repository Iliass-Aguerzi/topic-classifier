from transformers import pipeline
import pandas as pd
from datetime import datetime


class TopicClassifier:
    def __init__(self):
        print("Loading classification model...")
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1
        )
        print("Model loaded!")

        self.results_df = pd.DataFrame(columns=[
            'Timestamp', 'Input_Text', 'Top_Category', 'Top_Confidence',
            'All_Categories', 'All_Confidences'
        ])

    def classify_text(self, text, candidate_labels):
        if len(text.strip()) < 10:
            return {"error": "Text too short"}

        try:
            result = self.classifier(text, candidate_labels)
            return {
                "text_sample": text[:100] + "..." if len(text) > 100 else text,
                "full_text": text,
                "classifications": [
                    {"label": result['labels'][i],
                        "score": f"{result['scores'][i]:.2%}"}
                    for i in range(len(result['labels']))
                ],
                "top_category": result['labels'][0],
                "top_confidence": f"{result['scores'][0]:.2%}",
                "all_categories": result['labels'],
                "all_confidences": [f"{score:.2%}" for score in result['scores']]
            }
        except Exception as e:
            return {"error": f"Classification failed: {str(e)}"}

    def save_to_excel(self, result, categories_used):
        if 'error' not in result:
            new_row = {
                'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'Input_Text': result['full_text'],
                'Top_Category': result['top_category'],
                'Top_Confidence': result['top_confidence'],
                'All_Categories': ", ".join(result['all_categories']),
                'All_Confidences': ", ".join(result['all_confidences'])
            }

            self.results_df = pd.concat(
                [self.results_df, pd.DataFrame([new_row])], ignore_index=True)
            self.export_to_excel()

    def export_to_excel(self, filename="topic_classification_results.xlsx"):
        try:
            self.results_df.to_excel(filename, index=False)
            print(f"Results saved to {filename}")
        except Exception as e:
            print(f"Error saving to Excel: {str(e)}")

    def show_summary(self):
        if not self.results_df.empty:
            print(f"\nClassified {len(self.results_df)} texts")
            print("Category Distribution:")
            for category, count in self.results_df['Top_Category'].value_counts().items():
                print(f"   • {category}: {count} texts")


def main():
    classifier = TopicClassifier()
    default_categories = ["sports", "technology", "business",
                          "entertainment", "science", "politics", "health"]

    print("🤖 Text Topic Classifier")
    print("Enter text to categorize (type 'quit' to exit)")

    while True:
        user_input = input("\nEnter text: ").strip()

        if user_input.lower() == 'quit':
            print("Goodbye!")
            classifier.show_summary()
            break

        if not user_input:
            print("Please enter some text.")
            continue

        print(f"Default categories: {', '.join(default_categories)}")
        custom = input("Use these? (y/n) or enter custom categories: ").strip()

        if custom.lower() == 'n':
            custom_categories = input(
                "Enter custom categories (comma-separated): ").strip()
            categories = [cat.strip() for cat in custom_categories.split(
                ',')] if custom_categories else default_categories
        else:
            categories = default_categories

        result = classifier.classify_text(user_input, categories)

        print("\n" + "=" * 50)
        if 'error' in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Text: {result['text_sample']}")
            print(
                f"Top Category: {result['top_category']} ({result['top_confidence']})")
            print("\nAll classifications:")
            for classification in result['classifications']:
                print(
                    f"   • {classification['label']}: {classification['score']}")

            classifier.save_to_excel(result, categories)
        print("=" * 50)


if __name__ == "__main__":
    main()
