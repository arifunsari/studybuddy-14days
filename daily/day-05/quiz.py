
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from studybuddy.chains import make_quiz


def run_quiz(topic: str) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("\nGenerating your quiz...")
    quiz = make_quiz(topic)

    score = 0
    print("\n========== STUDYBUDDY QUIZ ==========\n")

    for number, question in enumerate(quiz.questions, start=1):
        if not 0 <= question.correct_index <= 3:
            raise ValueError("Invalid correct answer index!")
        if len(question.options) != 4:
            raise ValueError("Each question must have four options!")

        print(f"\nQ{number}. {question.question}")
        for index, option in enumerate(question.options):
            print(f"{index + 1}. {option}")

        while True:
            try:
                answer = int(input("\nYour answer (1-4): "))
                if 1 <= answer <= 4:
                    break
                print("Please enter a number between 1 and 4.")
            except ValueError:
                print("Please enter a valid number.")

        selected_index = answer - 1
        if selected_index == question.correct_index:
            print("Correct!")
            score += 1
        else:
            print("Incorrect!")
            print("Correct answer:", question.options[question.correct_index])
        print("Explanation:", question.explanation)

    print("\n========== FINAL RESULT ==========")
    print(f"Your Score: {score}/{len(quiz.questions)}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a generated StudyBuddy quiz.")
    parser.add_argument("topic", nargs="?", default="AI Agents")
    args = parser.parse_args()
    raise SystemExit(run_quiz(args.topic))
