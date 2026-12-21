from studybuddy.llm import get_llm


def main() -> None:
    question = "Explain what an LLM is in 3 short lines."
    patient_teacher = "You are a patient teacher for absolute beginners."

    # First verify that the API connection works.
    llm = get_llm(temperature=0.3)
    response = llm.invoke([
        ("system", patient_teacher),
        ("human", question),
    ])
    print("\n=== FIRST LLM CALL ===")
    print(response.content)

    # Day 2 experiment: same question, three different system messages.
    system_messages = {
        "Patient teacher": patient_teacher,
        "Strict examiner": (
            "You are a strict examiner. Be precise, concise, and technically accurate."
        ),
        "Cricket friend": (
            "You are a friendly teacher who explains everything using cricket examples."
        ),
    }

    print("\n=== SYSTEM MESSAGE EXPERIMENT (temperature=0.3) ===")
    for label, system_message in system_messages.items():
        result = get_llm(temperature=0.3).invoke([
            ("system", system_message),
            ("human", question),
        ])
        print(f"\n--- {label} ---")
        print(result.content)

    # Temperature experiment using the same prompt.
    print("\n=== TEMPERATURE EXPERIMENT ===")
    for temperature in (0, 1):
        result = get_llm(temperature=temperature).invoke([
            ("system", "You are a helpful AI teacher."),
            ("human", question),
        ])
        print(f"\n--- temperature={temperature} ---")
        print(result.content)


if __name__ == "__main__":
    main()
