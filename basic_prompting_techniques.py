import os

from groq import Groq


MODEL = "llama-3.3-70b-versatile"


def create_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY environment variable.")

    return Groq(api_key=api_key)


def ask_groq(client, prompt):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=0,
        max_completion_tokens=220,
        top_p=1,
        stream=True,
        stop=None,
    )

    answer = ""
    for chunk in completion:
        answer += chunk.choices[0].delta.content or ""

    return answer


def zero_shot_response(client, ticket):
    prompt = f"""
You are a customer support triage assistant.

Analyze the following support ticket.
Choose a category, priority, and first action.

Categories: Billing, Login/Account, Technical Bug, Feature Request, Urgent Outage
Priorities: Low, Medium, High, Critical

This is a zero-shot prompt, so no examples are provided.

Support ticket:
\"\"\"{ticket}\"\"\"

Return the answer in this format:
Category:
Priority:
Reason:
First action:
"""

    return ask_groq(client, prompt).strip()


def few_shot_response(client, ticket):
    prompt = f"""
You are a customer support triage assistant.

Analyze each support ticket.
Choose a category, priority, and first action.

Categories: Billing, Login/Account, Technical Bug, Feature Request, Urgent Outage
Priorities: Low, Medium, High, Critical

Use the examples below to understand the expected logic and format.

Support ticket: "I cannot log in after changing my phone. The app keeps asking for an old two-factor code."
Category: Login/Account
Priority: High
Reason: The user is blocked from accessing the account.
First action: Verify the user's identity and reset two-factor authentication.

Support ticket: "Please add dark mode to the dashboard. It would make late-night work easier."
Category: Feature Request
Priority: Low
Reason: This is a product improvement request, not a broken workflow.
First action: Record the request for the product team.

Support ticket: "My card was charged twice, but my invoice shows only one payment."
Category: Billing
Priority: High
Reason: The customer may have been incorrectly charged.
First action: Check the payment history and refund the duplicate charge if confirmed.

Support ticket: "Every user in our company is getting a 500 error when opening the app."
Category: Urgent Outage
Priority: Critical
Reason: Many users are blocked by a possible service outage.
First action: Escalate to the engineering incident channel immediately.

Support ticket: "{ticket}"

Return the answer in this format:
Category:
Priority:
Reason:
First action:
Matched example:

Do not repeat the support ticket in your answer.
"""

    return ask_groq(client, prompt).strip()


def main():
    try:
        client = create_client()
    except Exception as error:
        print("Groq needs an API key before this program can run.")
        print("In PowerShell, set it like this:")
        print("$env:GROQ_API_KEY='your_groq_api_key_here'")
        print(f"Details: {error}")
        return

    print("Master Basic Prompting Techniques")
    print("=" * 36)
    print("Type a customer support ticket.")
    print("Groq will analyze it using zero-shot and few-shot prompting.")
    print("Type 'exit' to quit.\n")

    while True:
        ticket = input("Write your support ticket: ").strip()

        if ticket.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        if not ticket:
            print("Please write a support ticket first.\n")
            continue

        try:
            zero_shot_result = zero_shot_response(client, ticket)
            few_shot_result = few_shot_response(client, ticket)

            print("\n1. Zero-Shot Prompt - Support Ticket Triage")
            print("Prompt style: No examples are given to the model.")
            print("Support ticket:", ticket)
            print("Response:")
            print(zero_shot_result)

            print("\n2. Few-Shot Prompt - Support Ticket Triage")
            print("Prompt style: Examples are given before the user's ticket.")
            print("Support ticket:", ticket)
            print("Response:")
            print(few_shot_result)

            print("\nConclusion")
            print("Zero-shot relies only on the instruction, so the model decides the logic itself.")
            print("Few-shot uses examples, so the answer is more guided, structured, and consistent.\n")
        except Exception as error:
            print(f"Error: {error}\n")


if __name__ == "__main__":
    main()
