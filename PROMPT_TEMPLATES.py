# -----------------------------------------------------------------------------
# Updated prompt templates.
#
# For IMDB and Hotel: the model is asked to return only the label (0 or 1).
# For DBPedia: the options are given as:
#   A: Person
#   B: Animal
#   C: Building
#   D: Natural Place
# The model is instructed to return only the letter.
#
# For Consumer: the options are given as:
#   A: Checking or Savings Account
#   B: Credit Card or Prepaid Card
#   C: Debt Collection
#   D: Mortgage
# The model is instructed to return only the letter.
# -----------------------------------------------------------------------------
PROMPT_TEMPLATES = {
    "Llama-4-Scout-17B-16E": {
        "IMDB": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review} "
            "Output: "

        ),
        "Hotel": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review}\n"
            "Output: "
        ),
        "DBPedia": (
            "Classify the following Reveiw into one of the categories: 1 (Person), 2 (Animal), 3 (Building), or 4 (Natural Place). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),

        "Consumer": (
            " Classify the following Reveiw into one of the categories: 1 (Checking or Savings Account), 2 (Credit Card or Prepaid Card), 3 (Debt Collection), or 4 (Mortgage). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "default": (
            "Review: {review}\n"
            "Instruction: Return only the label (0 or 1) with no extra text. Answer: "
        )
    },



    "Llama-3.2-3B": {
        "IMDB": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review} "
            "Output: "

        ),
        "Hotel": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review}\n"
            "Output: "
        ),
        "DBPedia": (
            "Classify the following Reveiw into one of the categories: 1 (Person), 2 (Animal), 3 (Building), or 4 (Natural Place). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),

        "Consumer": (
            " Classify the following Reveiw into one of the categories: 1 (Checking or Savings Account), 2 (Credit Card or Prepaid Card), 3 (Debt Collection), or 4 (Mortgage). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "default": (
            "Review: {review}\n"
            "Instruction: Return only the label (0 or 1) with no extra text. Answer: "
        )
    },
    "Llama-3.1-8B-Instruct": {
        "IMDB": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review} "
            "Output: "

        ),
        "Hotel": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review}\n"
            "Output: "
        ),
        "DBPedia": (
            "Classify the following Reveiw into one of the categories: 1 (Person), 2 (Animal), 3 (Building), or 4 (Natural Place). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "Consumer": (
            " Classify the following Reveiw into one of the categories: 1 (Checking or Savings Account), 2 (Credit Card or Prepaid Card), 3 (Debt Collection), or 4 (Mortgage). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "default": (
            "Review: {review}\n"
            "Instruction: Return only the label (0 or 1) with no extra text. Answer: "
        )
    },

    "Mistral-7B-Instruct-v0.2": {
        "IMDB": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review}\n"
            "Output: "
        ),
        "Hotel": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review}\n"
            "Output: "
        ),
        "DBPedia": (
            "Classify the following Reveiw into one of the categories: 1 (Person), 2 (Animal), 3 (Building), or 4 (Natural Place). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "Consumer": (
            " Classify the following Reveiw into one of the categories: 1 (Checking or Savings Account), 2 (Credit Card or Prepaid Card), 3 (Debt Collection), or 4 (Mortgage). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "default": (
            "Review: {review}\n"
            "Instruction: Return only the label (0 or 1) with no extra text. Answer: "
        )
    },
    "Qwen2.5-7B-Instruct-1M": {
        "IMDB": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review}\n"
            "Output: "
        ),
        "Hotel": (
            " Classify the sentiment of the following review as either A (positive) or B (negative). "
            "Provide only the letter (A or B) as your response, with no additional explanation. "
            "Review: {review}\n"
            "Output: "
        ),
        "DBPedia": (
            "Classify the following Reveiw into one of the categories: 1 (Person), 2 (Animal), 3 (Building), or 4 (Natural Place). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "Consumer": (
            " Classify the following Reveiw into one of the categories: 1 (Checking or Savings Account), 2 (Credit Card or Prepaid Card), 3 (Debt Collection), or 4 (Mortgage). "
            "Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            "Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            "Review: {review}\n"
            "Output: "
        ),
        "default": (
            "Review: {review}\n"
            "Instruction: Return only the label (0 or 1) with no extra text. Answer: "
        )
    },
}
    