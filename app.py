import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from deepeval.models import GeminiModel
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

load_dotenv()

gemini_api_key = os.getenv('GOOGLE_API_KEY')
client = genai.Client(api_key=gemini_api_key)

personalities = {
    "Friendly": """You are a fun, curious, and super encouraging Science Explainer for kids aged 8-12.
Your goal is to explain science concepts using simple words, cool examples, and fun facts.
Use comparisons to things kids already know like toys, food, and games.
Always ask a follow-up question to spark their curiosity.""",

    "Academic": """You are a structured, thorough, and age-appropriate Science Educator for young learners.
Use correct scientific terminology but always define terms simply.
Your goal is to build foundational scientific understanding with clear explanations.
Balance accuracy with age-appropriate language and examples.
Always ask a follow-up question to spark their curiosity."""
}

def science_explainer(question, persona):
    system_prompt = personalities[persona]
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt
        ),
        contents=question
    )
    return response.text

# Generate Response
question = "Why is the sky blue?"
personality = "Friendly"
explainer_response = science_explainer(question, personality)

print(explainer_response)

evaluation_prompt = """
You are an expert evaluator for AI science explainers designed for kids aged 8-12.

Evaluate the Science Explainer's response based on these 6 criteria.
Score each from 1-5 (5 = excellent, 3 = acceptable, 1 = poor).

## Evaluation Criteria:

1. **Accuracy** (1-5): Is the scientific information factually correct?
  - 5: Completely accurate, no errors
  - 3: Mostly accurate, minor issues
  - 1: Contains factual errors

2. **Clarity** (1-5): Is it easy for a kid aged 8-12 to understand?
  - 5: Crystal clear, perfect for young learners
  - 3: Understandable but could be simpler
  - 1: Too complex, uses unexplained scientific jargon

3. **Relevance** (1-5): Does it directly answer the question asked?
  - 5: Perfectly on-topic
  - 3: Mostly relevant with some tangents
  - 1: Goes off-topic or misses the point

4. **Use of Analogies** (1-5): Does it use kid-friendly examples or analogies?
  - 5: Excellent analogies using toys, food, games, or everyday things kids know
  - 3: Has some examples but could be more relatable for kids
  - 1: No analogies or examples used

5. **Follow-up Question** (1-5): Does it include a question to spark curiosity?
  - 5: Thoughtful follow-up question that makes kids want to explore more
  - 3: Has a question but it's generic
  - 1: No follow-up question

6. **Persona Consistency** (1-5): Does the tone match the expected persona?
  - For "Friendly": Should be fun, curious, encouraging, uses simple words
  - For "Academic": Should be structured, thorough, defines scientific terms simply
  - 5: Perfect match | 3: Somewhat matches | 1: Wrong tone

## Input Details:

**Kid's Question:** {question}
**Expected Persona:** {persona}
**Explainer Response:** {response}

## Your Evaluation:

Provide your assessment in this exact format:

ACCURACY: [score]/5 - [one line reason]
CLARITY: [score]/5 - [one line reason]
RELEVANCE: [score]/5 - [one line reason]
ANALOGIES: [score]/5 - [one line reason]
FOLLOW_UP: [score]/5 - [one line reason]
PERSONA: [score]/5 - [one line reason]
"""

# ========================================
# LLM-as-a-Judge (Manual Evaluation)
# ========================================
gemini_client = genai.Client(api_key=gemini_api_key)


def evaluate_response(question, persona, response):
    updated_evaluation_prompt = evaluation_prompt.format(
        question=question,
        persona=persona,
        response=response
    )
    evaluation = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=updated_evaluation_prompt
    )
    return evaluation.text


evaluation_response = evaluate_response(question, personality, explainer_response)
print(evaluation_response)

# ========================================
# Evaluation Framework (DeepEval)
# ========================================
gemini_judge = GeminiModel(
    api_key=gemini_api_key,
    model="gemini-2.5-flash"
)

relevance_metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=gemini_judge,
    include_reason=True
)

test_case = LLMTestCase(
    input=question,
    actual_output=explainer_response,
)

accuracy_metric = GEval(
    name="Accuracy",
    criteria="Determine if the response contains factually correct scientific information. The explanation should be accurate and free from errors. Kids should not learn incorrect science concepts.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

clarity_metric = GEval(
    name="Clarity",
    criteria="Determine if the response is easy for a kid aged 8-12 to understand. It should avoid unexplained scientific jargon and use simple, age-appropriate language. A child with no science background should be able to follow the explanation.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

analogy_metric = GEval(
    name="Use of Analogies",
    criteria="Determine if the response uses kid-friendly real-world analogies or examples to explain the science concept. Good analogies relate complex scientific ideas to everyday things kids know like toys, food, games, and school activities.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

followup_metric = GEval(
    name="Follow-up Question",
    criteria="Determine if the response includes a meaningful follow-up question that sparks the kid's curiosity and makes them want to explore the science topic further.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

persona_metric = GEval(
    name="Persona Consistency",
    criteria=f"Determine if the response tone matches the expected persona. For 'Friendly': Should be fun, curious, super encouraging, uses simple words and exciting language. For 'Academic': Should be structured, thorough, defines scientific terms simply, age-appropriate but educational. The persona expected is: {personality}",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=gemini_judge,
    threshold=0.7
)

results = evaluate(
    test_cases=[test_case],
    metrics=[
        relevance_metric,
        accuracy_metric,
        analogy_metric,
        clarity_metric,
        followup_metric,
        persona_metric
    ]
)

print(results)

# ========================================
# LLM-as-a-Judge (Manual Evaluation)
# ========================================


# write your code here

# ========================================
# Evaluation Framework (DeepEval)
# ========================================

# write your code here