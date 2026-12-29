import json
import re
import boto3


def score_answer(
    question: str,
    context_text: str,
    generated_answer: str,
    reference_answer: str,
    region: str = "us-east-1",
    judge_model: str = "amazon.nova-lite-v1:0",
) -> dict:
    client = boto3.client("bedrock-runtime", region_name=region)

    prompt = f"""You are a strict AI evaluation judge.
Score the assistant answer on two dimensions from 1 (worst) to 5 (best):
- faithfulness: Are ALL claims in the answer supported strictly by the retrieved context? (5 = zero hallucinations)
- relevance: Does the answer accurately and concisely address the question compared to the reference answer?

Return ONLY valid JSON:
{{"faithfulness": 1-5, "relevance": 1-5, "reason": "one short sentence"}}

Question: {question}
Reference answer: {reference_answer}
Retrieved context:
{context_text[:6000]}

Assistant answer:
{generated_answer}"""

    resp = client.converse(
        modelId=judge_model,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 180, "temperature": 0.0},
    )
    raw = resp["output"]["message"]["content"][0]["text"]
    match = re.search(r"\{[\s\S]*\}", raw)
    try:
        parsed = json.loads(match.group(0)) if match else {}
        return {
            "faithfulness": int(parsed.get("faithfulness", 1)),
            "relevance": int(parsed.get("relevance", 1)),
            "reason": str(parsed.get("reason", "")),
        }
    except Exception:
        return {"faithfulness": 1, "relevance": 1, "reason": f"Judge parse error: {raw[:80]}"}