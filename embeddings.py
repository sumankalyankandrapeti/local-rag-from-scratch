import json
import boto3

EMBED_MODEL = "amazon.titan-embed-text-v2:0"


def get_embedding(text: str, region: str = "us-east-1", dimensions: int = 1024) -> list[float]:
    client = boto3.client("bedrock-runtime", region_name=region)
    body = json.dumps(
        {
            "inputText": text[:8000],
            "dimensions": dimensions,
            "normalize": True,
        }
    )
    resp = client.invoke_model(modelId=EMBED_MODEL, body=body)
    payload = json.loads(resp["body"].read())
    return payload["embedding"]