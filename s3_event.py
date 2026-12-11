"""Batch-study events: {"s3": {"bucket", "key", "sha256"}} -> the batch event stored in that object.

Both backends read the same regional object, and its bytes must match the manifest hash before
analysis. boto3 is imported only for S3 events, so local CPU runs need no AWS SDK.
"""
import functools
import hashlib
import json

MAX_OBJECT_BYTES = 8 * 1024 * 1024  # a 256-clip batch is ~5.5 MB


@functools.lru_cache(maxsize=1)
def default_client():
    """One client per environment: created on the first S3 event (the warm-up call), reused after."""
    import boto3
    return boto3.client("s3")


def resolve(event, client=None):
    reference = event.get("s3") if isinstance(event, dict) else None
    if reference is None:
        return event
    if set(event) != {"s3"} or not isinstance(reference, dict) or set(reference) != {"bucket", "key", "sha256"}:
        raise ValueError("Send only s3: {bucket, key, sha256}")
    if client is None:
        client = default_client()
    body = client.get_object(Bucket=reference["bucket"], Key=reference["key"],
                             Range=f"bytes=0-{MAX_OBJECT_BYTES}")["Body"].read()
    if len(body) > MAX_OBJECT_BYTES:
        raise ValueError("S3 object exceeds 8 MiB")
    if hashlib.sha256(body).hexdigest() != reference["sha256"]:
        raise ValueError("S3 object does not match its manifest sha256")
    return json.loads(body)
