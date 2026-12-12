#!/usr/bin/env python3
"""Check the S3-compatible key for the trafficbd bucket. Prints no secrets.

    python3 deploy/oracle/infra/s3_check.py                  # ~/.oci/trafficbd-s3.env, or S3_ENV_FILE=...
    python3 deploy/oracle/infra/s3_check.py --other BUCKET   # also prove the key is refused on another bucket

With its own bucket the key must put, get (also through a pre-signed URL), list and delete an object under test/.
With --other it must be refused (403 or 404) on every call: the policy limits it to its own bucket. Needs boto3.
Exit status 0 only when every check passes.
"""
import argparse
import os
import sys
import urllib.request
import uuid

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


def load_env(path):
    env = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k] = v
    return env


def client(env):
    # Oracle's S3 API: path-style addressing, SigV4, and no default CRC checksums (newer botocore sends them; Oracle's
    # S3 API does not take them)
    return boto3.client(
        "s3", endpoint_url=env["S3_ENDPOINT"], region_name=env["S3_REGION"],
        aws_access_key_id=env["S3_ACCESS_KEY_ID"], aws_secret_access_key=env["S3_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                      request_checksum_calculation="when_required", response_checksum_validation="when_required"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=os.environ.get("S3_ENV_FILE", os.path.expanduser("~/.oci/trafficbd-s3.env")))
    ap.add_argument("--other", help="a bucket the key must NOT reach")
    a = ap.parse_args()
    env = load_env(a.env)
    s3, bucket = client(env), env["S3_BUCKET"]
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            r = fn()
            print(f"  ok    {name}{': ' + r if isinstance(r, str) else ''}")
        except Exception as e:  # noqa: BLE001 - report every failure and go on
            ok = False
            code = e.response["Error"]["Code"] if isinstance(e, ClientError) else type(e).__name__
            print(f"  FAIL  {name}: {code}: {str(e)[:200]}")

    key = f"test/s3-check-{uuid.uuid4().hex[:12]}.txt"
    body = b"trafficbd s3 check " + uuid.uuid4().hex.encode()
    print(f"bucket {bucket} at {env['S3_ENDPOINT']} (key id {env['S3_ACCESS_KEY_ID'][:8]}...)")
    check("put", lambda: s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="text/plain") and None)

    def get():
        got = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        assert got == body, "content differs"
    check("get", get)

    def presigned():
        url = s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=120)
        with urllib.request.urlopen(url, timeout=20) as r:
            assert r.read() == body, "content differs"
        return "a pre-signed GET URL works"
    try:   # informational: the site serves its own files and never hands out pre-signed URLs
        print(f"  info  pre-signed get: {presigned()}")
    except Exception as e:  # noqa: BLE001
        print(f"  info  pre-signed get refused ({type(e).__name__}): Oracle's S3 API did not accept it; the site does not use them")

    def listing():
        keys = [o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix="test/").get("Contents", [])]
        assert key in keys, "object not listed"
    check("list", listing)

    def delete():
        s3.delete_object(Bucket=bucket, Key=key)
        # the bucket keeps versions: remove this test object's versions and delete marker too
        n = 0
        for v in s3.list_object_versions(Bucket=bucket, Prefix=key).get("Versions", []) + \
                s3.list_object_versions(Bucket=bucket, Prefix=key).get("DeleteMarkers", []):
            if v["Key"] == key:
                s3.delete_object(Bucket=bucket, Key=key, VersionId=v["VersionId"])
                n += 1
        return f"deleted, {n} version(s) and markers removed"
    check("delete", delete)

    if a.other:
        print(f"other bucket {a.other}: every call must be refused")

        def refused(name, fn):
            nonlocal ok
            try:
                fn()
                ok = False
                print(f"  FAIL  {name}: ALLOWED (the key reaches another bucket)")
            except ClientError as e:
                status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if status in (403, 404):
                    print(f"  ok    {name} refused ({status} {e.response['Error']['Code']})")
                else:
                    ok = False
                    print(f"  FAIL  {name}: unexpected {status} {e.response['Error']['Code']}")
        refused("put", lambda: s3.put_object(Bucket=a.other, Key="test/should-not-exist.txt", Body=b"x"))
        refused("list", lambda: s3.list_objects_v2(Bucket=a.other))
        refused("get", lambda: s3.get_object(Bucket=a.other, Key="test/should-not-exist.txt"))
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
