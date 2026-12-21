#!/usr/bin/env bash
set -eu
mkdir -p /logs/verifier
chmod 700 /logs/verifier
printf '{"reward":0,"invalid":1}\n' > /logs/verifier/reward.json
python -I /app/check.py || exit 0
rc=0
python -I /app/transfer.py restore || rc=$?
if ((rc == 2)); then
    printf '{"reward":0,"invalid":0}\n' > /logs/verifier/reward.json
    exit 0
fi
((rc == 0)) || exit 0
chown root:root /app/submission
chmod -R a-w /app/submission
cd /tests
python -u verify.py > /logs/verifier/driver.log 2>&1 || exit 0
