#!/bin/bash
# Runs one stage inside its pod:   run_stage.sh eda.py
# All stages of a DAG run work in the same folder on the shared disk, so each one finds the files
# of the stages before it (data/, reports/).
set -e
mkdir -p "/runs/${RUN_ID:?}/data"
cd "/runs/${RUN_ID}"
ln -sfn /app/src src
exec python "src/$1"
