#!/usr/bin/env bash
# Builds the project, creates the tile dataset if it is missing, then processes every image on the GPU
set -e
if [ -z "$(ls -A data/input 2>/dev/null)" ]; then
  make data
fi
make run
