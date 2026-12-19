# The dataset tools run on the speech scorer's image (same torch, transformers,
# ffmpeg and wav2vec2 code as the live scorer) plus three small packages:
# boto3 (read the voice-donations bucket), cryptography (decrypt), psycopg (check consent).
ARG BASE=comdygoacademyenglish-speech
FROM ${BASE}
RUN pip install --no-cache-dir boto3==1.35.36 cryptography==43.0.3 "psycopg[binary]==3.2.3"
