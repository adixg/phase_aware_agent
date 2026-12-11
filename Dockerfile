# The artifact's environment: the Python version and packages it was tested with (requirements.txt).
#   docker compose build
#   docker compose run --rm artifact make test      # or make quick, make c2, ... (see README)
FROM python:3.14-slim

# make for the entry points, git for the predictors' pre-registration check (a validation runs only on committed
# settings), libgomp1 for LightGBM, DejaVu fonts for the scheduler animation (examples/03)
RUN apt-get update \
 && apt-get install -y --no-install-recommends make git libgomp1 fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system --add safe.directory /artifact

WORKDIR /artifact
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN pip install --no-cache-dir --no-deps -e .

# The repository is mounted over /artifact by docker-compose.yml, so imports resolve from the mounted checkout;
# caches go where any user can write.
ENV PYTHONPATH=/artifact \
    MPLCONFIGDIR=/tmp/matplotlib \
    HF_HOME=/artifact/data/huggingface
CMD ["make", "help"]
