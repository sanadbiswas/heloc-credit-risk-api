# Start from a small official Linux image that already has Python 3.14.
FROM python:3.14-slim

# Print logs at once, so the hosting service shows them without delay.
ENV PYTHONUNBUFFERED=1

# Every command below runs in this folder inside the image.
WORKDIR /app

# Copy only the library list first. Docker saves the result of each step, so when
# only our code changes, the slow install step is not repeated.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy and install our package. --no-deps: the libraries are already installed.
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .

# Copy the two files that the API reads when it runs.
COPY models/heloc_model.joblib models/
COPY reports/policy.json reports/

# Do not run as the administrator (root). If someone breaks in, they can do less.
RUN useradd --create-home appuser
USER appuser

# The hosting service tells us the port in PORT. Without it, use 8000.
# 0.0.0.0 means: accept requests from outside the container.
CMD ["sh", "-c", "exec uvicorn heloc_risk.api:app --host 0.0.0.0 --port ${PORT:-8000}"]